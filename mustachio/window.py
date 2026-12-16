"""A bundle's working window: its KV cache and prefill length, cut after export.

litert-torch fixes two sizes in the decoder section when it exports
(``export.py``: ``CACHE_LENGTH = 4096``, ``--prefill_lengths=128,1024``), and
they decide most of the memory a running bundle dirties.  The runtime's
``max_num_tokens`` does not change them.  Measured on mustachio-app (trimmed),
CPU, 4 threads, a 1,929-token prompt (the app's system text, 16 tool
declarations, a user turn), resident private memory (fan-out report
``memmodel``, 2026-12-16):

====================================  ==========
the KV cache, fp32, 4,096 positions     151 MB
``prefill_1024``'s activation buffers   690 MB
the rest (runtime, decode, logits)      178 MB
====================================  ==========

The app's context is 2,048 tokens (``contract.CONTEXT_TOKENS``), so half of
every cache-sized buffer is never used, and a prompt never needs a 1,024-token
prefill step.  This module edits **shapes only**:

1. :func:`edit_cache`: every activation dimension equal to the cache length
   becomes the new length in all signatures, except where a
   ``FULLY_CONNECTED`` produces or reads the tensor (there 4,096 is 8 heads x
   512, the global layers' query/output width).  The one constant that
   carries the length, the sliding-window mask's position vector
   ``[1, 1, 4096] = 0..4095``, keeps its first values.
2. :func:`edit_prefill`: the largest prefill signature and the ``rms_norm``
   decomposition subgraphs its composites call take the new token count
   (``T`` and ``8 T``, heads x tokens), and so do the int shape constants that
   carry it; the signature is renamed ``prefill_<new>``.
3. The metadata the runtime reads the window from (``max_num_tokens``,
   ``max_history_size``, every state buffer's ``maximum_sequence_length``).

Every weight buffer is copied byte for byte (:class:`.tflite_edit.Model`), so
the answers can only differ where the window is too short.  Result for
mustachio-app, ``--cache 2048 --prefill 512`` (``mustachio-app-c2048`` on
Hugging Face): private memory 1,019 -> 431 MB, working set 2,444 -> 1,855 MB,
prefill and decode ~1.2x faster; app suite 76 of 76 replies identical, dev 377
of 380 (the 3 others are prompts at the 2,048-token edge, where the original
under a 2,048 window stops at the same place).  A prompt over the new cache is
refused at prefill ("Input token ids are too long").

Rebuilding gives the same bytes except 41 in the header: ``litert-lm pack``
stamps a fresh uuid and the time (measured against the published file), so
compare sections, not the file's sha256.

The rules are checked against what they touch: a cache constant that is not
the position vector, or an int constant longer than a shape that carries the
token count, stops the edit.  Verify a new bundle the way this one was:
``appeval --suites suite,dev`` and ``trim --compare`` against the original.
"""

from __future__ import annotations

import collections
import hashlib
import re
import shutil
import time
from pathlib import Path

#: Query heads of Gemma 4 E2B's attention: prefill activations of 8 x T rows.
HEADS = 8


def _builtin(model, op) -> int:
    code = model.root.operatorCodes[op.opcodeIndex]
    return max(code.builtinCode, code.deprecatedBuiltinCode)


def _is_const(model, t) -> bool:
    from .tflite_edit import _EXTERNAL

    if t.buffer <= 0:
        return False
    b = model.root.buffers[t.buffer]
    return (b.data is not None and len(b.data) > 0) or b.offset > _EXTERNAL


def _const_bytes(model, t) -> bytes:
    import numpy as np

    from .tflite_edit import _EXTERNAL

    b = model.root.buffers[t.buffer]
    if b.offset > _EXTERNAL:
        return bytes(model._map[b.offset:b.offset + b.size])
    return np.asarray(b.data, dtype=np.uint8).tobytes()


def _new_buffer(model, raw: bytes) -> int:
    import numpy as np

    buf = model.schema.BufferT()
    buf.data = np.frombuffer(raw, dtype=np.uint8)
    model.root.buffers.append(buf)
    return len(model.root.buffers) - 1


def _set_shape(t, mapping: dict[int, int]) -> bool:
    import numpy as np

    def remap(arr):
        return np.array([mapping.get(int(d), int(d)) for d in arr], dtype=np.int32)

    before = t.shape.tolist()
    t.shape = remap(t.shape)
    if t.shapeSignature is not None and len(t.shapeSignature):
        t.shapeSignature = remap(t.shapeSignature)
    return before != t.shape.tolist()


def edit_cache(model, old: int, new: int) -> dict:
    """KV cache length ``old`` -> ``new`` in every signature (see the module docstring)."""
    import numpy as np

    fc = model.schema.BuiltinOperator.FULLY_CONNECTED
    report: collections.Counter = collections.Counter()
    replaced: dict[int, int] = {}  # old buffer -> new buffer (the position vector is shared)
    for sig in model.root.signatureDefs:
        name = sig.signatureKey.decode()
        g = model.root.subgraphs[sig.subgraphIndex]
        produced, consumed = {}, collections.defaultdict(set)
        for op in g.operators:
            code = _builtin(model, op)
            for o in op.outputs:
                produced[int(o)] = code
            for i in op.inputs:
                if i >= 0:
                    consumed[int(i)].add(code)
        for ti, t in enumerate(g.tensors):
            if t.shape is None or old not in t.shape.tolist():
                continue
            if produced.get(ti) == fc or fc in consumed.get(ti, ()):
                report[f"{name}:kept (fc width)"] += 1
                continue
            if _is_const(model, t):
                if t.shape.tolist() != [1, 1, old]:
                    report[f"{name}:kept (const {t.shape.tolist()})"] += 1
                    continue
                dtype = {0: np.float32, 2: np.int32}[t.type]
                arr = np.frombuffer(_const_bytes(model, t), dtype=dtype)
                if not np.array_equal(arr, np.arange(old, dtype=dtype)):
                    raise ValueError("the [1, 1, cache] constant is not the position vector 0..cache-1")
                if t.buffer not in replaced:
                    replaced[t.buffer] = _new_buffer(model, arr[:new].tobytes())
                t.buffer = replaced[t.buffer]
                report[f"{name}:position vector"] += 1
            _set_shape(t, {old: new})
            report[f"{name}:cache dim"] += 1
    return dict(report)


def edit_prefill(model, old: int, new: int) -> dict:
    """Signature ``prefill_<old>`` -> ``prefill_<new>`` (see the module docstring)."""
    import numpy as np

    composite = model.schema.BuiltinOperator.STABLEHLO_COMPOSITE
    mapping = {old: new, HEADS * old: HEADS * new}
    sig = next((s for s in model.root.signatureDefs if s.signatureKey.decode() == f"prefill_{old}"), None)
    if sig is None:
        raise ValueError(f"no signature prefill_{old}: {model.signatures()}")
    if f"prefill_{new}" in model.signatures():
        raise ValueError(f"prefill_{new} exists already")
    targets = [sig.subgraphIndex]
    for op in model.root.subgraphs[sig.subgraphIndex].operators:
        if _builtin(model, op) == composite:
            targets.append(op.builtinOptions2.decompositionSubgraphIndex)
    report: collections.Counter = collections.Counter()
    for gi in targets:
        g = model.root.subgraphs[gi]
        for t in g.tensors:
            if t.shape is None:
                continue
            if _is_const(model, t):
                if t.type not in (2, 4):  # int32, int64
                    continue
                dtype = np.int32 if t.type == 2 else np.int64
                arr = np.frombuffer(_const_bytes(model, t), dtype=dtype)
                if not any(int(v) in mapping for v in arr):
                    continue
                if arr.size > 8:
                    if t.shape.tolist() == [1, 1, arr.size] and np.array_equal(arr, np.arange(arr.size)):
                        report["position vector left alone"] += 1
                        continue
                    raise ValueError(f"a {arr.size}-value int constant carries the token count; not a shape")
                arr = np.array([mapping.get(int(v), int(v)) for v in arr], dtype=dtype)
                t.buffer = _new_buffer(model, arr.tobytes())
                report["int shape constants"] += 1
                continue
            if _set_shape(t, mapping):
                report["main" if gi == sig.subgraphIndex else "decompositions"] += 1
    sig.signatureKey = f"prefill_{new}".encode()
    g = model.root.subgraphs[sig.subgraphIndex]
    if g.name:
        g.name = f"prefill_{new}".encode()
    report["decomposition subgraphs"] = len(targets) - 1
    return dict(report)


def edit_decoder(source: Path, target: Path, cache: int, prefill: int) -> dict:
    """Write ``target``: the decoder section ``source`` with the new window."""
    from .tflite_edit import Model

    model = Model(source)
    try:
        before = model.signatures()
        prefills = sorted(int(s.split("_")[1]) for s in before if s.startswith("prefill_"))
        old_cache = _cache_length(model)
        out = {"signatures_before": before}
        if cache and cache != old_cache:
            if cache > old_cache:
                raise ValueError(f"the cache can only shrink ({old_cache} -> {cache})")
            out["cache"] = {"from": old_cache, "to": cache, "tensors": edit_cache(model, old_cache, cache)}
        if prefill and prefill != prefills[-1]:
            if prefill > prefills[-1] or prefill in prefills:
                raise ValueError(f"prefill {prefill}: the signatures are {before}")
            out["prefill"] = {"from": prefills[-1], "to": prefill,
                              "tensors": edit_prefill(model, prefills[-1], prefill)}
        out["bytes"] = model.save(target)
        out["signatures"] = model.signatures()
        return out
    finally:
        model.close()


def _cache_length(model) -> int:
    """The KV length: the sequence axis of the first ``kv_cache_k_*`` input of ``decode``."""
    sig = next(s for s in model.root.signatureDefs if s.signatureKey.decode() == "decode")
    g = model.root.subgraphs[sig.subgraphIndex]
    for item in sig.inputs:
        if item.name.decode().startswith("kv_cache_k_"):
            return int(g.tensors[item.tensorIndex].shape[2])
    raise ValueError("decode has no kv_cache_k_* input")


def edit_metadata(text: str, section: str, old: int, new: int) -> tuple[str, dict]:
    """The window in an unpacked metadata section (protobuf text format)."""
    counts = {}
    if section == "LlmMetadata":
        keys = ["max_num_tokens"]
    else:
        keys = ["max_history_size", "maximum_sequence_length"]
    for key in keys:
        text, counts[key] = re.subn(rf"(\b{key}:\s*){old}\b", rf"\g<1>{new}", text)
    if section == "LlmMetadata" and counts["max_num_tokens"] != 1:
        raise ValueError(f"LlmMetadata: max_num_tokens {old} found {counts['max_num_tokens']} times")
    if section == "ExecutorMetadata":
        buffers = text.count("state_buffers {")
        if counts["max_history_size"] != 1 or counts["maximum_sequence_length"] != buffers:
            raise ValueError(f"ExecutorMetadata: {counts} for {buffers} state buffers")
    return text, counts


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def build(bundle: Path, out: Path, work: Path, cache: int, prefill: int, log=print) -> dict:
    """Write ``out``: ``bundle`` with a ``cache``-token KV cache and a ``prefill``-token prefill."""
    from . import bundle as bundles

    out.parent.mkdir(parents=True, exist_ok=True)
    # Peak use: the unpacked sections, the edited decoder, then the packed bundle.
    free, needed = shutil.disk_usage(out.parent).free, 2.6 * bundle.stat().st_size
    if free < needed:
        raise OSError(f"{free / 1e9:.1f} GB free in {out.parent}; the edit needs about "
                      f"{needed / 1e9:.1f} GB while it works")
    manifest = bundles.unpack(bundle, work)
    head, blocks = bundles.read_sections(manifest)
    report: dict = {"bundle": str(bundle), "out": str(out), "cache": cache, "prefill": prefill}
    decoder = next((s for _b, s in blocks if s.kind == "prefill_decode"), None)
    if decoder is None:
        raise ValueError("the bundle has no prefill_decode section")
    log(f"  decoder section {decoder.bytes / 1e6:,.1f} MB: editing shapes ...")
    edited = work / ("window_" + decoder.path)
    report["decoder"] = edit_decoder(work / decoder.path, edited, cache, prefill)
    old_cache = report["decoder"].get("cache", {}).get("from", cache)
    text = ""
    for block, section in blocks:
        kind = re.search(r'section_type\s*=\s*"([^"]+)"', block)
        kind = kind.group(1) if kind else ""
        target = None
        if section.kind == "prefill_decode":
            target = edited
        elif kind in ("LlmMetadata", "ExecutorMetadata") and old_cache != cache:
            new_text, counts = edit_metadata((work / section.path).read_text(encoding="utf-8"),
                                             kind, old_cache, cache)
            target = work / ("window_" + section.path)
            target.write_text(new_text, encoding="utf-8", newline="\n")
            report[kind] = counts
        if target is not None:
            block = re.sub(r'(data_path\s*=\s*")[^"]+(")', lambda m: m.group(1) + target.name + m.group(2),
                           block)
        text += bundles._SECTION + block
    manifest = work / "model.window.toml"
    manifest.write_text(head + text, encoding="utf-8", newline="\n")
    bundles._run([bundles._tool("litert-lm"), "pack", str(manifest), "--output", str(out),
                  "--allow-overwrite"])
    # ``pack`` reports success on a full disk and leaves a truncated file.
    if out.stat().st_size < bundle.stat().st_size - (64 << 20):
        size = out.stat().st_size
        out.unlink()
        raise OSError(f"the packed bundle is {size / 1e6:,.0f} MB: the disk filled up while packing")
    report["bytes"] = out.stat().st_size
    report["sha256"] = _sha256(out)
    return report


def main(args) -> int:
    import json

    from . import bundle as bundles
    from . import paths

    source = Path(args.bundle)
    cache, prefill = args.cache, args.prefill
    out = Path(args.out) if args.out else (
        paths.BUILD_DIR / f"{source.parent.name}-c{cache}-p{prefill}" / "model.litertlm")
    work = out.parent / "work"
    started = time.perf_counter()
    report = build(source, out, work, cache, prefill)
    report["seconds"] = round(time.perf_counter() - started, 1)
    (out.parent / "window_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    prompt = source.parent / "prompt.json"
    if prompt.exists():
        (out.parent / "prompt.json").write_text(prompt.read_text(encoding="utf-8"), encoding="utf-8")
    if not args.keep_work:
        bundles.cleanup(work)
    dec = report["decoder"]
    print(f"signatures: {', '.join(dec['signatures_before'])} -> {', '.join(dec['signatures'])}")
    for part in ("cache", "prefill"):
        if part in dec:
            print(f"{part} {dec[part]['from']} -> {dec[part]['to']}: {dec[part]['tensors']}")
    print(f"bundle: {report['bytes']:,} bytes, sha256 {report['sha256']}  {out}")
    return 0
