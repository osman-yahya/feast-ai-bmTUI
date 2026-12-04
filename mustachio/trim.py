"""Vocabulary trim: drop the table rows a Turkish + English app never reads.

Three tensors in the bundle have one row per vocabulary token, and the
vocabulary is 262,144 tokens for a hundred languages:

==========================  =========  ==========================
tensor                      rows x     in the shipped bundle
==========================  =========  ==========================
token embeddings            1,536      227 MB
per-layer embeddings        8,960      1,321 MB
output layer (``lm_head``)  1,536      227 MB
==========================  =========  ==========================

That is 1,774 MB of 2,862 MB (62%).  The transformer that does the thinking
never sees a token id, only rows of these tables, so removing a row changes
nothing for text that does not use its token.  This module

1. counts which tokens Turkish and English text uses (:func:`count`:
   Wikipedia, film subtitles, our own training conversations and prompt),
2. chooses the rows to keep (:func:`choose`) and closes the set under the
   tokenizer's merges, so every kept token can still be built,
3. writes a tokenizer that can no longer produce a dropped token
   (:func:`reduced_tokenizer`): a word that used one is split into smaller
   kept pieces, and a character of a dropped script into its UTF-8 bytes,
4. cuts the rows out of the three ``.tflite`` sections (:mod:`.tflite_edit`)
   and packs the bundle again.

**Token ids do not change.**  Each table keeps its rows in order and the graph
gets a 262,144-entry index in front of it (``GATHER``), so the runtime, the
stop-token ids in the metadata and the app are untouched.  On the output side
the logits of dropped tokens are fixed at ``-1e4``: the model cannot emit them.

What it is not: a change to the model.  Every kept row is copied bit for bit
and no weight of the transformer is touched.  The measured numbers are in the
workspace README.
"""

from __future__ import annotations

import gzip
import json
import shutil
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from . import paths

TRIM_DIR = paths.HOME / "trim"
CORPUS_DIR = TRIM_DIR / "corpus"
COUNTS = TRIM_DIR / "counts.npz"
HELD_OUT = TRIM_DIR / "heldout.jsonl"

VOCAB = 262_144
UNK = 3


@dataclass(frozen=True)
class Source:
    name: str
    url: str
    file: str
    kind: str            # "parquet", "csv" (one text column) or "lines" (gzip, one text per line)
    first_bytes: int = 0  # download only this much (a gzip stream can be read partially)
    column: str = "text"


_HF = "https://huggingface.co/datasets/"
#: Public text in three registers: an encyclopedia (breadth), film subtitles
#: (how people talk) and what people type - reviews of places and products,
#: tweets, Reddit comments.  The last group is there because the first two
#: miss the chat words this app is for: counted on Wikipedia and subtitles
#: alone, "idk", "lmao" and "netflix" were never seen, "btw" four times.
#: The text is only counted, never trained on or shipped.
SOURCES = (
    Source("tr-wiki", _HF + "wikimedia/wikipedia/resolve/main/20231101.tr/train-00000-of-00002.parquet",
           "tr-wiki-0.parquet", "parquet"),
    Source("en-wiki", _HF + "wikimedia/wikipedia/resolve/main/20231101.en/train-00000-of-00041.parquet",
           "en-wiki-0.parquet", "parquet"),
    Source("tr-subtitles", "https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2018/mono/tr.txt.gz",
           "tr-subtitles.part.gz", "lines", 262_144_000),
    Source("en-subtitles", "https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2018/mono/en.txt.gz",
           "en-subtitles.part.gz", "lines", 262_144_000),
    # 838k Google Maps reviews of places in Turkey, most of them restaurants and cafes.
    Source("tr-place-reviews", _HF + "opdullah/turkish-google-maps-reviews/resolve/main/train.csv",
           "tr-place-reviews.csv", "csv", column="review_text"),
    # Tweets and product reviews (cc-by-sa-4.0).
    Source("tr-tweets-reviews", _HF + "winvoker/turkish-sentiment-analysis-dataset/resolve/main/train.csv",
           "tr-tweets-reviews.csv", "csv"),
    Source("en-tweets", _HF + "gxb912/large-twitter-tweets-sentiment/resolve/main/train.csv",
           "en-tweets.csv", "csv"),
    Source("en-reddit", _HF + "HuggingFaceGECLM/REDDIT_comments/resolve/main/data/"
           "EatCheapAndHealthy-00000-of-00002-4b3d1b342b59a2e7.parquet",
           "en-reddit-food.parquet", "parquet", column="body"),
    Source("en-reddit-chat", _HF + "HuggingFaceGECLM/REDDIT_comments/resolve/main/data/"
           "relationship_advice-00000-of-00045-da08cc6ebcf82ddb.parquet",
           "en-reddit-chat.parquet", "parquet", column="body"),
)

#: Scripts whose single letters stay, so a Russian or Arabic word still
#: reaches the model as letters.  Everything else falls back to bytes.
LETTER_SCRIPTS = ("LATIN", "GREEK", "CYRILLIC", "ARABIC", "HEBREW")

#: Every Nth text of a source is not counted; it measures what the choice
#: costs on text it never saw.
HOLD_EVERY = 10
HELD_PER_SOURCE = 40_000


# --------------------------------------------------------------------------
# The corpus
# --------------------------------------------------------------------------

def fetch(source: Source, log=print) -> Path:
    path = CORPUS_DIR / source.file
    if path.exists():
        return path
    import httpx

    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    headers = {"Range": f"bytes=0-{source.first_bytes - 1}"} if source.first_bytes else {}
    log(f"  downloading {source.name} ...")
    part = path.with_suffix(path.suffix + ".part")
    with httpx.stream("GET", source.url, headers=headers, follow_redirects=True,
                      timeout=60) as response:
        response.raise_for_status()
        with open(part, "wb") as out:
            for chunk in response.iter_bytes(1 << 20):
                out.write(chunk)
    part.replace(path)
    return path


def texts(source: Source, path: Path) -> Iterator[str]:
    if source.kind == "parquet":
        import pyarrow.parquet as pq

        table = pq.ParquetFile(path)
        for group in range(table.num_row_groups):
            column = table.read_row_group(group, columns=[source.column]).column(source.column)
            for value in column:
                text = value.as_py()
                if text:
                    yield text
        return
    if source.kind == "csv":
        import pyarrow.csv as pc

        reader = pc.open_csv(path, parse_options=pc.ParseOptions(newlines_in_values=True),
                             convert_options=pc.ConvertOptions(include_columns=[source.column],
                                                               column_types={source.column: "string"}),
                             read_options=pc.ReadOptions(block_size=1 << 24))
        for batch in reader:
            for value in batch.column(0):
                text = value.as_py()
                if text:
                    yield text
        return
    try:
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as lines:
            for line in lines:
                line = line.strip()
                if line:
                    yield line
    except EOFError:  # the download stops mid-stream on purpose
        return


def own_texts(data: Path | None = None) -> Iterator[str]:
    """Everything the app itself feeds the model or expects back from it."""
    from . import dataset, schema, template, train

    prompt = schema.prompt()
    tools = prompt.declarations()
    yield template.render([prompt.system_message()], tools, add_generation_prompt=False)
    data = data or paths.DATA_DIR / "v4"
    if (data / "train.jsonl").exists():
        for example in dataset.read(data / "train.jsonl"):
            last = max(i for i, m in enumerate(example["messages"]) if m["role"] == "assistant")
            yield template.render(train.conversation_messages(example, last, prompt), None)
            yield template.target_text(example["messages"][last])
    yield from app_texts()


def app_texts(data: Path | None = None) -> Iterator[str]:
    """The app contract's share: its prompt (both memory settings, all 16
    tools), the app data's conversations and targets, and the sample world
    the TUI runs on (its names reach the model in every message)."""
    from feast_ai.agent import contract
    from feast_ai.agent import world as W

    from . import apptrain, dataset, template

    for memory in (False, True):
        yield apptrain.prefix_text(memory, contract.NAMES)
    data = data or paths.DATA_DIR / "app"
    if (data / "train.jsonl").exists():
        for row in dataset.read(data / "train.jsonl"):
            yield template.render([apptrain.clean(m) for m in row["messages"]], None)
            for message in row["messages"]:
                if message.get("supervise"):
                    yield template.target_text(message)
    world = W.sample_world()
    for r in world.restaurants:
        yield " ".join([r.name, r.district, r.area] + [d.line() for d in r.menu] + list(r.tags))
    yield " ".join(world.friends + list(world.groups) + list(world.places))


def load_tokenizer(tokenizer_json: Path | None = None):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(tokenizer_json or paths.BUILD_DIR / "base-text" / "tokenizer.json"))


def _batches(stream: Iterator[str], size: int, chars: int = 4_000_000) -> Iterator[list[str]]:
    batch, total = [], 0
    for text in stream:
        batch.append(text)
        total += len(text)
        if len(batch) >= size or total >= chars:
            yield batch
            batch, total = [], 0
    if batch:
        yield batch


def count(log=print, limit_chars: int = 0) -> dict:
    """Token frequencies per source, and a held-out sample of each.

    Writes ``counts.npz`` (one array per source, plus ``held/<source>``) and
    ``heldout.jsonl``.  Around 15 minutes on 20 cores for 3.3 GB of text.
    """
    import numpy as np

    tokenizer = load_tokenizer()
    TRIM_DIR.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, "np.ndarray"] = {}
    summary = {}
    with open(HELD_OUT, "w", encoding="utf-8") as held_file:
        streams = [(s.name, texts(s, fetch(s, log)), 4096 if s.kind == "lines" else 256)
                   for s in SOURCES]
        streams.append(("own", own_texts(), 512))
        for name, stream, size in streams:
            started = time.perf_counter()
            counted = np.zeros(VOCAB, dtype=np.int64)
            held = np.zeros(VOCAB, dtype=np.int64)
            seen_chars = saved = index = 0
            for batch in _batches(stream, size):
                keep_out = name != "own" and index % HOLD_EVERY == HOLD_EVERY - 1
                index += 1
                ids = np.fromiter((i for e in tokenizer.encode_batch_fast(batch, add_special_tokens=False)
                                   for i in e.ids), dtype=np.int64)
                (held if keep_out else counted).__iadd__(np.bincount(ids, minlength=VOCAB))
                if keep_out and saved < HELD_PER_SOURCE:
                    for text in batch[:HELD_PER_SOURCE - saved]:
                        held_file.write(json.dumps({"source": name, "text": text[:2000]},
                                                   ensure_ascii=False) + "\n")
                    saved += min(len(batch), HELD_PER_SOURCE - saved)
                seen_chars += sum(len(t) for t in batch)
                if limit_chars and seen_chars >= limit_chars:
                    break
            arrays[name] = counted
            arrays["held/" + name] = held
            summary[name] = {"chars": seen_chars, "tokens": int(counted.sum()),
                             "held_tokens": int(held.sum()),
                             "distinct": int((counted > 0).sum()),
                             "seconds": round(time.perf_counter() - started, 1)}
            log(f"  {name:13} {seen_chars / 1e6:8.0f} M chars  {counted.sum() / 1e6:7.1f} M tokens  "
                f"{(counted > 0).sum():7,} distinct  {summary[name]['seconds']:.0f} s")
    np.savez_compressed(COUNTS, **arrays)
    (TRIM_DIR / "counts.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_counts() -> dict:
    import numpy as np

    with np.load(COUNTS) as data:
        return {name: data[name] for name in data.files}


# --------------------------------------------------------------------------
# Which rows stay
# --------------------------------------------------------------------------

def _script(piece: str) -> str:
    """The script of a one-character piece: LATIN, CJK, ... or "" for a non-letter."""
    if not unicodedata.category(piece).startswith("L"):
        return ""
    try:
        return unicodedata.name(piece).split()[0]
    except ValueError:
        return "?"


def always_kept(tokenizer_json: dict) -> set[int]:
    """Rows that stay whatever the corpus says.

    Control and format tokens, the 256 byte tokens (the fallback every dropped
    character lands on) and single characters: all digits, punctuation,
    symbols and emoji, and the letters of :data:`LETTER_SCRIPTS`.
    ``<unusedN>`` placeholders go.
    """
    vocab = tokenizer_json["model"]["vocab"]
    keep = {token["id"] for token in tokenizer_json["added_tokens"]}
    for piece, index in vocab.items():
        if piece.startswith("<unused") and piece.endswith(">"):
            continue
        if index < 256 or (piece.startswith("<0x") and len(piece) == 6):
            keep.add(index)
            continue
        bare = piece.replace("▁", "")
        if len(bare) <= 1 and (not bare or _script(bare) in ("",) + LETTER_SCRIPTS):
            keep.add(index)
    return keep


def _merges(tokenizer_json: dict) -> list[tuple[str, str]]:
    return [tuple(m) if isinstance(m, list) else tuple(m.split(" ", 1))
            for m in tokenizer_json["model"]["merges"]]


def close(keep: set[int], tokenizer_json: dict) -> set[int]:
    """Add every piece a kept token can be merged from.

    BPE builds a token by merging two smaller ones, in rank order.  If the
    merge that makes a kept token survives together with both of its halves,
    the tokenizer takes exactly the steps it took before, so text made of
    kept tokens is split exactly as before.  Every merge of a kept token is
    kept, not only the one a given word used: 2.2 merges per token on
    average, so this over-includes rather than tracing each word.
    """
    vocab = tokenizer_json["model"]["vocab"]
    halves: dict[int, list[tuple[int, int]]] = {}
    for left, right in _merges(tokenizer_json):
        whole = vocab.get(left + right)
        if whole is not None and left in vocab and right in vocab:
            halves.setdefault(whole, []).append((vocab[left], vocab[right]))
    closed = set(keep)
    stack = list(keep)
    while stack:
        for left, right in halves.get(stack.pop(), ()):
            for part in (left, right):
                if part not in closed:
                    closed.add(part)
                    stack.append(part)
    return closed


def choose(counts: dict, tokenizer_json: dict, min_count: int = 1) -> tuple[list[int], dict]:
    """The kept ids, sorted, and how the set was made up."""
    import numpy as np

    total = sum(array for name, array in counts.items() if not name.startswith("held/"))
    seen = {int(i) for i in np.flatnonzero(total >= min_count)}
    fixed = always_kept(tokenizer_json)
    closed = close(seen | fixed, tokenizer_json)
    closed.add(UNK)
    held = sum(array for name, array in counts.items() if name.startswith("held/"))
    mask = np.zeros(VOCAB, dtype=bool)
    mask[sorted(closed)] = True
    report = {
        "min_count": min_count,
        "seen": len(seen), "always": len(fixed), "always_not_seen": len(fixed - seen),
        "added_by_closure": len(closed) - len(seen | fixed),
        "kept": len(closed), "kept_pct": round(100 * len(closed) / VOCAB, 2),
        "held_out_tokens": int(held.sum()),
        "held_out_tokens_dropped": int(held[~mask].sum()),
        "held_out_dropped_per_million": round(1e6 * float(held[~mask].sum()) / max(1, int(held.sum())), 1),
    }
    return sorted(closed), report


# --------------------------------------------------------------------------
# A tokenizer that cannot produce a dropped token
# --------------------------------------------------------------------------

def reduced_tokenizer(tokenizer_json: dict, keep: list[int]) -> dict:
    """The same tokenizer without the dropped pieces.  Ids are unchanged.

    A dropped multi-character piece loses the merges that build it, so its
    text stays split into the kept pieces below it.  A dropped single
    character is no longer in the alphabet, and ``byte_fallback`` (already on
    in Gemma's tokenizer) writes it as ``<0x..>`` byte tokens.
    """
    kept = set(keep)
    out = dict(tokenizer_json)
    model = dict(tokenizer_json["model"])
    vocab = {piece: index for piece, index in model["vocab"].items() if index in kept}
    model["vocab"] = vocab
    model["merges"] = [list(m) for m in _merges(tokenizer_json)
                       if m[0] in vocab and m[1] in vocab and (m[0] + m[1]) in vocab]
    out["model"] = model
    out["added_tokens"] = [t for t in tokenizer_json["added_tokens"] if t["id"] in kept]
    return out


def compare_tokenizers(original, reduced, samples: list[str], kept: set[int]) -> dict:
    """How often the reduced tokenizer splits a text differently, and that it
    never emits a dropped id."""
    changed = leaked = tokens = extra = 0
    examples = []
    for start in range(0, len(samples), 2048):
        batch = samples[start:start + 2048]
        before = original.encode_batch_fast(batch, add_special_tokens=False)
        after = reduced.encode_batch_fast(batch, add_special_tokens=False)
        for text, a, b in zip(batch, before, after):
            tokens += len(a.ids)
            leaked += sum(1 for i in b.ids if i not in kept)
            if a.ids != b.ids:
                changed += 1
                extra += len(b.ids) - len(a.ids)
                if len(examples) < 12:
                    gone = [original.id_to_token(i) for i in a.ids if i not in kept][:4]
                    examples.append({"text": text[:90], "dropped_pieces": gone})
    return {"texts": len(samples), "tokens": tokens, "texts_changed": changed,
            "texts_changed_pct": round(100 * changed / max(1, len(samples)), 3),
            "extra_tokens": extra, "dropped_ids_emitted": leaked, "examples": examples}


# --------------------------------------------------------------------------
# What a cut costs the model's language
# --------------------------------------------------------------------------

def held_out_texts(per_source_chars: int = 400_000) -> dict[str, list[str]]:
    """Held-out text per source.  Subtitle lines are joined eight at a time,
    so the model has a dialogue to read rather than one line."""
    by_source: dict[str, list[str]] = {}
    with open(HELD_OUT, encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            by_source.setdefault(row["source"], []).append(row["text"])
    out = {}
    for name, rows in by_source.items():
        if "subtitles" in name:
            rows = ["\n".join(rows[i:i + 8]) for i in range(0, len(rows), 8)]
        picked, total = [], 0
        for text in rows:
            if total >= per_source_chars:
                break
            picked.append(text)
            total += len(text)
        out[name] = picked
    return out


def language_cost(min_counts: list[int], adapter: Path | None = None, log=print) -> list[dict]:
    """Bits per character on held-out text, with the full vocabulary and with each cut.

    A cut changes two things for the model: a word that used a dropped token
    arrives as smaller pieces, and the model can no longer write a dropped
    token (its probability mass moves to the kept ones).  Bits per character
    measures both at once and does not depend on how many tokens a text is
    split into.  The model is the one that ships (text-only base + adapter),
    in bf16 on the GPU; only the tokenizer and the set of allowed output
    tokens change between rows.
    """
    import math

    import torch
    from tokenizers import Tokenizer

    from . import model as M

    base = paths.BUILD_DIR / "base-text"
    adapter = adapter or paths.RUNS_DIR / "final" / "adapter"
    tokenizer_json = json.loads((base / "tokenizer.json").read_text(encoding="utf-8"))
    counts = load_counts()
    texts_by_source = held_out_texts()
    model, _ = M.load(base, adapter if adapter.exists() else None)
    core = M.causal(model)
    device = M.main_device(model)
    cap = core.config.final_logit_softcapping
    bos = tokenizer_json["model"]["vocab"]["<bos>"]

    def bits(tokenizer, allowed, batch_texts: list[str]) -> tuple[float, int]:
        encoded = [[bos] + e.ids[:1023] for e in
                   tokenizer.encode_batch_fast(batch_texts, add_special_tokens=False)]
        order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
        total, tokens = 0.0, 0
        start = 0
        while start < len(order):
            width = len(encoded[order[start]])
            group = [order[start]]
            while (start + len(group) < len(order)
                   and (len(group) + 1) * len(encoded[order[start + len(group)]]) <= 4_096):
                group.append(order[start + len(group)])
            start += len(group)
            width = max(len(encoded[i]) for i in group)
            ids = torch.zeros((len(group), width), dtype=torch.long)
            mask = torch.zeros((len(group), width), dtype=torch.long)
            for row, i in enumerate(group):
                ids[row, :len(encoded[i])] = torch.tensor(encoded[i])
                mask[row, :len(encoded[i])] = 1
            ids, mask = ids.to(device), mask.to(device)
            with torch.no_grad():
                hidden = core.model(input_ids=ids, attention_mask=mask).last_hidden_state
                predict = mask[:, 1:].bool()
                states = hidden[:, :-1][predict]
                targets = ids[:, 1:][predict]
                for chunk in range(0, states.shape[0], 256):
                    logits = core.lm_head(states[chunk:chunk + 256]).float()
                    if cap is not None:
                        logits = torch.tanh(logits / cap) * cap
                    if allowed is not None:
                        logits = logits.masked_fill(~allowed, float("-inf"))
                    logp = torch.log_softmax(logits, dim=-1)
                    picked = logp.gather(1, targets[chunk:chunk + 256, None])
                    total -= float(picked.sum()) / math.log(2)
                tokens += int(targets.shape[0])
        return total, tokens

    rows = []
    for min_count in [0] + list(min_counts):
        if min_count:
            keep, chosen = choose(counts, tokenizer_json, min_count)
            tokenizer = Tokenizer.from_str(json.dumps(reduced_tokenizer(tokenizer_json, keep)))
            allowed = torch.zeros(VOCAB, dtype=torch.bool, device=device)
            allowed[torch.tensor(keep, device=device)] = True
            kept = chosen["kept"]
        else:
            tokenizer, allowed, kept = Tokenizer.from_str(json.dumps(tokenizer_json)), None, VOCAB
        row = {"min_count": min_count, "kept": kept, "sources": {}}
        for name, source_texts in texts_by_source.items():
            chars = sum(len(t) for t in source_texts)
            total, tokens = bits(tokenizer, allowed, source_texts)
            row["sources"][name] = {"chars": chars, "tokens": tokens,
                                    "bits_per_char": total / chars}
        rows.append(row)
        full = rows[0]["sources"]
        log(f"  min_count {min_count:>5}  rows {kept:>7,}  " + "  ".join(
            f"{name} {v['bits_per_char']:.4f} ({100 * (v['bits_per_char'] / full[name]['bits_per_char'] - 1):+.2f}%)"
            for name, v in row["sources"].items()))
    (TRIM_DIR / "cost.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


# --------------------------------------------------------------------------
# The bundle
# --------------------------------------------------------------------------

def read_tokenizer_section(path: Path) -> dict:
    """``HF_Tokenizer`` section: 8 bytes of length, then zlib of tokenizer.json."""
    import zlib

    raw = path.read_bytes()
    text = zlib.decompress(raw[8:])
    if len(text) != int.from_bytes(raw[:8], "little"):
        raise ValueError(f"{path.name}: length header does not match the content")
    return json.loads(text)


def write_tokenizer_section(tokenizer_json: dict, path: Path) -> int:
    import zlib

    text = json.dumps(tokenizer_json, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    path.write_bytes(len(text).to_bytes(8, "little") + zlib.compress(text, 9))
    return path.stat().st_size


def build(bundle: Path, out: Path, keep: list[int], work: Path, log=print) -> dict:
    """Write ``out``: ``bundle`` with every vocabulary table cut down to ``keep``."""
    import re

    import numpy as np

    from . import bundle as bundles
    from . import tflite_edit

    keep_array = np.asarray(sorted(keep), dtype=np.int64)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Peak use: the unpacked sections, then the packed bundle next to them.
    free, needed = shutil.disk_usage(out.parent).free, 2 * bundle.stat().st_size
    if free < needed:
        raise OSError(f"{free / 1e9:.1f} GB free in {out.parent}; the trim needs about "
                      f"{needed / 1e9:.1f} GB while it works")
    manifest = bundles.unpack(bundle, work)
    head, blocks = bundles.read_sections(manifest)
    sections, text = [], head
    for block, section in blocks:
        source = work / section.path
        target = work / ("trim_" + section.path)
        if 'section_type = "SP_Tokenizer"' in block:
            raise ValueError("this bundle carries a SentencePiece tokenizer; the trim rewrites "
                             "tokenizer.json (HF_Tokenizer), which is what litert-torch exports")
        if 'section_type = "HF_Tokenizer"' in block:
            size = write_tokenizer_section(
                reduced_tokenizer(read_tokenizer_section(source), keep), target)
        elif section.kind in ("embedder", "per_layer_embedder"):
            size = tflite_edit.trim_lookup(source, target, keep_array, VOCAB, UNK)["bytes"]
        elif section.kind == "prefill_decode":
            size = tflite_edit.trim_output_layer(source, target, keep_array, VOCAB)["bytes"]
        else:
            text += bundles._SECTION + block
            if section.path:
                sections.append({"section": section.kind, "before": section.bytes, "after": section.bytes})
            continue
        log(f"  {section.kind:<28}{section.bytes / 1e6:>9.1f} -> {size / 1e6:>8.1f} MB")
        try:
            source.unlink()  # the unpacked original is a second copy of the bundle
        except OSError:
            pass
        sections.append({"section": section.kind, "before": section.bytes, "after": size})
        text += bundles._SECTION + re.sub(r'(data_path\s*=\s*")[^"]+(")',
                                          lambda m: m.group(1) + target.name + m.group(2), block)
    slim = work / "model.trim.toml"
    slim.write_text(text, encoding="utf-8")
    bundles._run([bundles._tool("litert-lm"), "pack", str(slim), "--output", str(out),
                  "--allow-overwrite"])
    # ``pack`` reports success on a full disk and leaves a truncated file.
    packed = sum(item["after"] for item in sections)
    if out.stat().st_size < packed:
        size = out.stat().st_size
        out.unlink()
        raise OSError(f"the packed bundle is {size / 1e6:,.0f} MB but its sections are "
                      f"{packed / 1e6:,.0f} MB: the disk filled up while packing")
    return {"bundle": str(bundle), "out": str(out), "rows": len(keep_array),
            "before": bundle.stat().st_size, "after": out.stat().st_size, "sections": sections}


def same_replies(before: Path, after: Path) -> dict:
    """Compare two ``eval`` or two ``appeval`` reports turn by turn: is the raw
    reply the same text?  An app suite turn is its calls, rejections and
    sentence together; "exact" is the turn's pass."""
    def rows(path: Path) -> dict:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        if "rows" in report:
            return {(r["suite"], r["case"], r["turn"]): r for r in report["rows"]}
        out = {}
        for r in report.get("suite_rows", []):
            out[("app-suite", r["conv"], r["turn"])] = {
                "user": r["user"], "exact": r["pass"],
                "reply": json.dumps([r["calls"], r["rejected"], r["reply"]], ensure_ascii=False)}
        for r in report.get("dev_rows", []):
            out[("app-dev", r["id"], r["index"])] = {"user": r["family"], "exact": r["ok"],
                                                     "reply": r["got"]}
        return out

    a, b = rows(before), rows(after)
    shared = sorted(set(a) & set(b))
    different = [{"turn": list(key), "user": a[key]["user"], "before": a[key]["reply"],
                  "after": b[key]["reply"], "exact_before": a[key].get("exact"),
                  "exact_after": b[key].get("exact")}
                 for key in shared if a[key]["reply"] != b[key]["reply"]]
    return {"turns": len(shared), "only_before": len(set(a) - set(b)),
            "only_after": len(set(b) - set(a)), "identical": len(shared) - len(different),
            "exact_before": sum(bool(a[k].get("exact")) for k in shared),
            "exact_after": sum(bool(b[k].get("exact")) for k in shared),
            "different": different}


def eval_inputs() -> dict[str, list[str]]:
    """User sentences of the dev splits (the cut is chosen on these) and of the
    suites (reported, never used to choose): the 15-tool contract's and the app's."""
    from . import appsuite, dataset

    out = {}
    for name, path in (("dev", paths.DATA_DIR / "v4" / "dev.jsonl"),
                       ("app-dev", paths.DATA_DIR / "app" / "dev.jsonl")):
        if path.exists():
            out[name] = [m["content"] for example in dataset.read(path)
                         for m in example["messages"] if m["role"] == "user"]
    out["suites"] = [text for text, _words in dataset.suite_sentences()]
    out["app-suite"] = appsuite.sentences()
    return out


def main(args) -> int:
    from . import bundle as bundles

    if args.compare:
        result = same_replies(Path(args.compare[0]), Path(args.compare[1]))
        print(f"{result['identical']} of {result['turns']} replies are the same text "
              f"(exact: {result['exact_before']} before, {result['exact_after']} after)")
        for item in result["different"]:
            print(f"  {item['turn']}  {item['user']}\n    before: {item['before']}\n"
                  f"    after:  {item['after']}")
        return 0
    if args.cost:
        print("bits per character on held-out text (change against the full vocabulary):")
        language_cost([int(x) for x in args.cost.split(",")])
        return 0
    if args.count or not COUNTS.exists():
        print("counting tokens (Wikipedia, subtitles, our own conversations) ...")
        count()
    tokenizer_json = json.loads((paths.BUILD_DIR / "base-text" / "tokenizer.json")
                                .read_text(encoding="utf-8"))
    keep, chosen = choose(load_counts(), tokenizer_json, args.min_count)
    print(f"rows kept: {chosen['kept']:,} of {VOCAB:,} ({chosen['kept_pct']}%): "
          f"{chosen['seen']:,} seen in the corpus, {chosen['always_not_seen']:,} kept by rule, "
          f"{chosen['added_by_closure']:,} needed to build them")
    print(f"held-out text: {chosen['held_out_dropped_per_million']} tokens per million use a dropped row")
    from tokenizers import Tokenizer

    original = Tokenizer.from_str(json.dumps(tokenizer_json))
    reduced = Tokenizer.from_str(json.dumps(reduced_tokenizer(tokenizer_json, keep)))
    for name, inputs in eval_inputs().items():
        split = compare_tokenizers(original, reduced, inputs, set(keep))
        chosen[name + "_inputs"] = split
        print(f"{name} sentences split differently: {split['texts_changed']} of {split['texts']}"
              + "".join(f"\n    {e['text']}  {e['dropped_pieces']}" for e in split["examples"][:6]))
    if args.dry_run:
        return 0
    source = Path(args.bundle) if args.bundle else paths.BUILD_DIR / "litert-final" / "model.litertlm"
    out = Path(args.out) if args.out else source.parent.parent / (source.parent.name + "-trim") / "model.litertlm"
    work = out.parent / "work"
    started = time.perf_counter()
    report = build(source, out, keep, work)
    report.update(chosen=chosen, seconds=round(time.perf_counter() - started, 1))
    (out.parent / "keep.json").write_text(json.dumps(keep), encoding="utf-8")
    (out.parent / "trim_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    prompt = source.parent / "prompt.json"
    if prompt.exists():
        (out.parent / "prompt.json").write_text(prompt.read_text(encoding="utf-8"), encoding="utf-8")
    if not args.keep_work:
        bundles.cleanup(work)
    print(f"bundle: {report['before'] / 1e6:,.0f} -> {report['after'] / 1e6:,.0f} MB "
          f"({1 - report['after'] / report['before']:.1%} smaller)  {out}")
    return 0
