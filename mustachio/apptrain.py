"""Fine-tuning on the app contract: LoRA, or the top of the decoder trained in full.

What changes from :mod:`mustachio.train` (whose shared-prefix forward, loss
and batching are reused):

* **the prefix is not one string.**  The system text depends on whether
  memory is on, and the declarations on which tools the app's selector
  offered for that message (:mod:`feast_ai.agent.contract`).  Every sample
  carries its prefix key; a batch holds one key, and that prefix is prefilled
  once per step as before;
* **2,048 tokens of context**, as the app runs it: a sample longer than that
  is cut the way the app reopens a full chat - the last two user turns and
  what follows them;
* **two ways to train** (``--mode``):

  ``lora``    rank-16 adapters on every attention and MLP projection (the
              ``final`` recipe).  Merged before export, so the shipped model
              has exactly the base model's parameters - LoRA costs nothing on
              the phone;
  ``freeze``  no adapters: the embeddings, the per-layer embedding table and
              the lower ``--freeze-layers`` decoder layers are frozen, the
              layers above are trained in full (fp32 master weights, bf16
              compute).  Saved as the changed tensors only
              (``delta.safetensors``), applied to the base at export.

Both write the same reports, so the two can be compared on the dev split, the
held-out suite and - what decides it - after quantisation.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

from feast_ai.agent import contract

from . import paths, template
from .train import TARGETS, batches, collate, forward_loss, prefix_cache

PROMPT_NAME = "app"


@dataclass
class Sample:
    ids: list[int]
    n_context: int
    family: str
    register: str
    key: tuple


def system_message(memory: bool) -> dict:
    return {"role": "system", "content": contract.system(memory)}


def prefix_text(memory: bool, offered: tuple[str, ...]) -> str:
    return template.render([system_message(memory)], contract.declarations(offered),
                           add_generation_prompt=False)


def clean(message: dict) -> dict:
    if message["role"] == "assistant" and message.get("tool_calls"):
        return {"role": "assistant", "tool_calls": message["tool_calls"]}
    return {"role": message["role"], "content": message["content"]}


def _user_starts(messages: list[dict]) -> list[int]:
    return [i for i, m in enumerate(messages) if m["role"] == "user"]


def build_samples(rows: list[dict], tokenizer, live_share: float, seed: int,
                  max_total: int = contract.CONTEXT_TOKENS):
    """One sample per supervised assistant message; returns (samples, prefixes, stats)."""
    rng = random.Random(seed)
    samples: list[Sample] = []
    prefixes: dict[tuple, str] = {}
    prefix_len: dict[tuple, int] = {}
    stats = {"cut": 0, "skipped": 0}
    for row in rows:
        memory, messages = row["memory"], row["messages"]
        starts = _user_starts(messages)
        for index, message in enumerate(messages):
            if message["role"] != "assistant" or not message.get("supervise"):
                continue
            user = max(s for s in starts if s < index)
            offered = tuple(messages[user]["offered"])
            key = (memory, offered)
            if key not in prefixes:
                prefixes[key] = prefix_text(memory, offered)
                prefix_len[key] = len(tokenizer(prefixes[key], add_special_tokens=False)["input_ids"])
            tools = contract.declarations(offered)
            target = tokenizer(template.target_text(message), add_special_tokens=False)["input_ids"]
            live = rng.random() < live_share
            earlier = [s for s in starts if s <= user]
            for keep_from in [earlier[0]] + earlier[-2:-1] + [user]:
                history = [clean(m) for m in messages[keep_from:index]]
                text = template.render([system_message(memory)] + history, tools)
                rest = text[len(prefixes[key]):]
                if live and template.CALL_CLOSE in rest:
                    rest = template.live_history(rest)
                context = tokenizer(rest, add_special_tokens=False)["input_ids"]
                if prefix_len[key] + len(context) + len(target) <= max_total:
                    break
                stats["cut"] += 1
            else:
                stats["skipped"] += 1
                continue
            family = messages[user].get("family", "?")
            samples.append(Sample(context + target, len(context), family,
                                  "call" if message.get("tool_calls") else "text", key))
    return samples, prefixes, stats


def grouped_batches(samples: list[Sample], size: int, max_tokens: int, rng: random.Random):
    groups: dict[tuple, list[Sample]] = {}
    for s in samples:
        groups.setdefault(s.key, []).append(s)
    out = []
    for group in groups.values():
        out += batches(group, size, max_tokens, rng)
    rng.shuffle(out)
    return out


def evaluate(model, tokenizer, prefix_ids: dict, samples: list[Sample], batch: int) -> dict:
    import torch

    from .model import main_device

    device = main_device(model)
    model.eval()
    groups: dict[tuple, list[Sample]] = {}
    for s in samples:
        groups.setdefault(s.key, []).append(s)
    losses, right, total, by = [], 0, 0, {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for key, group in groups.items():
            cache = prefix_cache(model, prefix_ids[key])
            ordered = sorted(group, key=lambda s: len(s.ids))
            for start in range(0, len(ordered), batch):
                part = ordered[start:start + batch]
                ids, labels = collate(part, tokenizer.pad_token_id, device)
                loss, ok = forward_loss(model, cache, ids, labels)
                losses.append(float(loss) * len(part))
                for sample, good in zip(part, ok.tolist()):
                    hit = by.setdefault(sample.register, [0, 0])
                    hit[0] += int(good)
                    hit[1] += 1
                right += int(ok.sum())
                total += len(part)
    return {"loss": round(sum(losses) / max(total, 1), 4),
            "target_exact_pct": round(100 * right / max(total, 1), 1),
            "by_kind": {k: round(100 * a / b, 1) for k, (a, b) in sorted(by.items())},
            "targets": total}


def layers_of(model):
    from .model import causal

    return causal(model).model.layers


def setup_freeze(model, freeze_layers: int) -> list[str]:
    """Freeze everything but decoder layers >= ``freeze_layers`` (and the final norm)."""
    import torch

    for p in model.parameters():
        p.requires_grad = False
    names = []
    layers = layers_of(model)
    trainable_prefixes = [f"layers.{i}." for i in range(freeze_layers, len(layers))] + ["norm."]
    for name, p in model.named_parameters():
        short = name.split("model.", 1)[-1] if "model." in name else name
        if any(short.startswith(t) for t in trainable_prefixes):
            p.data = p.data.to(torch.float32)  # fp32 master weights; compute is autocast bf16
            p.requires_grad = True
            names.append(name)
    return names


def save_delta(model, names: list[str], out: Path) -> int:
    import torch
    from safetensors.torch import save_file

    out.mkdir(parents=True, exist_ok=True)
    wanted = set(names)
    tensors = {n: p.detach().to(torch.bfloat16).cpu().contiguous()
               for n, p in model.named_parameters() if n in wanted}
    save_file(tensors, str(out / "delta.safetensors"))
    (out / "prompt.json").write_text(json.dumps({"prompt": PROMPT_NAME}), encoding="utf-8")
    return sum(t.numel() for t in tensors.values())


def apply_delta(model, delta_dir: Path) -> int:
    """Load a ``freeze`` run's tensors into a base model (for eval and export)."""
    import torch
    from safetensors.torch import load_file

    tensors = load_file(str(delta_dir / "delta.safetensors"))
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in tensors.items():
            params[name].data.copy_(value.to(params[name].dtype))
    return len(tensors)


def main(args) -> int:
    import torch

    from . import model as M

    paths.ensure_dirs()
    data = Path(args.data)
    base = Path(args.base) if args.base else paths.BUILD_DIR / "base-text"
    run = paths.RUNS_DIR / args.run
    run.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    model, tokenizer = M.load(base)
    device = M.main_device(model)
    read = lambda p: [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x]  # noqa: E731
    train, prefixes, tstats = build_samples(read(data / "train.jsonl"), tokenizer, args.live_share,
                                            args.seed)
    dev, dev_prefixes, _ = build_samples(read(data / "dev.jsonl"), tokenizer, 0.0, args.seed)
    prefixes.update(dev_prefixes)
    prefix_ids = {k: tokenizer(v, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
                  for k, v in prefixes.items()}
    lengths = sorted(len(s.ids) for s in train)
    plens = sorted(int(v.shape[1]) for v in prefix_ids.values())
    print(f"samples: {len(train)} train, {len(dev)} dev; {len(prefixes)} distinct prefixes "
          f"({plens[0]}-{plens[-1]} tokens); cut to the app window: {tstats['cut']}, "
          f"skipped {tstats['skipped']}; per-sample tokens median {lengths[len(lengths) // 2]}, "
          f"p95 {lengths[int(len(lengths) * 0.95)]}, max {lengths[-1]}", flush=True)

    if args.mode == "lora":
        from peft import LoraConfig, get_peft_model

        config = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, bias="none",
                            target_modules=list(TARGETS), task_type="CAUSAL_LM")
        model = get_peft_model(model, config)
        names = []
    else:
        names = setup_freeze(model, args.freeze_layers)
    params = [p for p in model.parameters() if p.requires_grad]
    trainable = sum(p.numel() for p in params)
    print(f"mode {args.mode}: {trainable / 1e6:.1f} M trainable parameters", flush=True)

    before = evaluate(model, tokenizer, prefix_ids, dev, 8)
    print(f"dev before training: {before}", flush=True)
    steps_per_epoch = len(grouped_batches(train, args.batch, args.batch_tokens, random.Random(0)))
    total_steps = int(steps_per_epoch * args.epochs)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup = max(1, int(total_steps * 0.05))
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    def lr_at(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_at)
    log, window, step = [], [], 0
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model.train()
    print(f"{total_steps} steps ({steps_per_epoch} per epoch)", flush=True)

    def save() -> None:
        if args.mode == "lora":
            model.save_pretrained(run / "adapter")
            (run / "adapter" / "prompt.json").write_text(json.dumps({"prompt": PROMPT_NAME}),
                                                         encoding="utf-8")
        else:
            save_delta(model, names, run / "full")

    while step < total_steps:
        for batch in grouped_batches(train, args.batch, args.batch_tokens, rng):
            if step >= total_steps:
                break
            ids, labels = collate(batch, tokenizer.pad_token_id, device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                # under autocast too: in 'freeze' mode the trained layers hold fp32 weights
                cache = prefix_cache(model, prefix_ids[batch[0].key])
                loss, _ = forward_loss(model, cache, ids, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            window.append(float(loss.detach()))
            step += 1
            if step % 25 == 0 or step == total_steps:
                elapsed = time.perf_counter() - started
                entry = {"step": step, "loss": round(sum(window) / len(window), 4),
                         "lr": round(scheduler.get_last_lr()[0], 8), "seconds": round(elapsed, 1)}
                log.append(entry)
                window = []
                print(f"step {step}/{total_steps}  loss {entry['loss']:.4f}  {elapsed / step:.2f} s/step  "
                      f"VRAM peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
            if step % args.save_every == 0 and step < total_steps:
                save()
                checkpoint = evaluate(model, tokenizer, prefix_ids, dev, 8)
                log.append({"step": step, "dev": checkpoint})
                print(f"dev after step {step}: {checkpoint}", flush=True)
                model.train()

    seconds = time.perf_counter() - started
    after = evaluate(model, tokenizer, prefix_ids, dev, 8)
    print(f"dev after training: {after}", flush=True)
    save()
    report = {"run": args.run, "mode": args.mode, "base": str(base), "data": str(data),
              "seed": args.seed, "prompt": PROMPT_NAME, "live_share": args.live_share,
              "rank": args.rank if args.mode == "lora" else None,
              "freeze_layers": args.freeze_layers if args.mode == "freeze" else None,
              "trainable_parameters": trainable, "batch": args.batch,
              "batch_tokens": args.batch_tokens, "lr": args.lr, "steps": step,
              "epochs": args.epochs, "train_samples": len(train), "dev_samples": len(dev),
              "prefixes": len(prefixes), "window_cuts": tstats["cut"],
              "seconds": round(seconds, 1), "seconds_per_step": round(seconds / max(step, 1), 3),
              "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
              "dev_before": before, "dev_after": after, "log": log}
    (run / "train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"done: {run} ({seconds / 60:.1f} min)")
    return 0
