"""``python -m mustachio <command>`` - run from the git root, like feast AI.

Commands import their dependencies lazily: ``inspect`` and ``data`` need
nothing beyond feast AI's own requirements, while ``train`` and ``eval``
need torch, transformers and peft (``mustachio/requirements.txt``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _use_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def _cmd_inspect(args: argparse.Namespace) -> int:
    from . import weights

    source = args.source
    local = Path(source)
    if local.is_dir():
        source = local / "model.safetensors"
    header = weights.read_header(source)
    print(weights.render_breakdown(weights.breakdown(header), f"{args.source}"))
    return 0


def _cmd_strip(args: argparse.Namespace) -> int:
    from . import paths, weights

    paths.ensure_dirs()
    src = Path(args.src) if args.src else paths.repo_dir(paths.BASE_REPO)
    dst = Path(args.out) if args.out else paths.BUILD_DIR / "base-text"
    if not (src / "model.safetensors").exists():
        print(f"no checkpoint at {src} - download {paths.BASE_REPO} there first")
        return 1
    report = weights.strip_text_only(src, dst, paths.CHAT_TEMPLATE)
    print(f"text-only checkpoint: {dst}")
    print(f"  {report['source_bytes'] / 1e6:,.0f} MB -> {report['text_only_bytes'] / 1e6:,.0f} MB "
          f"({report['tensors_dropped']} vision/audio tensors dropped, "
          f"{report['tensors_kept']} kept)")
    if args.verify:
        check = weights.verify_text_only(src, dst, args.device)
        print(f"  logits vs the multimodal model on {check['probes']} prompts: "
              f"max |diff| = {check['max_abs_logit_diff']:.6g}, "
              f"same next token = {check['same_next_token']} {check['next_tokens']}")
        report.update(check)
        if check["max_abs_logit_diff"] != 0:
            print("  WARNING: the text-only copy does not reproduce the original exactly")
    (dst / "strip_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


def _cmd_bundle(args: argparse.Namespace) -> int:
    from . import bundle, paths

    paths.ensure_dirs()
    src = Path(args.src) if args.src else paths.repo_dir(paths.LITERT_REPO) / paths.LITERT_FILE
    out = Path(args.out) if args.out else paths.BUILD_DIR / (src.stem + "-text.litertlm")
    if not src.exists():
        print(f"no bundle at {src}")
        return 1
    work = paths.BUILD_DIR / (src.stem + "-unpacked")
    sections = bundle.text_only(src, out, work)
    print(bundle.render_sections(sections, src.stat().st_size, out.stat().st_size))
    print(f"text-only bundle: {out}")
    if not args.keep_work:
        bundle.cleanup(work)
    return 0


def _cmd_data(args: argparse.Namespace) -> int:
    from . import dataset

    return dataset.main(args)


def _cmd_train(args: argparse.Namespace) -> int:
    from . import train

    return train.main(args)


def _cmd_eval(args: argparse.Namespace) -> int:
    from . import evaluate

    return evaluate.main(args)


def _cmd_teacher(args: argparse.Namespace) -> int:
    from . import teacher

    args.tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    return teacher.main(args)


def _cmd_export(args: argparse.Namespace) -> int:
    from . import export

    return export.main(args)


def _cmd_trim(args: argparse.Namespace) -> int:
    from . import paths, trim

    paths.ensure_dirs()
    return trim.main(args)


def _cmd_window(args: argparse.Namespace) -> int:
    from . import paths, window

    paths.ensure_dirs()
    return window.main(args)


def _cmd_install(args: argparse.Namespace) -> int:
    from . import install

    return install.main(args)


def _cmd_appdata(args: argparse.Namespace) -> int:
    from . import appdata, paths

    paths.ensure_dirs()
    return appdata.main(args)


def _cmd_appteacher(args: argparse.Namespace) -> int:
    from . import appteacher

    return appteacher.main(args)


def _cmd_apptrain(args: argparse.Namespace) -> int:
    from . import apptrain, paths

    if not args.data:
        args.data = str(paths.DATA_DIR / "app")
    return apptrain.main(args)


def _cmd_appeval(args: argparse.Namespace) -> int:
    from . import appeval

    return appeval.main(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mustachio",
        description="Slim, train and evaluate the on-device model for feast mobile.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("inspect", help="size of each component of a checkpoint")
    p.add_argument("source", help="a local directory / .safetensors file, or owner/repo on "
                                  "Hugging Face (only the header is fetched)")
    p.set_defaults(func=_cmd_inspect)

    p = sub.add_parser("strip", help="text-only copy of the training checkpoint")
    p.add_argument("--src", help="multimodal checkpoint directory (default: the QAT base)")
    p.add_argument("--out", help="output directory (default: build/base-text)")
    p.add_argument("--verify", action="store_true",
                   help="compare logits with the multimodal model (loads both, slow)")
    p.add_argument("--device", default="cpu")
    p.set_defaults(func=_cmd_strip)

    p = sub.add_parser("bundle", help="text-only copy of a .litertlm bundle")
    p.add_argument("--src", help=".litertlm file (default: Google's Gemma 4 E2B bundle)")
    p.add_argument("--out", help="output .litertlm")
    p.add_argument("--keep-work", action="store_true", help="keep the unpacked sections")
    p.set_defaults(func=_cmd_bundle)

    p = sub.add_parser("data", help="build the training set and print its statistics")
    p.add_argument("--size", type=int, default=8000, help="training conversations")
    p.add_argument("--dev", type=int, default=400, help="in-distribution dev conversations")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--name", default="v1", help="dataset name under data/")
    p.add_argument("--out", help="output directory (default: data/<name>)")
    p.add_argument("--show", type=int, default=0, help="print N random conversations")
    p.set_defaults(func=_cmd_data)

    p = sub.add_parser("train", help="LoRA fine-tune on the generated data")
    p.add_argument("--data", help="dataset directory (default: data/v1)")
    p.add_argument("--base", help="text-only checkpoint (default: build/base-text)")
    p.add_argument("--run", default="v1", help="run name under runs/")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=0, help="stop early (smoke tests)")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch", type=int, default=16, help="most targets per step")
    p.add_argument("--batch-tokens", type=int, default=560,
                   help="most padded tokens per step (what fits a 12 GB card)")
    p.add_argument("--prompt", default="", help="prompt version (default: the newest, v1)")
    p.add_argument("--live-share", type=float, default=0.3,
                   help="share of call-in-history samples rendered as a live conversation")
    p.add_argument("--save-every", type=int, default=300,
                   help="save the adapter and score dev every N steps")
    p.add_argument("--max-len", type=int, default=640,
                   help="longest sample after the shared prefix, in tokens")
    p.add_argument("--seed", type=int, default=7)
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("eval", help="score a model on the held-out suites")
    p.add_argument("--base", help="text-only checkpoint (default: build/base-text)")
    p.add_argument("--adapter", help="LoRA adapter directory (omit for the base model)")
    p.add_argument("--bundle", help="a .litertlm file: score the quantised model on LiteRT-LM")
    p.add_argument("--prompt", default="",
                   help="prompt version (default: the one the model was trained with)")
    p.add_argument("--guard", action="store_true",
                   help="score the answers after the app-side guard")
    p.add_argument("--threads", type=int, default=8, help="CPU threads for --bundle")
    p.add_argument("--suites", default="",
                   help="comma-separated (default: all), or 'dev' for the dev split")
    p.add_argument("--data", help="dataset directory for --suites dev (default: data/v2)")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", help="report path (default: runs/eval/<name>.json)")
    p.add_argument("--name", default="", help="label for the report")
    p.add_argument("--show", action="store_true", help="print every turn")
    p.set_defaults(func=_cmd_eval)

    p = sub.add_parser("teacher", help="a larger model writes phrasings (GPU, 24 GB)")
    p.add_argument("--tasks", default="blind", help="comma-separated: blind, smalltalk, paraphrase")
    p.add_argument("--model", default="google/gemma-4-12B-it")
    p.add_argument("--data", help="dataset to paraphrase (default: data/v2)")
    p.add_argument("--sample", type=int, default=4000, help="conversations offered for rewriting")
    p.add_argument("--per-example", type=int, default=2, help="rewrites asked per conversation")
    p.add_argument("--per-prompt", type=int, default=6, help="replies asked per small-talk line")
    p.add_argument("--only", default="", help="blind: redraft these turns only (card:turn,...)")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", help="output directory (default: data/teacher)")
    p.set_defaults(func=_cmd_teacher)

    p = sub.add_parser("export", help="merge an adapter and convert it to .litertlm")
    p.add_argument("adapter", help="LoRA adapter (runs/<name>/adapter) or freeze delta (runs/<name>/full)")
    p.add_argument("--base", help="text-only checkpoint (default: build/base-text)")
    p.add_argument("--name", default="", help="names build/merged-<name> and build/litert-<name>")
    p.add_argument("--recipe", default="gemma4_mixed48_b32",
                   help="quantisation recipe: a name in assets/recipes/ or one litert-torch "
                        "knows")
    p.add_argument("--cache-length", type=int, default=4096,
                   help="KV cache the bundle is built for")
    p.add_argument("--converter", default="", help="path to litert-torch (Linux only)")
    p.add_argument("--no-convert", action="store_true", help="merge only, print the command")
    p.add_argument("--force", action="store_true", help="merge again even if it exists")
    p.set_defaults(func=_cmd_export)

    p = sub.add_parser("trim", help="cut the vocabulary tables of a bundle to Turkish + English")
    p.add_argument("--bundle", help=".litertlm to trim (default: build/litert-final)")
    p.add_argument("--out", help="output .litertlm (default: build/<name>-trim/model.litertlm)")
    p.add_argument("--min-count", type=int, default=1,
                   help="keep a token seen at least this often in the corpus")
    p.add_argument("--count", action="store_true",
                   help="count the corpus again (downloads it on first use, 1.3 GB)")
    p.add_argument("--cost", default="", metavar="N,N,...",
                   help="measure bits per character on held-out text for these thresholds (GPU)")
    p.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"),
                   help="two eval reports: are the replies the same text, turn by turn?")
    p.add_argument("--dry-run", action="store_true", help="choose the rows and stop")
    p.add_argument("--keep-work", action="store_true", help="keep the unpacked sections")
    p.set_defaults(func=_cmd_trim)

    p = sub.add_parser("window", help="shrink a bundle's KV cache and prefill buffers (shapes only)")
    p.add_argument("--bundle", required=True, help=".litertlm to edit")
    p.add_argument("--out", help="output .litertlm (default: build/<name>-c<cache>-p<prefill>/model.litertlm)")
    p.add_argument("--cache", type=int, default=2048,
                   help="KV cache positions (default 2048, the app's context)")
    p.add_argument("--prefill", type=int, default=512,
                   help="tokens of the largest prefill signature (default 512)")
    p.add_argument("--keep-work", action="store_true", help="keep the unpacked sections")
    p.set_defaults(func=_cmd_window)

    p = sub.add_parser("install", help="register a .litertlm bundle with the feast AI TUI")
    p.add_argument("bundle", nargs="?", help="bundle path (default: build/litert-final)")
    p.add_argument("--id", default="", help="model id in the catalog (default: mustachio-e2b)")
    p.add_argument("--label", default="", help="name shown in the model list")
    p.add_argument("--precision", default="", help="quantisation label if the bundle has none")
    p.add_argument("--activate", action="store_true",
                   help="also set agent mode 'native' and make it the last-used model")
    p.set_defaults(func=_cmd_install)

    p = sub.add_parser("appdata", help="app contract: draft conversations / merge the teacher's texts")
    p.add_argument("step", choices=("draft", "merge"))
    p.add_argument("--name", default="app", help="dataset name under data/")
    p.add_argument("--size", type=int, default=15000, help="training conversations (draft)")
    p.add_argument("--dev", type=int, default=600, help="dev conversations (draft)")
    p.add_argument("--seed", type=int, default=11)
    p.set_defaults(func=_cmd_appdata)

    p = sub.add_parser("appteacher", help="app contract: a larger model rewrites user texts and replies")
    p.add_argument("--jobs", required=True, help="jobs.jsonl from 'appdata draft'")
    p.add_argument("--out", default="", help="output (default: teacher-<shard>.jsonl next to the jobs)")
    p.add_argument("--model", default="", help="teacher checkpoint (default: Gemma 4 31B QAT W4A16)")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--user-share", type=float, default=0.8,
                   help="share of user messages offered for rewriting")
    p.add_argument("--tp", type=int, default=1, help="tensor parallel GPUs for the teacher")
    p.add_argument("--kv-fp8", action="store_true", help="fp8 KV cache (more requests at once)")
    p.set_defaults(func=_cmd_appteacher)

    p = sub.add_parser("apptrain", help="app contract: LoRA or partial full fine-tune")
    p.add_argument("--data", default="", help="dataset directory (default: data/app)")
    p.add_argument("--base", help="text-only checkpoint (default: build/base-text)")
    p.add_argument("--run", default="app-lora", help="run name under runs/")
    p.add_argument("--mode", choices=("lora", "freeze"), default="lora")
    p.add_argument("--rank", type=int, default=16, help="LoRA rank (--mode lora)")
    p.add_argument("--freeze-layers", type=int, default=25,
                   help="decoder layers kept frozen from the bottom (--mode freeze)")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--batch-tokens", type=int, default=2048,
                   help="most padded tokens per step (4,096 runs out of a 32 GB card)")
    p.add_argument("--live-share", type=float, default=0.3)
    p.add_argument("--save-every", type=int, default=400)
    p.add_argument("--seed", type=int, default=7)
    p.set_defaults(func=_cmd_apptrain)

    p = sub.add_parser("appeval", help="app contract: score a model on the app suite / dev split")
    p.add_argument("--base", help="text-only checkpoint (default: build/base-text)")
    p.add_argument("--adapter", help="LoRA adapter directory")
    p.add_argument("--delta", help="'freeze' run directory holding delta.safetensors")
    p.add_argument("--bundle", help="a .litertlm file: score it on LiteRT-LM (CPU)")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--suites", default="suite", help="comma-separated: suite, dev")
    p.add_argument("--data", default="", help="dataset directory for dev (default: data/app)")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", default="", help="report path (default: runs/eval/app-<name>.json)")
    p.add_argument("--name", default="", help="label for the report")
    p.add_argument("--show", action="store_true", help="print every turn")
    p.set_defaults(func=_cmd_appeval)
    return parser


def main(argv: list[str] | None = None) -> int:
    _use_utf8()
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)
