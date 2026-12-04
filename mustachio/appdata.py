"""Build the app-contract dataset: draft, let the teacher rewrite, merge under guards.

``python -m mustachio appdata draft --name a1 --size 15000 --dev 600``
    generates the conversations (:mod:`mustachio.appgen`) and writes the
    teacher's jobs (``jobs.jsonl``).  Generation is seeded, so ``merge``
    rebuilds exactly the same conversations instead of serialising them;
``python -m mustachio appteacher --jobs …/jobs.jsonl --shard 0 --shards 2``
    (on a GPU, one process per card) writes ``teacher-<shard>.jsonl``;
``python -m mustachio appdata merge --name a1``
    applies the teacher's kept texts and writes ``train.jsonl``/``dev.jsonl``.

Guards (the build refuses a conversation rather than loosen them):

* a user sentence sharing >= 60% of its words with a suite sentence
  (:mod:`mustachio.appsuite`) drops the conversation;
* a held-out entity (:func:`feast_ai.agent.world.held_out`) anywhere in a
  user sentence or a reply drops it;
* every gold call is checked with the app's own validator
  (:func:`feast_ai.agent.contract.check_call`) against the tools offered and
  the codes the chat had handed out;
* the dev split is the last ``--dev`` conversations, generated in the same
  run but never trained on.
"""

from __future__ import annotations

import collections
import json
import random
import re
from pathlib import Path

from feast_ai.agent import contract
from feast_ai.agent import world as W
from feast_ai.agent.text import fold

from . import appgen, appsuite, paths

_WORD = re.compile(r"[a-z0-9]+")
SIMILARITY = 0.6


def _words(text: str) -> frozenset:
    return frozenset(_WORD.findall(fold(text)))


SUITE_WORDS = [(t, _words(t)) for t in appsuite.sentences()]
HELD = [w for w in W.held_out() if len(w) > 3]


def too_close(text: str) -> str:
    words = _words(text)
    if not words:
        return ""
    for sentence, theirs in SUITE_WORDS:
        if words == theirs or (theirs and len(words & theirs) / len(words | theirs) >= SIMILARITY):
            return sentence
    return ""


def held_out_hit(text: str) -> str:
    folded = fold(text)
    for word in HELD:
        if re.search(r"\b" + re.escape(word) + r"\b", folded):
            return word
    return ""


def gold_issues(row: dict) -> list[str]:
    """Replay the gold calls through the app's validator."""
    issues, given = [], set()
    offered: tuple[str, ...] = ()
    for m in row["messages"]:
        if m["role"] == "user":
            offered = tuple(m["offered"])
            given |= contract.codes_in(m["content"])
        elif m["role"] == "tool":
            given |= contract.codes_in(m["content"][0]["response"])
        elif m.get("tool_calls"):
            f = m["tool_calls"][0]["function"]
            check = contract.check_call(f["name"], f["arguments"], offered, given)
            if not check.ok:
                issues.append(f"{f['name']}: {check.error}")
            elif check.args != f["arguments"]:
                issues.append(f"{f['name']}: arguments not canonical {f['arguments']}")
    return issues


def data_dir(name: str) -> Path:
    return paths.DATA_DIR / name


def draft(args) -> int:
    out = data_dir(args.name)
    out.mkdir(parents=True, exist_ok=True)
    examples = appgen.build(args.size + args.dev, args.seed)
    jobs = 0
    with open(out / "jobs.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for ex in examples:
            for job in appgen.teacher_jobs(ex):
                fh.write(json.dumps(job, ensure_ascii=False) + "\n")
                jobs += 1
    meta = {"size": args.size, "dev": args.dev, "seed": args.seed, "conversations": len(examples),
            "jobs": jobs}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta))
    return 0


def merge(args) -> int:
    out = data_dir(args.name)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    examples = appgen.build(meta["size"] + meta["dev"], meta["seed"])
    # The conversations are rebuilt from the seed, not read back: if the
    # generator changed since the draft, the teacher's texts would land on the
    # wrong turns.  Refuse rather than merge them.
    drafted = {}
    with open(out / "jobs.jsonl", encoding="utf-8") as fh:
        for line in fh:
            job = json.loads(line)
            drafted[(job["id"], job["turn"])] = job["text"]
    rebuilt = {(ex.id, i): t.text for ex in examples for i, t in enumerate(ex.turns)}
    if rebuilt != drafted:
        differ = sum(1 for k in rebuilt.keys() | drafted.keys() if rebuilt.get(k) != drafted.get(k))
        print(f"the generator no longer rebuilds the drafted conversations ({differ} turns "
              "differ): draft again")
        return 1
    teacher: dict[tuple, dict] = {}
    for path in sorted(out.glob("teacher-*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            teacher[(row["id"], row["turn"])] = row
    stats = collections.Counter()
    styles = collections.Counter()
    rows = []
    for ex in examples:
        texts, replies = [], []
        for i, turn in enumerate(ex.turns):
            t = teacher.get((ex.id, i), {})
            texts.append(t.get("text") or turn.text)
            replies.append(t.get("reply") or turn.reply)
            stats["user_teacher" if "text" in t else "user_template"] += 1
            stats["reply_teacher" if "reply" in t else "reply_template"] += 1
            styles[t.get("style", "template")] += 1
        bad = next((x for x in texts if too_close(x)), "")
        if bad:
            stats["dropped_suite_sentence"] += 1
            continue
        if any(held_out_hit(x) for x in texts + replies):
            stats["dropped_held_out"] += 1
            continue
        row = appgen.render(ex, texts, replies, random.Random(ex.id))
        issues = gold_issues(row)
        if issues:
            stats["dropped_gold_invalid"] += 1
            if stats["dropped_gold_invalid"] <= 5:
                print("gold issue:", ex.id, issues[:2])
            continue
        rows.append(row)
    dev_ids = {ex.id for ex in examples[-meta["dev"]:]}
    train = [r for r in rows if r["id"] not in dev_ids]
    dev = [r for r in rows if r["id"] in dev_ids]
    for name, part in (("train", train), ("dev", dev)):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as fh:
            for r in part:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    families = collections.Counter(f for r in train for f in r["families"])
    calls = collections.Counter(m["tool_calls"][0]["function"]["name"] for r in train
                                for m in r["messages"] if m.get("tool_calls"))
    report = {"train_conversations": len(train), "dev_conversations": len(dev),
              "supervised": sum(1 for r in train for m in r["messages"] if m.get("supervise")),
              "calls": sum(calls.values()), "by_tool": dict(calls.most_common()),
              "families": dict(families.most_common()), "styles": dict(styles.most_common()),
              **dict(stats)}
    (out / "stats.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def main(args) -> int:
    return draft(args) if args.step == "draft" else merge(args)
