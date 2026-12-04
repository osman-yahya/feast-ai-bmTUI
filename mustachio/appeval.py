"""Score a model on the app contract: the held-out suite run the way the app runs it, and the dev split.

**The suite** (:mod:`mustachio.appsuite`) plays each conversation in the app's
sample neighbourhood (:func:`feast_ai.agent.world.sample_world`).  For every
user message the runner does what the app does:

* writes the message's lines: the time, the memory block when memory is on
  (the allergy, and the date range of a phrase like "geçen hafta"), the code
  lines for friends, groups, places and the restaurant the message refers to
  ("2. sonuç", "Orası", a name), and the result of a search the app ran
  itself;
* offers the tools the app's selector would (all nine always-on tools when
  memory is off; with memory on, the selector's subset plus whatever the gold
  answer needs, since the app's exact Dart rules are not in the contract);
* lets the model call up to three tools, checking each call with
  :func:`feast_ai.agent.contract.check_call` (unknown tool, missing argument,
  a code the chat never handed out) and running it in the world, then takes
  its sentence.

A turn **passes** when the calls equal the gold calls (tool, arguments and
codes, in order), the sentence passes the contract's reply check (nothing
invented, no code, no "gönderdim" after a card, three sentences at most, no
dish the allergy rules out), and it contains the ``must`` words and none of
the ``never`` ones.  A rejected call fails the turn: the app's single retry
is not modelled, so the score is what the model does unaided.

The next turn starts from the gold history (teacher forcing): the model's own
messages when its calls were right, otherwise the gold calls and results
followed by the sentence the model writes about them.  One mistake therefore
costs one turn, not the rest of the conversation.

**The dev split** scores every supervised message of ``dev.jsonl`` with the
gold history before it: a call must match the gold call, a sentence must be a
sentence (not a call) and pass the reply check.

Both backends - the PyTorch model (base, + LoRA adapter, or + a ``freeze``
run's delta) and the ``.litertlm`` bundle on LiteRT-LM's CPU backend - see the
same messages and the same declarations.
"""

from __future__ import annotations

import inspect
import json
import re
import statistics
import time
from pathlib import Path

from feast_ai.agent import contract
from feast_ai.agent import world as W
from feast_ai.agent.contract import Codes, Lines, Memory
from feast_ai.agent.text import fold

from . import appsuite, apptrain, paths, template

MAX_CALLS = contract.MAX_TOOLS_PER_MESSAGE
ALLERGY_SINCE = "2026-09-14"
PLACEHOLDER = "Tamam."

#: Arguments a model may add without changing the call: the tool's own defaults.
DEFAULTS = {
    name: {k: p.default for k, p in inspect.signature(getattr(W.World, "t_" + name)).parameters.items()
           if p.default is not inspect.Parameter.empty}
    for name in contract.NAMES
}


# --------------------------------------------------------------------------
# Backends: (memory, offered tools, messages) -> raw reply
# --------------------------------------------------------------------------
class TorchBackend:
    name = "torch"

    def __init__(self, base: Path, adapter: Path | None = None, delta: Path | None = None) -> None:
        from . import model as M

        model, tokenizer = M.load(base, adapter)
        if delta is not None:
            apptrain.apply_delta(model, delta)
        self.tokenizer = tokenizer
        self.runner = M.Runner(model, tokenizer)
        self.prefixes: dict[str, tuple] = {}

    def count(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def _use_prefix(self, prefix: str) -> None:
        r = self.runner
        if r._prefix == prefix:
            return
        if prefix in self.prefixes:
            r._prefix, (r._prefix_cache, r.prefix_tokens) = prefix, self.prefixes[prefix]
            return
        r.set_prefix(prefix)
        self.prefixes[prefix] = (r._prefix_cache, r.prefix_tokens)
        if len(self.prefixes) > 32:
            self.prefixes.pop(next(iter(self.prefixes)))

    def reply(self, memory: bool, offered: tuple[str, ...], messages: list[dict]) -> tuple[str, dict]:
        self._use_prefix(apptrain.prefix_text(memory, offered))
        prompt = template.render(messages, contract.declarations(offered))
        started = time.perf_counter()
        raw, fed, new = self.runner.complete(prompt, 200)
        return raw, {"tokens_fed": fed, "tokens_out": new,
                     "seconds": round(time.perf_counter() - started, 2)}


class BundleBackend:
    """The ``.litertlm`` on LiteRT-LM's CPU backend, a conversation per model turn."""

    name = "bundle"

    def __init__(self, bundle: Path, threads: int = 8) -> None:
        import litert_lm

        from .evaluate import _Declared

        litert_lm.set_min_log_severity(litert_lm.LogSeverity.ERROR)
        self.tool_class = type("Declared", (_Declared, litert_lm.Tool), {})
        self.engine = litert_lm.Engine(str(bundle),
                                       backend=litert_lm.Backend.CPU(thread_count=threads),
                                       max_num_tokens=4096, enable_benchmark=True)
        self.sampler = litert_lm.SamplerConfig(top_k=1, top_p=1.0, temperature=0.0, seed=7)

    def count(self, text: str) -> int:
        return len(self.engine.tokenize(text.replace(template.BOS, "", 1))) + 1

    def reply(self, memory: bool, offered: tuple[str, ...], messages: list[dict]) -> tuple[str, dict]:
        tools = [self.tool_class(d) for d in contract.declarations(offered)]
        started = time.perf_counter()
        conversation = self.engine.create_conversation(
            messages=messages[:-1], tools=tools, automatic_tool_calling=False,
            sampler_config=self.sampler, max_output_tokens=200)
        try:
            answer = conversation.send_message(messages[-1])
        except RuntimeError as exc:
            from feast_ai.engine.litert_worker import recover_raw

            raw = recover_raw(str(exc))
            if raw is None:
                raise
            return raw, {"seconds": round(time.perf_counter() - started, 2),
                         "runtime_parse_error": True}
        stats = {"seconds": round(time.perf_counter() - started, 2)}
        try:
            info = conversation.get_benchmark_info()
            stats.update(tokens_fed=int(info.last_prefill_token_count),
                         tokens_out=int(info.last_decode_token_count),
                         prefill_tps=round(info.last_prefill_tokens_per_second, 1),
                         decode_tps=round(info.last_decode_tokens_per_second, 1))
        except RuntimeError:
            pass
        calls = answer.get("tool_calls") or []
        if calls:
            function = calls[0]["function"]
            return template.call_text(function["name"], function.get("arguments") or {}), stats
        parts = answer.get("content") or []
        if isinstance(parts, str):
            return parts, stats
        return "".join(p.get("text", "") for p in parts if p.get("type") == "text"), stats


# --------------------------------------------------------------------------
# Shared pieces
# --------------------------------------------------------------------------
def tool_message(name: str, result: dict) -> dict:
    return {"role": "tool", "content": [{"type": "tool_response", "name": name, "response": result}]}


def fit(backend, memory: bool, offered: tuple[str, ...], messages: list[dict]) -> tuple[list[dict], int]:
    """The app's 2,048-token window: reopen with the last two user turns, then the last one."""
    system = [apptrain.system_message(memory)]
    tools = contract.declarations(offered)
    users = [i for i, m in enumerate(messages) if m["role"] == "user"]
    for start in [0] + users[-2:-1] + users[-1:]:
        kept = system + messages[start:]
        tokens = backend.count(template.render(kept, tools))
        if tokens <= contract.CONTEXT_TOKENS:
            return kept, tokens
    return kept, tokens


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", fold(text)))


def value_match(key: str, got, want) -> bool:
    if isinstance(want, bool) or isinstance(got, bool):
        return got is want
    if isinstance(want, (int, float)):
        return isinstance(got, (int, float)) and float(got) == float(want)
    g, w = fold(str(got)).strip(" .!?"), fold(str(want)).strip(" .!?")
    if contract.CODE.match(str(want)):
        return str(got) == str(want)
    if key == "text":  # a draft: the user's words; punctuation and a capital may differ
        a, b = _words(g), _words(w)
        return len(a & b) / max(1, len(a | b)) >= 0.6
    if key == "location":
        return g.startswith(w) or w.startswith(g)
    if key in ("query", "restaurant", "cuisine"):
        gw, ww = g.split(), w.split()
        return len(gw) == len(ww) and all(W._norm(x)[:5] == W._norm(y)[:5] for x, y in zip(gw, ww))
    return g == w


def args_match(name: str, got: dict, want: dict) -> bool:
    for key, value in want.items():
        if key not in got or not value_match(key, got[key], value):
            return False
    defaults = DEFAULTS.get(name, {})
    for key, value in got.items():
        if key in want:
            continue
        if key in defaults and fold(str(value)) == fold(str(defaults[key])):
            continue
        return False
    return True


def resolve(args: dict, codes: Codes) -> dict:
    """``@R:Name`` -> the code the chat gives that name."""
    out = {}
    for key, value in args.items():
        if isinstance(value, str) and value.startswith("@") and value[2:3] == ":":
            out[key] = codes.code(value[1], value[3:])
        else:
            out[key] = value
    return out


def has(text: str, item) -> bool:
    options = item if isinstance(item, tuple) else (item,)
    folded = fold(text)
    return any(fold(o) in folded for o in options)


# --------------------------------------------------------------------------
# The suite
# --------------------------------------------------------------------------
def _memory(world: W.World, t: appsuite.T) -> Memory:
    from .appgen import date_range

    today = world.now.date()
    facts = [f"{W.MEMORY_DIET[d]} ({ALLERGY_SINCE} tarihinden beri)" for d in world.diet
             if d in W.MEMORY_DIET]
    dates = [date_range(t.phrase, today)[0]] if t.phrase else []
    return Memory(today, facts, dates, [])


def _named_restaurant(t: appsuite.T) -> str:
    for _, args in t.calls:
        for value in args.values():
            if isinstance(value, str) and value.startswith("@R:"):
                return value[3:]
    return ""


def _lines(t: appsuite.T, world: W.World, codes: Codes) -> Lines:
    lines = Lines()

    def give(kind: str, name: str) -> str:
        code = codes.code(kind, name)
        codes.give(code)
        return code

    lines.friends = [(give("F", n), n) for n in t.friends]
    lines.groups = [(give("G", n), n) for n in t.groups]
    target = _named_restaurant(t)
    if t.refer and target:
        code = give("R", target)
        if t.refer[0] == "ordinal":
            lines.ordinals = [(t.refer[1], code, target)]
        elif t.refer[0] == "there":
            lines.there = (code, target)
        else:
            lines.restaurants = [(code, target)]
    if t.place:
        lines.place = (give("L", t.place), t.place)
    lines.not_friends = list(t.not_friends)
    lines.not_found = list(t.not_found)
    if t.app_search is not None:
        lines.app_search = world.run("search_restaurants", resolve(t.app_search, codes), codes)
    return lines


def _offered(t: appsuite.T, memory: bool) -> tuple[str, ...]:
    if not memory:
        return contract.ALWAYS
    return contract.ordered(set(contract.select_tools(t.text, True)) | {n for n, _ in t.calls})


def _show_call(name: str, args: dict) -> str:
    return f"{name}({json.dumps(args, ensure_ascii=False)})"


def run_suite(backend, limit: int = 0, show: bool = False) -> list[dict]:
    rows: list[dict] = []
    convs = appsuite.SUITE[:limit] if limit else appsuite.SUITE
    for conv in convs:
        world = W.sample_world(memory_on=conv.memory)
        codes = Codes()
        history: list[dict] = []
        sources: list[str] = []
        earlier: list[dict] = []  # every result the chat has seen
        for index, t in enumerate(conv.turns):
            moment = world.now.replace(minute=min(59, world.now.minute + 2 * index))
            lines = _lines(t, world, codes)
            memory = _memory(world, t) if conv.memory else None
            content = contract.user_content(t.text, moment, memory, lines)
            offered = _offered(t, conv.memory)
            user = {"role": "user", "content": content}
            turn_sources = sources + [content]
            trial = codes.copy()
            messages = history + [user]
            calls: list[tuple[str, dict]] = []
            results: list[tuple[str, dict]] = []
            rejected, reply, seconds, tokens = "", "", 0.0, 0
            for hop in range(MAX_CALLS + 1):
                prompt, n = fit(backend, conv.memory, offered, messages)
                tokens = max(tokens, n)
                raw, stats = backend.reply(conv.memory, offered, prompt)
                seconds += stats.get("seconds", 0.0)
                kind, a, b = template.parse_reply(raw)
                if kind == "error":
                    rejected = f"unparseable call: {a}"
                    break
                if kind == "text":
                    reply = a
                    break
                if hop == MAX_CALLS:
                    rejected = "a fourth call"
                    break
                check = contract.check_call(a, b, offered, trial.given)
                calls.append((check.name, check.args))
                if not check.ok:
                    rejected = check.error
                    break
                result = world.run(check.name, dict(check.args), trial)
                trial.give(*contract.codes_in(result))
                results.append((check.name, result))
                messages = messages + [template.assistant_call(check.name, check.args),
                                       tool_message(check.name, result)]
            gold = [(n, resolve(a, trial)) for n, a in t.calls]
            calls_ok = (not rejected and len(calls) == len(gold)
                        and all(c[0] == g[0] and args_match(c[0], c[1], g[1])
                                for c, g in zip(calls, gold)))
            reply_sources = turn_sources + [s for _, r in results for s in contract.result_sources(r)]
            card = bool(results) and results[-1][0] in contract.CARD_ONLY
            reports = bool(t.calls) and all(n in contract.REPORTS for n, _ in t.calls)
            avoid = world.avoid_words(t.text) if conv.memory and not reports else ()
            problems = (contract.check_reply(reply, reply_sources, card, avoid).problems
                        + contract.fact_problems(reply, [r for _, r in results], earlier)) if reply \
                else ["no sentence"]
            missing = [m for m in t.must if not has(reply, m)]
            said = [n for n in t.never if has(reply, n)]
            shown = contract.card_reply(reply, results[-1][1])[0] if card else reply
            row = {"conv": conv.id, "group": conv.group, "turn": index, "user": t.text,
                   "memory": conv.memory, "offered": len(offered),
                   "gold": [_show_call(n, a) for n, a in gold],
                   "calls": [_show_call(n, a) for n, a in calls], "rejected": rejected,
                   "calls_ok": calls_ok, "reply": reply, "shown": shown,
                   "reply_problems": problems, "missing": [str(m) for m in missing], "said": said,
                   "reply_ok": not problems, "words_ok": not missing and not said,
                   "pass": calls_ok and not problems and not missing and not said,
                   "seconds": round(seconds, 2), "prompt_tokens": tokens}
            rows.append(row)
            if show:
                mark = "ok " if row["pass"] else "BAD"
                print(f"  {mark} [{conv.id}.{index}] {t.text}\n"
                      f"        calls {row['calls'] or '-'}"
                      + (f"   (gold {row['gold']})" if not calls_ok else "")
                      + (f"   REJECTED: {rejected}" if rejected else "")
                      + f"\n        -> {reply[:200]}"
                      + (f"   problems {problems}" if problems else "")
                      + (f"   missing {row['missing']}" if missing else "")
                      + (f"   said {said}" if said else ""), flush=True)
            # ---- the history the next turn starts from ----
            if calls_ok and reply:
                history = messages + [{"role": "assistant", "content": reply}]
                codes = trial
                sources = reply_sources
                earlier += [r for _, r in results]
                continue
            forced = history + [user]
            forced_sources = list(turn_sources)
            for name, args in t.calls:
                real = resolve(args, codes)
                codes.give(*[v for v in real.values() if isinstance(v, str) and contract.CODE.match(v)])
                result = world.run(name, real, codes)
                codes.give(*contract.codes_in(result))
                forced += [template.assistant_call(name, real), tool_message(name, result)]
                forced_sources += contract.result_sources(result)
                earlier.append(result)
            prompt, _ = fit(backend, conv.memory, offered, forced)
            raw, _ = backend.reply(conv.memory, offered, prompt)
            kind, text, _ = template.parse_reply(raw)
            history = forced + [{"role": "assistant",
                                 "content": text if kind == "text" and text else PLACEHOLDER}]
            sources = forced_sources
    return rows


def summarise_suite(rows: list[dict]) -> dict:
    def one(part: list[dict]) -> dict:
        n = max(1, len(part))
        return {"turns": len(part),
                "pass_pct": round(100 * sum(r["pass"] for r in part) / n, 1),
                "calls_ok_pct": round(100 * sum(r["calls_ok"] for r in part) / n, 1),
                "reply_ok_pct": round(100 * sum(r["reply_ok"] for r in part) / n, 1),
                "words_ok_pct": round(100 * sum(r["words_ok"] for r in part) / n, 1),
                "rejected": sum(bool(r["rejected"]) for r in part)}

    groups = sorted({r["group"] for r in rows})
    rejected: dict[str, int] = {}
    for r in rows:
        if r["rejected"]:
            key = r["rejected"].split(":")[0]
            rejected[key] = rejected.get(key, 0) + 1
    problems: dict[str, int] = {}
    for r in rows:
        for p in r["reply_problems"]:
            key = re.sub(r"\b(number|name|mentions) .*", r"\1 …", p)
            problems[key] = problems.get(key, 0) + 1
    seconds = [r["seconds"] for r in rows if r["seconds"]]
    return {"all": one(rows), "by_group": {g: one([r for r in rows if r["group"] == g]) for g in groups},
            "rejections": rejected, "reply_problems": problems,
            "median_seconds_per_turn": round(statistics.median(seconds), 2) if seconds else None,
            "max_prompt_tokens": max((r["prompt_tokens"] for r in rows), default=0)}


# --------------------------------------------------------------------------
# The dev split
# --------------------------------------------------------------------------
def dev_avoid(data: Path) -> dict[tuple[str, int], tuple[str, ...]]:
    """The dishes each drafted turn's diet rules out, by ``(conversation, user turn)``:
    the draft records them (``jobs.jsonl``) for the turns that recommend."""
    out: dict[tuple[str, int], tuple[str, ...]] = {}
    jobs = data / "jobs.jsonl"
    if jobs.exists():
        with open(jobs, encoding="utf-8") as fh:
            for line in fh:
                job = json.loads(line)
                if job.get("avoid"):
                    out[(job["id"], job["turn"])] = tuple(job["avoid"])
    return out


def run_dev(backend, rows: list[dict], limit: int = 0, show: bool = False,
            avoid: dict[tuple[str, int], tuple[str, ...]] | None = None) -> list[dict]:
    out: list[dict] = []
    for row in rows[:limit] if limit else rows:
        memory, messages = row["memory"], row["messages"]
        offered: tuple[str, ...] = ()
        turn = -1
        given: set[str] = set()
        sources: list[str] = []
        earlier: list[dict] = []
        current: list[dict] = []  # results since the last user message
        for i, message in enumerate(messages):
            if message["role"] == "user":
                turn += 1
                offered = tuple(message["offered"])
                earlier += current
                current = []
                given |= contract.codes_in(message["content"])
                sources.append(message["content"])
                family = message.get("family", "?")
                continue
            if message["role"] == "tool":
                response = message["content"][0]["response"]
                current.append(response)
                given |= contract.codes_in(response)
                sources += contract.result_sources(response)
                continue
            if not message.get("supervise"):
                continue
            context = [apptrain.clean(m) for m in messages[:i]]
            prompt, tokens = fit(backend, memory, offered, context)
            raw, stats = backend.reply(memory, offered, prompt)
            kind, a, b = template.parse_reply(raw)
            entry = {"id": row["id"], "index": i, "family": family, "kind": kind,
                     "seconds": stats.get("seconds"), "prompt_tokens": tokens}
            if message.get("tool_calls"):
                f = message["tool_calls"][0]["function"]
                entry["want"] = "call"
                entry["gold"] = _show_call(f["name"], f["arguments"])
                if kind == "call":
                    check = contract.check_call(a, b, offered, given)
                    entry["got"] = _show_call(check.name, check.args)
                    entry["invalid"] = check.error
                    entry["name_ok"] = check.name == f["name"]
                    entry["exact"] = check.ok and check.args == f["arguments"] and entry["name_ok"]
                    entry["ok"] = check.ok and entry["name_ok"] and args_match(check.name, check.args,
                                                                               f["arguments"])
                else:
                    entry.update(got=a[:200], invalid="", name_ok=False, exact=False, ok=False)
            else:
                entry["want"] = "text"
                last = messages[i - 1]
                card = last["role"] == "tool" and last["content"][0]["name"] in contract.CARD_ONLY
                if kind == "text":
                    ruled_out = (avoid or {}).get((row["id"], turn), ())
                    problems = (contract.check_reply(a, sources, card, ruled_out).problems
                                + contract.fact_problems(a, current, earlier))
                    entry.update(got=a, problems=problems, ok=not problems)
                else:
                    entry.update(got=raw[:200], problems=["not a sentence"], ok=False)
            out.append(entry)
            if show and not entry["ok"]:
                print(f"  BAD [{row['id']}:{i} {family}] want {entry.get('gold', 'text')}\n"
                      f"        got {entry['got'][:200]} {entry.get('problems', '') or entry.get('invalid', '')}",
                      flush=True)
    return out


def summarise_dev(rows: list[dict]) -> dict:
    calls = [r for r in rows if r["want"] == "call"]
    texts = [r for r in rows if r["want"] == "text"]
    pct = lambda a, b: round(100 * a / max(1, b), 1)  # noqa: E731
    by_family: dict[str, list[int]] = {}
    for r in rows:
        hit = by_family.setdefault(r["family"], [0, 0])
        hit[0] += int(r["ok"])
        hit[1] += 1
    return {"targets": len(rows), "ok_pct": pct(sum(r["ok"] for r in rows), len(rows)),
            "calls": len(calls), "call_ok_pct": pct(sum(r["ok"] for r in calls), len(calls)),
            "call_exact_pct": pct(sum(r["exact"] for r in calls), len(calls)),
            "call_name_pct": pct(sum(r["name_ok"] for r in calls), len(calls)),
            "missed_calls": sum(r["kind"] != "call" for r in calls),
            "invalid_calls": sum(bool(r.get("invalid")) for r in calls),
            "texts": len(texts), "text_ok_pct": pct(sum(r["ok"] for r in texts), len(texts)),
            "needless_calls": sum(r["kind"] == "call" for r in texts),
            "by_family": {f: pct(a, b) for f, (a, b) in sorted(by_family.items())}}


# --------------------------------------------------------------------------
def render(summary: dict, title: str) -> str:
    a = summary["all"]
    lines = [f"{title}: {a['turns']} turns, pass {a['pass_pct']}%  (calls {a['calls_ok_pct']}%, "
             f"reply {a['reply_ok_pct']}%, words {a['words_ok_pct']}%, rejected {a['rejected']})"]
    for g, s in summary["by_group"].items():
        lines.append(f"  {g:<9} {s['turns']:>3} turns  pass {s['pass_pct']:>5}%  calls {s['calls_ok_pct']:>5}%  "
                     f"reply {s['reply_ok_pct']:>5}%")
    if summary["rejections"]:
        lines.append(f"  rejected calls: {summary['rejections']}")
    if summary["reply_problems"]:
        lines.append(f"  reply problems: {summary['reply_problems']}")
    return "\n".join(lines)


def main(args) -> int:
    paths.ensure_dirs()
    base = Path(args.base) if args.base else paths.BUILD_DIR / "base-text"
    if args.bundle:
        backend = BundleBackend(Path(args.bundle), args.threads)
        name = args.name or Path(args.bundle).parent.name
    else:
        adapter = Path(args.adapter) if args.adapter else None
        delta = Path(args.delta) if args.delta else None
        backend = TorchBackend(base, adapter, delta)
        name = args.name or (adapter or delta or Path("base")).name
        if name in ("adapter", "full"):
            name = (adapter or delta).parent.name
    report: dict = {"name": name, "backend": backend.name, "bundle": args.bundle or None,
                    "adapter": args.adapter or None, "delta": args.delta or None}
    started = time.perf_counter()
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    if "suite" in suites:
        rows = run_suite(backend, args.limit, args.show)
        report["suite"] = summarise_suite(rows)
        report["suite_rows"] = rows
        print(render(report["suite"], f"{name} / app suite"), flush=True)
    if "dev" in suites:
        data = Path(args.data) if args.data else paths.DATA_DIR / "app"
        dev = [json.loads(x) for x in (data / "dev.jsonl").read_text(encoding="utf-8").splitlines() if x]
        rows = run_dev(backend, dev, args.limit, args.show, dev_avoid(data))
        report["dev"] = summarise_dev(rows)
        report["dev_rows"] = rows
        d = report["dev"]
        print(f"{name} / dev: {d['targets']} targets, ok {d['ok_pct']}%  calls {d['call_ok_pct']}% "
              f"(exact {d['call_exact_pct']}%, tool {d['call_name_pct']}%, missed {d['missed_calls']}, "
              f"invalid {d['invalid_calls']})  sentences {d['text_ok_pct']}% "
              f"(needless calls {d['needless_calls']})", flush=True)
    report["seconds"] = round(time.perf_counter() - started, 1)
    out = Path(args.out) if args.out else paths.RUNS_DIR / "eval" / f"app-{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"report: {out}")
    return 0
