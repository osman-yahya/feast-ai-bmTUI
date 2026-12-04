"""The feast app's side of a Mustachio chat, for the TUI's ``app`` agent mode.

The app contract (:mod:`feast_ai.agent.contract`) puts a lot of work on the
app, not the model: it numbers restaurants, friends, groups and places with
codes and writes the lines that hand them over, decides when memory is
shown, picks which tools a message is sent with, rejects an invalid call
before it runs, and runs the tool.  This module does that work for the TUI,
on the app's own sample neighbourhood (:func:`feast_ai.agent.world.sample_world`,
at the real clock time), so a model trained on the contract can be chatted
with exactly as the phone would drive it:

* :meth:`AppChat.prepare` turns the user's text into the message the model
  reads (time line, memory block, the text, code lines) and the tools it is
  offered;
* :meth:`AppChat.call` checks a call the way the app does and, if it passes,
  runs it in the world (codes in the result are handed out);
* :meth:`AppChat.finish` checks the sentence (the contract's reply check and
  the open/nearest/cheapest facts) and keeps the history.

The app's understanding of the user's words ("ikincisi", "orası", a friend's
first name, "geçen hafta") is the contract's, written here as plain rules;
the real app does the same in Dart.  Nothing here repairs what the model
wrote: problems are reported, and after a card the card's own sentence
replaces a reply that claims it was sent (the contract's rule).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime

from . import contract
from . import world as W
from .contract import Codes, Lines, Memory
from .text import fold

ORDINALS = {1: ("ilk", "birinci"), 2: ("ikinci",), 3: ("ucuncu",), 4: ("dorduncu",),
            5: ("besinci",)}
THERE = ("oras", "oran", "oray", "orad", "orda", "orya", "orayi")
VENUE_WORDS = ("acik", "kac", "menu", "nerede", "nerde", "adres", "yol", "kampanya", "telefon")
MESSAGE_VERBS = ("yaz", "mesaj", "gonder", "at", "sor", "soyle", "ilet", "paylas", "yolla")
#: The context the app keeps (the contract's 2,048 tokens), in characters:
#: ~3.3 characters per token for this Turkish (measured on the training data).
WINDOW_CHARS = int(contract.CONTEXT_TOKENS * 3.3)


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", fold(text))


@dataclass
class Prepared:
    content: str                    # the user message as the model reads it
    offered: tuple[str, ...]        # tools sent with it
    lines: Lines
    memory: Memory | None
    notes: list[str] = field(default_factory=list)   # what the app recognised
    text: str = ""                  # the user's own words (a dish named here is not a recommendation)


@dataclass
class Ran:
    name: str
    args: dict
    error: str = ""                 # the app's rejection ("" = it ran)
    result: dict | None = None
    notes: list[str] = field(default_factory=list)

    def message(self) -> dict:
        """The tool message the model reads next (an error is a result too)."""
        body = self.result if self.result is not None else {"error": self.error}
        return {"role": "tool", "name": self.name,
                "content": json.dumps(body, ensure_ascii=False)}


@dataclass
class AppChat:
    memory_on: bool = True
    world: W.World = None
    codes: Codes = field(default_factory=Codes)
    shown: list[str] = field(default_factory=list)   # the last list of restaurants
    focus: str | None = None                          # the restaurant last talked about
    history: list[dict] = field(default_factory=list)
    earlier: list[dict] = field(default_factory=list)  # results of earlier messages
    sources: list[str] = field(default_factory=list)   # what a sentence may cite

    @classmethod
    def new(cls, memory_on: bool = True, now: datetime | None = None) -> "AppChat":
        now = (now or datetime.now()).replace(second=0, microsecond=0)
        return cls(memory_on=memory_on, world=W.sample_world(now=now, memory_on=memory_on))

    # ------------------------------------------------------------------
    def _give(self, kind: str, name: str) -> str:
        code = self.codes.code(kind, name)
        self.codes.give(code)
        return code

    def annotate(self, text: str) -> tuple[Lines, list[str]]:
        """The code lines the app writes for ``text``."""
        w, lines, notes = self.world, Lines(), []
        tokens = _tokens(text)
        folded = " ".join(tokens)
        # friends by first name (or full name), groups by name
        for person in w.friends:
            first = fold(person.split()[0])
            if first in tokens or fold(person) in folded:
                lines.friends.append((self._give("F", person), person))
        for group in w.groups:
            if fold(group) in folded or all(t in tokens for t in _tokens(group)):
                lines.groups.append((self._give("G", group), group))
        # restaurants named in the text
        padded = f" {folded} "
        for r in sorted(w.restaurants, key=lambda r: -len(r.name)):
            name = " ".join(_tokens(r.name))
            if f" {name} " in padded and not any(name in " ".join(_tokens(n))
                                                for _, n in lines.restaurants):
                lines.restaurants.append((self._give("R", r.name), r.name))
        # "ikincisi", "ilkini": a position in the last list
        if self.shown:
            for k, words in ORDINALS.items():
                if k <= len(self.shown) and any(t.startswith(wd) for t in tokens for wd in words):
                    name = self.shown[k - 1]
                    lines.ordinals.append((k, self._give("R", name), name))
                    break
        # "orası", "oraya": the restaurant last talked about
        if self.focus and any(t.startswith(wd) for t in tokens for wd in THERE):
            lines.there = (self._give("R", self.focus), self.focus)
        # an ambiguous place: the app asks, the user picks (here: the first)
        for name, labels in w.ambiguous.items():
            if fold(name) in tokens:
                lines.place = (self._give("L", labels[0]), labels[0])
                notes.append(f"'{name}' is ambiguous; the app picked {labels[0]}")
        # "Kerem'e mesaj at": a name the friend list does not have
        if any(t.startswith(v) for t in tokens for v in MESSAGE_VERBS):
            for word in re.findall(r"\b([A-ZÇĞİÖŞÜ][a-zçğıöşü]+)['’](?:y?[ae]|n[ae])\b", text):
                known = {fold(p.split()[0]) for p in w.friends}
                if fold(word) not in known and not any(fold(word) in fold(r.name) for r in w.restaurants) \
                        and fold(word) not in {fold(p) for p in w.places}:
                    lines.not_friends.append(word)
        # "Burger King açık mı": a venue the app could not find
        if not lines.restaurants and any(t.startswith(v) for t in tokens for v in VENUE_WORDS):
            known = {fold(x) for x in w.places} | {fold(p.split()[0]) for p in w.friends}
            for match in re.finditer(r"\b([A-ZÇĞİÖŞÜ][\w]+(?:\s+[A-ZÇĞİÖŞÜ][\w]+)+)", text):
                words = match.group(1).split()
                if match.start() == 0 and len(words) == 2 and fold(words[0]) in known:
                    continue
                if not any(fold(x) in known for x in words):
                    lines.not_found.append(match.group(1))
                    break
        return lines, notes

    def memory(self, text: str) -> Memory | None:
        """The memory gate: the user's diet always, a date phrase when one is used."""
        if not self.memory_on:
            return None
        today = self.world.now.date()
        facts = [f"{W.MEMORY_DIET[d]} ({today.replace(day=1).isoformat()} tarihinden beri)"
                 for d in self.world.diet if d in W.MEMORY_DIET]
        phrase = contract.date_phrase(text)
        dates = [contract.date_range(phrase, today)[0]] if phrase else []
        memory = Memory(today, facts, dates, [])
        return None if memory.empty() else memory

    def prepare(self, text: str) -> Prepared:
        lines, notes = self.annotate(text)
        memory = self.memory(text)
        content = contract.user_content(text, self.world.now, memory, lines)
        offered = contract.select_tools(text, True) if self.memory_on else contract.ALWAYS
        return Prepared(content, offered, lines, memory, notes, text)

    def messages(self, system_extra: str = "") -> list[dict]:
        """System + the history the app keeps: reopened with the last two user
        turns when it outgrows the window, as the contract says."""
        history = self.history
        size = sum(len(str(m.get("content", ""))) for m in history)
        if size > WINDOW_CHARS:
            users = [i for i, m in enumerate(history) if m["role"] == "user"]
            start = users[-2] if len(users) >= 2 else users[-1]
            history = history[start:]
        return [{"role": "system", "content": contract.system(self.memory_on)}] + history

    # ------------------------------------------------------------------
    def call(self, name: str, args: dict, offered: tuple[str, ...]) -> Ran:
        check = contract.check_call(name, args, offered, self.codes.given)
        ran = Ran(check.name, check.args, check.error, notes=list(check.notes))
        if not check.ok:
            return ran
        ran.result = self.world.run(check.name, dict(check.args), self.codes)
        self.codes.give(*contract.codes_in(ran.result))
        self._remember(ran.result)
        return ran

    def _remember(self, result: dict) -> None:
        items = result.get("results") or result.get("dishes") or []
        names = []
        for item in items if isinstance(items, list) else []:
            n = isinstance(item, dict) and (item.get("name") or item.get("restaurant"))
            if n and n not in names:
                names.append(n)
        if names:
            self.shown = names
            self.focus = names[0]
        elif isinstance(result.get("name"), str) and self.world.restaurant(result["name"]):
            self.focus = result["name"]
        elif isinstance(result.get("restaurant"), str) and self.world.restaurant(result["restaurant"]):
            self.focus = result["restaurant"]

    def check_sentence(self, text: str, prepared: Prepared, ran: list[Ran]) -> tuple[str, list[str]]:
        """``(sentence shown, problems)``: the contract's checks on the reply."""
        results = [r.result for r in ran if r.result is not None]
        sources = self.sources + [prepared.content] + [
            s for r in results for s in contract.result_sources(r)]
        card = bool(ran) and ran[-1].result is not None and ran[-1].name in contract.CARD_ONLY
        reports = bool(ran) and all(r.name in contract.REPORTS for r in ran)
        avoid = self.world.avoid_words(prepared.text) if self.memory_on and not reports else ()
        problems = contract.check_reply(text, sources, card, avoid).problems
        problems += contract.fact_problems(text, results, self.earlier)
        shown = text
        if card:
            shown, note = contract.card_reply(text, ran[-1].result)
            if note:
                problems.append(note)
        return shown, problems

    def finish(self, prepared: Prepared, steps: list[dict], reply: str, ran: list[Ran]) -> None:
        """Keep the turn: the user message, the calls and results, the sentence."""
        self.history.append({"role": "user", "content": prepared.content})
        self.history += steps
        self.history.append({"role": "assistant", "content": reply})
        results = [r.result for r in ran if r.result is not None]
        self.sources += [prepared.content] + [s for r in results for s in contract.result_sources(r)]
        self.earlier += results


def call_text(name: str, args: dict) -> str:
    """A call as the history keeps it (the LiteRT worker turns it back into ``tool_calls``)."""
    from .calls import render_call

    return render_call(name, args)


def describe_world(chat: AppChat) -> str:
    """One line for the transcript: where the simulated phone is."""
    w = chat.world
    return (f"sample world: {w.home}, {contract.now_line(w.now)} · {len(w.restaurants)} restaurants, "
            f"{len(w.friends)} friends ({', '.join(p.split()[0] for p in w.friends[:4])}…), "
            f"groups {', '.join(w.groups)} · memory {'on' if chat.memory_on else 'off'}"
            + (f" · diet: {', '.join(w.diet)}" if chat.memory_on and w.diet else ""))
