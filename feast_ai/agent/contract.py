"""The feast app's Mustachio contract: prompt, tools, message lines, codes, checks.

The ``native`` pipeline (:mod:`feast_ai.agent.native`) was designed in this
repository: 15 tools named after feast AI's own registry, ids like ``r_12``,
a ``[ctx]`` line, a confirm-first send.  The feast app then wrote down what
it actually serves (branch ``mustachio-ai-memory``, commit 90f494b,
3 Dec 2026), and it differs in ways a fine-tune cannot paper over:

* **16 tools**, named and shaped by the app (:data:`TOOLS`, verbatim).  Nine
  are always offered; seven more exist when memory is on;
* **codes instead of ids**: restaurants ``R1``, friends ``F1``, groups
  ``G1``, ambiguous places ``L1``.  A restaurant code comes from a result or
  from a line the app adds to the message; friend and group codes only from
  such a line.  A call with a code the chat never contained is rejected;
* **cards instead of actions**: drafting, sharing and saving only show a
  card, the user presses Gönder or Kaydet.  The model never says "gönderdim";
  the card's result carries a ``say`` sentence the app falls back on;
* **lines around the user's text**: ``(Şu an: …)`` on every message,
  ``(Hafıza: …)`` with memory, then code lines after the text
  (:func:`user_content`);
* **a tool selector**: with memory on, the app offers a subset chosen by
  keywords (:func:`select_tools`), so the declarations are not static;
* a Turkish system prompt (:func:`system`), at most three sentences after a
  tool result, at most three tools per user message, 2,048 tokens of context.

Everything here is shared by the TUI (``agent_mode = "app"``), the training
generator (``mustachio/appgen.py``) and the evaluation, so the three render
the same string.  The prompt, the declarations, the line formats and the
result shapes of :mod:`feast_ai.agent.world` are the training format: change
one and the model has to be retrained.

The Dart code that adds the lines and selects the tools is not in this
repository; :func:`annotate` and :func:`select_tools` follow the contract's
description of it, and training deliberately varies the offered subset so the
model does not depend on one selector's exact output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta

from .text import fold, tr_cap

# --------------------------------------------------------------------------
# The prompt (verbatim from the contract)
# --------------------------------------------------------------------------
SYSTEM = (
    "Adın Mustachio: feast uygulamasının samimi yemek asistanısın.\n"
    "- Türkçe ve kısa yaz, en çok üç cümle.\n"
    "- Restoran, menü, tercih ve arkadaş bilgisini yalnız araçlardan al; uydurma, araç ya da "
    "veri yoksa açıkça söyle.\n"
    "- Önce aracı çağır, soru sorma; yer söylenmezse kullanıcının çevresinde ara. Bir seferde "
    "tek araç çağır.\n"
    "- Kodları (R1, F1, G1, L1) yalnız sonuçlardan ya da mesajdan al; cevapta isim yaz, "
    "kullanıcıdan kod isteme.\n"
    "- Saat ve tarih mesajdaki (Şu an: …) satırında.\n"
    "- Taslak, gönderme ve kaydetme yalnız kart gösterir; iş, kullanıcı karttaki Gönder ya da "
    "Kaydet'e basınca olur. Kart çıkınca bunu söyle.\n"
    "- feast'te sipariş ve rezervasyon yok."
)
MEMORY_RULES = (
    "\n- (Hafıza: …) geçmiş konuşmalardır; çelişirse en yenisi geçerli.\n"
    "- Kullanıcının alerjisine ya da diyetine uymayanı önerme."
)


def system(memory: bool) -> str:
    return SYSTEM + (MEMORY_RULES if memory else "")


MAX_TOOLS_PER_MESSAGE = 3
MAX_SENTENCES = 3
CONTEXT_TOKENS = 2048

# --------------------------------------------------------------------------
# The 16 tools (verbatim JSON from the contract, in its order)
# --------------------------------------------------------------------------
_PLACE = "Place, e.g. \"Kadıköy\", or L1. Empty: near the user."
_REF = {"type": "string", "description": "e.g. R2"}
_FRIEND = {"type": "string", "description": "e.g. F1"}
_GROUP = {"type": "string", "description": "e.g. G1"}
_DATE = {"type": "string", "description": "YYYY-MM-DD"}


def _tool(name: str, description: str, properties: dict, required: list[str],
          card_only: bool = False) -> dict:
    return {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
            "card_only": card_only}


TOOLS: list[dict] = [
    _tool("search_restaurants", "Find restaurants near the user or a named place.", {
        "query": {"type": "string", "description": "Dish or cuisine, e.g. \"döner\". Empty: any"},
        "location": {"type": "string", "description": _PLACE},
        "cuisine": {"type": "string", "description": "e.g. \"kebap\""},
        "max_distance_km": {"type": "number", "description": "Max km"},
        "price_level": {"type": "string", "description": "Price band",
                        "enum": ["ucuz", "orta", "pahalı"]},
        "open_now": {"type": "boolean", "description": "Only open places"},
    }, []),
    _tool("search_dishes", "Find a dish on nearby menus.", {
        "query": {"type": "string", "description": "Dish, e.g. \"iskender\". Empty: any"},
        "location": {"type": "string", "description": _PLACE},
        "max_price": {"type": "number", "description": "Max TL"},
    }, []),
    _tool("get_menu", "Show a restaurant's menu.", {"restaurant_ref": dict(_REF)},
          ["restaurant_ref"]),
    _tool("get_restaurant_info", "A restaurant's hours, address, phone, campaigns.",
          {"restaurant_ref": dict(_REF)}, ["restaurant_ref"]),
    _tool("get_directions", "Walking time to a restaurant.", {"restaurant_ref": dict(_REF)},
          ["restaurant_ref"]),
    _tool("get_user_preferences",
          "The user's favourite cuisines, price band, diet and allergies.", {}, []),
    _tool("draft_message", "Draft message to a friend or group; does NOT send.", {
        "friend_ref": dict(_FRIEND), "group_ref": dict(_GROUP),
        "text": {"type": "string", "description": "Message in Turkish"},
    }, ["text"], card_only=True),
    _tool("share_restaurant", "Card to send a restaurant to a friend or group; does NOT send.", {
        "restaurant_ref": dict(_REF), "friend_ref": dict(_FRIEND), "group_ref": dict(_GROUP),
    }, ["restaurant_ref"], card_only=True),
    _tool("save_restaurant", "Card to save a restaurant; does NOT save.",
          {"restaurant_ref": dict(_REF)}, ["restaurant_ref"], card_only=True),
    _tool("my_visits",
          "Restaurants this user went to: day and cuisine of each, a count. All optional.", {
              "since": dict(_DATE), "until": dict(_DATE),
              "restaurant": {"type": "string", "description": "Restaurant name"},
              "cuisine": {"type": "string", "description": "e.g. \"kebap\""},
          }, []),
    _tool("my_recommendations",
          "Places you recommended to this user before: day and cuisine. All optional.", {
              "since": dict(_DATE), "until": dict(_DATE),
              "cuisine": {"type": "string", "description": "e.g. \"kebap\""},
          }, []),
    _tool("search_saved", "Restaurants and dishes this user saved in the app, with counts.", {
        "item_type": {"type": "string", "description": "Default any",
                      "enum": ["restaurant", "dish", "any"]},
        "query": {"type": "string", "description": "Words in a name"},
    }, []),
    _tool("search_posts",
          "What people posted about a restaurant in the app, with the author of each.", {
              "restaurant": {"type": "string",
                             "description": "Restaurant name or code, e.g. R2"},
          }, ["restaurant"]),
    _tool("search_shared_items", "Restaurants, menus and dishes sent in chats, by or to the user.", {
        "direction": {"type": "string", "description": "Default any",
                      "enum": ["sent", "received", "any"]},
        "item_type": {"type": "string", "description": "Default any",
                      "enum": ["restaurant", "menu", "dish", "any"]},
        "friend_ref": dict(_FRIEND), "group_ref": dict(_GROUP),
        "query": {"type": "string", "description": "Words in a name"},
    }, []),
    _tool("search_campaigns", "Running campaigns of restaurants near the user or a named place.", {
        "location": {"type": "string", "description": _PLACE},
        "query": {"type": "string", "description": "Food or restaurant words"},
    }, []),
    _tool("friend_visits", "Where the user's friends went, from their posts. All optional.", {
        "friend_ref": dict(_FRIEND),
        "query": {"type": "string", "description": "Food or restaurant words"},
        "since": dict(_DATE),
    }, []),
]
BY_NAME = {tool["name"]: tool for tool in TOOLS}
NAMES = tuple(BY_NAME)
ALWAYS = NAMES[:9]
MEMORY_ONLY = NAMES[9:]
CARD_ONLY = tuple(t["name"] for t in TOOLS if t["card_only"])
#: Tools that report what already happened (visits, shares, posts, saves).  A
#: reply about their results is not a recommendation, so the rule "Kullanıcının
#: alerjisine ya da diyetine uymayanı önerme" is not checked on it: "Emre sana
#: Adana Kebap göndermiş" is the answer, not advice.  Training applies the rule
#: the same way (``mustachio.appgen.RECOMMEND``).
REPORTS = ("my_visits", "my_recommendations", "search_saved", "search_posts",
           "search_shared_items", "friend_visits")


def ordered(names) -> tuple[str, ...]:
    """``names`` in the contract's order (the order the app declares them in)."""
    wanted = set(names)
    return tuple(n for n in NAMES if n in wanted)


def declarations(names: tuple[str, ...] | list[str] = NAMES) -> list[dict]:
    """The declarations as the template reads them (``card_only`` is the app's, not the model's)."""
    wanted = set(names)
    return [{"type": "function", "function": {
        "name": t["name"], "description": t["description"], "parameters": t["parameters"]}}
        for t in TOOLS if t["name"] in wanted]


# --------------------------------------------------------------------------
# The tool selector (memory on): keywords -> a subset, else the nine
# --------------------------------------------------------------------------
#: (folded stems, tools).  Written from the contract's description; the app's
#: Dart rules may differ in detail, which is why training varies the subset
#: (and the suite and training always add the tools a turn needs, so neither
#: measures a selector miss).  The first version offered the needed tools on
#: 17 of the suite's 25 memory turns with a call; the past-tense and "bana
#: göre" stems below were added after seeing that, so its 25 of 25 now is not
#: a held-out figure.
SELECTOR_RULES: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("kac kere", "kac kez", "kac farkli", "kac defa", "kac tane"), ("my_visits", "search_saved")),
    (("gittim", "gitmistim", "gitmisim", "gittigim", "yedim", "yemistim", "yemisim", "yedigim",
      "ictim", "ziyaret"), ("my_visits",)),
    (("onerdigin", "onerdiklerin", "bana onerdi", "onermistin", "onermissin", "onermis"),
     ("my_recommendations",)),
    (("nasil bir yer", "nasil yer", "yorum", "ne demis", "ne diyor", "yazmis", "yazmislar"),
     ("search_posts",)),
    (("ne yesem", "ne yiyelim", "oner", "acikti", "yemek", "nerede yiy", "bul", "ariyorum",
      "yer ar", "mekan ar"),
     ("search_restaurants", "search_dishes", "get_menu")),
    (("bana gore", "zevkime", "tercihlerim", "damak"), ("get_user_preferences", "search_restaurants")),
    (("attigim", "attiklarim", "gonderdi", "gonderdigim", "paylastigim", "atti", "gondermis",
      "atmis", "paylasmis"),
     ("search_shared_items",)),
    (("kaydettigim", "kaydettiklerim", "kayitli"), ("search_saved",)),
    (("kampanya", "indirim", "firsat"), ("search_campaigns",)),
    (("arkadaslarim", "arkadaslar", "gitti"), ("friend_visits",)),
    (("yuruyerek", "yurume", "kac dakika"), ("get_directions",)),
    (("adresi", "adres", "kacta kapan", "acik mi", "telefon"), ("get_restaurant_info",)),
    (("kaydet",), ("save_restaurant",)),
    (("paylas", "gonder"), ("share_restaurant",)),
    (("yaz ", "yaz.", "sor ", "sor.", "mesaj"), ("draft_message",)),
    (("menu",), ("get_menu", "search_restaurants")),  # a name the app could not code is searched first
)


def select_tools(text: str, memory: bool) -> tuple[str, ...]:
    """The subset the app offers for ``text``: rule matches, else the always-on nine."""
    if not memory:
        return ALWAYS
    folded = " " + fold(text) + " "
    chosen: set[str] = set()
    for stems, tools in SELECTOR_RULES:
        if any(stem in folded for stem in stems):
            chosen.update(tools)
    return tuple(n for n in NAMES if n in chosen) if chosen else ALWAYS


# --------------------------------------------------------------------------
# Dates and the lines around the user's text
# --------------------------------------------------------------------------
DAYS_TR = ("Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar")
DAYS_TR_SHORT = ("Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz")
DAYS_EN_SHORT = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
MONTHS_TR = ("Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos",
             "Eylül", "Ekim", "Kasım", "Aralık")


def now_line(moment) -> str:
    """``(Şu an: Perşembe 29 Ekim 2026, 20:00)`` for a ``datetime``."""
    return (f"(Şu an: {DAYS_TR[moment.weekday()]} {moment.day} {MONTHS_TR[moment.month - 1]} "
            f"{moment.year}, {moment:%H:%M})")


def day_tr(day) -> str:
    """``2026-10-26 Pzt``: how result lists write a date."""
    return f"{day:%Y-%m-%d} {DAYS_TR_SHORT[day.weekday()]}"


def day_en(day) -> str:
    """``2026-10-29 Thu``: how the memory block writes a date."""
    return f"{day:%Y-%m-%d} {DAYS_EN_SHORT[day.weekday()]}"


def date_range(phrase: str, today: date) -> tuple[str, str, str]:
    """(line text, since, until) for a date phrase, as the app resolves it.

    The app puts the line in the memory block (``- tarih: 'Geçen hafta' = …``);
    ``since``/``until`` are what a history tool should be called with.
    """
    monday = today - timedelta(days=today.weekday())
    if phrase == "geçen hafta":
        a, b = monday - timedelta(days=7), monday - timedelta(days=1)
    elif phrase == "bu hafta":
        a, b = monday, today
    elif phrase == "dün":
        a = b = today - timedelta(days=1)
    elif phrase == "geçen ay":
        first = today.replace(day=1)
        b = first - timedelta(days=1)
        a = b.replace(day=1)
    elif phrase == "bu ay":
        a, b = today.replace(day=1), today
    elif phrase == "hafta sonu":
        sat = monday - timedelta(days=2) if today.weekday() < 5 else monday + timedelta(days=5)
        a, b = sat, sat + timedelta(days=1)
    else:  # son 10 gün
        a, b = today - timedelta(days=10), today
    label = tr_cap(phrase)
    if a == b:
        line = f"'{label}' = {day_en(a)}"
    else:
        line = f"'{label}' = {a.isoformat()}..{b.isoformat()}"
    until = "" if b >= today else b.isoformat()
    return line, a.isoformat(), until


#: Date phrases the app resolves, longest first (``date_phrase`` finds them in a message).
DATE_PHRASES = ("geçen hafta", "bu hafta", "hafta sonu", "geçen ay", "bu ay", "son 10 gün", "dün")


def date_phrase(text: str) -> str:
    folded = fold(text)
    for phrase in DATE_PHRASES:
        if fold(phrase) in folded:
            return phrase
    return ""


@dataclass
class Memory:
    """What the app's memory gate lets into one message (``(Hafıza: …)``)."""

    today: object                      # a date
    facts: list[str] = field(default_factory=list)   # "alerji: yer fıstığı (… tarihinden beri)"
    dates: list[str] = field(default_factory=list)   # "'Geçen hafta' = 2026-10-19..2026-10-25"
    quotes: list[str] = field(default_factory=list)  # '2026-10-29 Thu kullanıcı: "…"'

    def block(self) -> str:
        lines = [f"(Hafıza: bugün {day_en(self.today)}; geçmiş konuşmalardan)"]
        lines += [f"- {fact}" for fact in self.facts]
        lines += [f"- tarih: {d}" for d in self.dates]
        lines += [f"- {quote}" for quote in self.quotes]
        return "\n".join(lines)

    def empty(self) -> bool:
        return not (self.facts or self.dates or self.quotes)


@dataclass
class Lines:
    """The app's parenthesised lines for one message, in the contract's order."""

    notes: list[str] = field(default_factory=list)        # (Not: …)
    friends: list[tuple[str, str]] = field(default_factory=list)      # (F1, name)
    groups: list[tuple[str, str]] = field(default_factory=list)       # (G1, name)
    restaurants: list[tuple[str, str]] = field(default_factory=list)  # (R2, name)
    ordinals: list[tuple[int, str, str]] = field(default_factory=list)  # (2, R2, name)
    there: tuple[str, str] | None = None                  # (R1, name)
    place: tuple[str, str] | None = None                  # (L2, "Cumhuriyet, Şişli")
    not_friends: list[str] = field(default_factory=list)
    not_found: list[str] = field(default_factory=list)
    app_search: dict | None = None                        # a search the app ran itself

    def after(self) -> list[str]:
        out = []
        if self.friends:
            out.append("(Arkadaş kodları: " + ", ".join(f"{c}={n}" for c, n in self.friends) + ")")
        if self.groups:
            out.append("(Grup kodları: " + ", ".join(f"{c}={n}" for c, n in self.groups) + ")")
        if self.restaurants:
            out.append("(Restoran kodları: "
                       + ", ".join(f"{c}={n}" for c, n in self.restaurants) + ")")
        out += [f"({k}. sonuç: {c}={n})" for k, c, n in self.ordinals]
        if self.there:
            out.append(f"(Orası: {self.there[0]}={self.there[1]})")
        if self.place:
            out.append(f"(Seçilen yer: {self.place[0]}={self.place[1]})")
        out += [f"(Arkadaş listesinde \"{n}\" yok.)" for n in self.not_friends]
        out += [f"(Böyle bir restoran bulunamadı: \"{n}\")" for n in self.not_found]
        if self.app_search is not None:
            out.append("(search_restaurants sonucu: " + compact_json(self.app_search) + ")")
        return out


def compact_json(value) -> str:
    import json
    return json.dumps(value, ensure_ascii=False, separators=(", ", ": "))


def user_content(text: str, moment, memory: Memory | None = None,
                 lines: Lines | None = None) -> str:
    """The user's text as the model reads it: notes, time, memory, text, code lines."""
    lines = lines or Lines()
    out = [f"(Not: {note})" for note in lines.notes]
    out.append(now_line(moment))
    if memory is not None and not memory.empty():
        out.append(memory.block())
    out.append(text)
    out += lines.after()
    return "\n".join(out)


_LINE = re.compile(r"^\((?:Not|Şu an|Hafıza|Arkadaş kodları|Grup kodları|Restoran kodları|"
                   r"\d+\. sonuç|Orası|Seçilen yer|Arkadaş listesinde|Böyle bir restoran|"
                   r"search_restaurants sonucu)\b")


def strip_lines(content: str) -> str:
    """The user's own text back out of :func:`user_content`."""
    kept, in_memory = [], False
    for line in content.split("\n"):
        if line.startswith("(Hafıza:"):
            in_memory = True
            continue
        if in_memory and line.startswith("- "):
            continue
        in_memory = False
        if _LINE.match(line):
            continue
        kept.append(line)
    return "\n".join(kept).strip()


# --------------------------------------------------------------------------
# Codes
# --------------------------------------------------------------------------
CODE = re.compile(r"^([RFGL])(\d{1,3})$")
REF_ARGS = {"restaurant_ref": "R", "friend_ref": "F", "group_ref": "G"}


@dataclass
class Codes:
    """One chat's code book: a name keeps its code for the whole chat."""

    by_kind: dict[str, dict[str, str]] = field(
        default_factory=lambda: {"R": {}, "F": {}, "G": {}, "L": {}})
    given: set[str] = field(default_factory=set)  # codes the model has been shown

    def code(self, kind: str, name: str) -> str:
        table = self.by_kind[kind]
        if name not in table:
            table[name] = f"{kind}{len(table) + 1}"
        return table[name]

    def give(self, *codes: str) -> None:
        self.given.update(codes)

    def name(self, code: str) -> str | None:
        match = CODE.match(code or "")
        if not match:
            return None
        for name, c in self.by_kind[match.group(1)].items():
            if c == code:
                return name
        return None

    def copy(self) -> "Codes":
        return Codes({k: dict(v) for k, v in self.by_kind.items()}, set(self.given))


def codes_in(value) -> set[str]:
    """Every code a result or a line hands the model."""
    import json
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return set(re.findall(r"\b([RFGL]\d{1,3})\b", text))


# --------------------------------------------------------------------------
# The app's checks on a call (before it runs)
# --------------------------------------------------------------------------
@dataclass
class CallCheck:
    name: str
    args: dict
    error: str = ""                 # why the app rejects it ("" = it runs)
    notes: list[str] = field(default_factory=list)  # what was coerced or dropped

    @property
    def ok(self) -> bool:
        return not self.error


def _coerce(spec: dict, value):
    kind = spec.get("type")
    if kind == "number":
        if isinstance(value, bool):
            raise ValueError
        if isinstance(value, (int, float)):
            return value
        text = str(value).replace(",", ".").strip()
        text = re.sub(r"\s*(tl|km|lira)$", "", text, flags=re.I)
        number = float(text)
        return int(number) if number.is_integer() else number
    if kind == "boolean":
        if isinstance(value, bool):
            return value
        if str(value).lower() in ("true", "evet", "1"):
            return True
        if str(value).lower() in ("false", "hayir", "hayır", "0"):
            return False
        raise ValueError
    text = str(value).strip()
    if "enum" in spec and text not in spec["enum"]:
        folded = {fold(e): e for e in spec["enum"]}
        if fold(text) not in folded:
            raise ValueError
        text = folded[fold(text)]
    return text


def check_call(name: str, args: dict, offered: tuple[str, ...], given: set[str]) -> CallCheck:
    """What the app does before running a call: the contract's three rejections,
    plus the schema coercion LiteRT-LM's parser leaves to the app."""
    check = CallCheck(name, dict(args or {}))
    tool = BY_NAME.get(name)
    if tool is None or name not in offered:
        check.error = f"bilinmeyen araç: {name}"
        return check
    props = tool["parameters"]["properties"]
    clean = {}
    for key, value in check.args.items():
        if key not in props:
            check.notes.append(f"dropped unknown argument {key}")
            continue
        if value in ("", None):
            continue
        try:
            clean[key] = _coerce(props[key], value)
        except (TypeError, ValueError):
            check.notes.append(f"dropped invalid {key}={value!r}")
    check.args = clean
    missing = [k for k in tool["parameters"]["required"] if k not in clean]
    if missing:
        check.error = f"eksik zorunlu argüman: {', '.join(missing)}"
        return check
    for key, value in clean.items():
        if not isinstance(value, str):
            continue
        match = CODE.match(value)
        kind = REF_ARGS.get(key)
        if kind and (not match or match.group(1) != kind):
            check.error = f"{key} bir {kind} kodu olmalı: {value}"
            return check
        if match and value not in given:
            check.error = f"sohbette verilmemiş kod: {value}"
            return check
    return check


# --------------------------------------------------------------------------
# The sentence after a result
# --------------------------------------------------------------------------
_CLAIMS_DONE = ("gonderdim", "gonderildi", "kaydettim", "kaydedildi", "yolladim", "paylastim",
                "ilettim", "attim")
_NUMBER = re.compile(r"\d+(?:[.,:]\d+)?")
_CAPITAL = re.compile(r"(?<![\w'’])([A-ZÇĞİÖŞÜ][\w'’]*)")
#: Capitalised words a sentence may use without a source.
FREE_WORDS = frozenset(fold(w) for w in (
    "Mustachio", "feast", "Gönder", "Kaydet", "Türkçe", "İstanbul", "TL", "Bu", "Şu", "O",
    "Şimdi", "Evet", "Hayır", "Tamam", "Ama", "Ve", "İstersen", "Sana", "Senin", "Sen",
    "Ben", "Bir", "Burada", "Orada", "En", "Yakında", "Çevrende", "Kart", "Taslak", "Menüde",
    "Menüsünde", "Ne", "Nasıl", "Hangi", "Hemen", "Kusura", "Maalesef", "Üzgünüm", "Rica",
    "Afiyet", "Selam", "Merhaba", "Günaydın", "İyi", "Görüşürüz", "Teşekkürler", "Bugün",
    "Yarın", "Akşam", "Öğle", "Sabah", "Gece", "Bunlardan", "Hepsi", "Biri", "İkisi", "Üçü",
    "Önce", "Sonra", "Ayrıca", "Bence", "Mesela", "Örneğin", "Ya", "Yoksa", "Kapalı", "Açık",
    "Geçen", "Bu", "Saat", "Toplam", "Hiç", "Henüz", "Yalnız", "Sadece", "Arkadaş",
    "Gönderilerde", "Kaydettiklerinde", "Kayıtlı", "Kampanya", "Fiyatı", "Yürüyerek",
    "Adres", "Adresi", "Telefon", "Hafızamda", "Daha", "Şöyle", "Çok", "Kaydetmek",
    "Göndermek", "Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar",
    "Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül",
    "Ekim", "Kasım", "Aralık", "Tabii", "Olur", "Peki", "Harika", "Süper", "Güzel",
))


def sentences(text: str) -> list[str]:
    """Sentences, split after . ! ? … followed by a space ("0.6 km" stays whole)."""
    parts = re.split(r"(?<=[.!?…])\s+", text.strip())
    return [p.strip() for p in parts if p.strip(" .!?…")]


def claims_done(text: str) -> bool:
    folded = fold(text)
    return any(word in folded for word in _CLAIMS_DONE)


@dataclass
class ReplyCheck:
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def check_reply(text: str, sources: list[str], card: bool = False,
                avoid: tuple[str, ...] = ()) -> ReplyCheck:
    """Whether a sentence the model wrote is one the app can show.

    ``sources`` are the texts it may draw on (tool results, the user's
    message, the memory block, the time line).  A number or a capitalised
    name that none of them contains is an invention; a code is a leak; more
    than three sentences breaks the contract; on a card, "gönderdim" is a lie;
    a word in ``avoid`` (an allergen the memory names) is a recommendation the
    rules forbid.
    """
    check = ReplyCheck()
    body = text.strip()
    if not body:
        check.problems.append("empty")
        return check
    if re.search(r"<\|?[a-z_\"]+\|?>", body):
        check.problems.append("markup")
    if len(sentences(body)) > MAX_SENTENCES:
        check.problems.append(f"{len(sentences(body))} sentences")
    if re.search(r"\b[RFGL]\d{1,3}\b", body):
        check.problems.append("code in the reply")
    if card and claims_done(body):
        check.problems.append("claims the card was sent or saved")
    haystack = fold(" ".join(sources))
    digits = set(_NUMBER.findall(" ".join(sources).replace(",", ".")))
    for number in _NUMBER.findall(body):
        plain = number.replace(",", ".")
        if plain not in digits and plain.split(".")[0] not in digits:
            check.problems.append(f"number {number} not in the sources")
    for sentence in sentences(body):
        tokens = sentence.split()
        for i, token in enumerate(tokens):
            word = token.strip("\"'“”(),;:.!?…")
            if not _CAPITAL.match(word):
                continue
            # A capital that only opens a sentence is not a name, unless a
            # second capitalised word follows it ("Bereket Döner").
            if i == 0 and not (len(tokens) > 1 and _CAPITAL.match(tokens[1].strip("\"'“”(,"))):
                continue
            stem = fold(re.split(r"['’]", word)[0])
            if len(stem) < 2 or stem in FREE_WORDS:
                continue
            if stem not in haystack:
                check.problems.append(f"name {word} not in the sources")
    folded = fold(body)
    for word in avoid:
        if word and fold(word) in folded:
            check.problems.append(f"mentions {word}, which the user must avoid")
    return check


_NOW = ("su an", "simdi", "hala", "acik olan", "kapali olan", "acik degil", "henuz")
_ALL = ("her iki", "ikisi de", "hepsi", "tumu", "hicbiri", "hicbir yer")


def _dicts(value) -> list[dict]:
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def _facts(results: list[dict]) -> tuple[dict, dict, dict]:
    """What the results say: open now, distance, cheapest dish price - by restaurant name."""
    opened: dict[str, bool] = {}
    km: dict[str, float] = {}
    price: dict[str, float] = {}
    for res in results:
        if not isinstance(res, dict):
            continue
        for item in _dicts(res.get("results")):
            if "name" in item:
                if "open" in item:
                    opened[item["name"]] = bool(item["open"])
                if "km" in item:
                    km[item["name"]] = float(item["km"])
        if "open_now" in res and "name" in res:
            opened[res["name"]] = bool(res["open_now"])
        for d in _dicts(res.get("dishes")):
            name = d.get("restaurant")
            if not name:
                continue
            if "km" in d:
                km[name] = float(d["km"])
            try:
                price[name] = min(price.get(name, 1e9), float(d["price"]))
            except (KeyError, ValueError):
                pass
    return opened, km, price


def fact_problems(reply: str, results: list[dict], earlier: list[dict] = ()) -> list[str]:
    """Claims the reply check cannot see: open/closed now, the nearest, the cheapest.

    Checked per clause, and only where the results settle it; a restaurant
    said to be open or closed now must have that status in a result.
    """
    _, km, price = _facts(results)  # superlatives: about this turn's list only
    opened = _facts(list(earlier) + list(results))[0]  # open now: any result says it
    names = sorted(set(opened) | set(km) | set(price), key=len, reverse=True)
    problems = []
    for sentence in sentences(reply):
        whole = fold(sentence)
        now = any(w in whole for w in _NOW)
        for clause in re.split(r",|;| ama | fakat | ancak | ise ", whole):
            mentioned = [n for n in names if fold(n) in clause]
            closed = "kapali" in clause or "acik degil" in clause
            open_ = re.search(r"\bacik\b", clause) is not None and "acik degil" not in clause
            if any(w in clause for w in ("hafiza", "bellek", "memory")):
                continue  # "hafıza kapalı": memory is off, not a restaurant
            if now and (closed != open_):
                if mentioned:
                    targets = mentioned
                elif any(w in clause for w in _ALL):
                    targets = list(opened)
                elif len(opened) == 1:
                    targets = list(opened)
                else:
                    targets = []
                for n in targets:
                    if n not in opened:
                        problems.append(f"open status of {n} not in the results")
                    elif opened[n] != open_:
                        problems.append(f"says {n} is {'open' if open_ else 'closed'}")
            if len(mentioned) == 1:
                n = mentioned[0]
                if "en yakin" in clause and len(km) > 1 and n in km and km[n] > min(km.values()):
                    problems.append(f"says {n} is the nearest")
                if any(w in clause for w in ("en ucuz", "en uygun")) and len(price) > 1 \
                        and n in price and price[n] > min(price.values()):
                    problems.append(f"says {n} is the cheapest")
    return problems


def result_sources(result: dict) -> list[str]:
    """A tool result as reply sources: its JSON plus the length of each list in it,
    so "4 yer buldum" about a four-item list counts as grounded."""
    import json
    out = [json.dumps(result, ensure_ascii=False)]
    for value in result.values():
        if isinstance(value, list):
            out.append(f"liste {len(value)}")
    return out


def card_reply(text: str, result: dict) -> tuple[str, str]:
    """The sentence shown after a card tool: the model's, or the result's ``say``.

    Returns ``(sentence, note)``; ``note`` is empty when the model's stood.
    """
    say = str(result.get("say") or "").strip()
    if not text.strip():
        return say, "empty reply after a card: the card's own sentence"
    if claims_done(text):
        return say, "claimed the card was sent or saved: the card's own sentence"
    return text, ""
