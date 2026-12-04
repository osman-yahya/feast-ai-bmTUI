"""A larger model writes the app conversations' Turkish; code decides what it may keep.

:mod:`mustachio.appgen` writes every turn twice over: a label (the calls,
executed against a world) and a template text for the user's message and the
reply.  The teacher - Gemma 4 31B, the QAT W4A16 checkpoint on vLLM, one
process per GPU - rewrites both texts, and nothing it writes reaches the
data unchecked:

**User messages** are written from an English description of the scenario
(``intent``), in one of the styles below.  A rewrite is kept only if

* every slot word of the label is still in it (the food, the place, the
  date phrase, the friend, the draft's text verbatim), and a restaurant is
  referred to the way the app's line expects (by position, as "orası", or by
  name);
* it adds no condition the label lacks (a price word without
  ``price_level``, "açık" without ``open_now``, a number nobody asked for),
  no capitalised name from nowhere, no code, no held-out entity;
* the teacher, asked separately and greedily, says it asks for exactly the
  described thing and nothing more.

**Replies** are written from the tool results and the template draft, and
kept only if :func:`feast_ai.agent.contract.check_reply` passes them: three
sentences at most, every number and name in the sources, no code, no
"gönderdim" after a card, no dish the user's visible diet rules out; plus
informal Turkish (sen, not siz) and, after a card, a word about the button.

So the teacher contributes phrasing - how Turkish is typed and how a good
assistant says a result - and never a label or a fact.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from feast_ai.agent import contract
from feast_ai.agent import world as W
from feast_ai.agent.text import fold

TEACHER = "google/gemma-4-31B-it-qat-w4a16-ct"

STYLES = {
    "casual": "the way a young Turkish person texts a friend: lower case, little punctuation, "
              "spoken forms (bi, nerde, yapcam, napıyosun), maybe kanka, abi or ya",
    "hybrid": "Turkish with a few English words mixed in, the way white-collar Turks talk "
              "(check etmek, mood, nearby, budget, place, btw) - the sentence stays Turkish",
    "ascii": "Turkish typed without Turkish letters (c g i o s u instead of ç ğ ı ö ş ü), "
             "lower case, in a hurry",
    "clean": "correct, polite written Turkish (still 'sen', not 'siz')",
    "rambling": "a longer message that first says something about the user's situation or "
                "mood (tired, hungry, with friends, after work) and then makes the request",
    "terse": "as few words as possible, like a search query",
}
STYLE_WEIGHTS = {"casual": 30, "hybrid": 20, "ascii": 12, "clean": 18, "rambling": 10, "terse": 10}

WRITE = (
    "You write messages that users type to Mustachio, the assistant inside feast, a Turkish "
    "restaurant app. Write ONE new message, in Turkish, for this situation.\n\n"
    "What the user wants: {want}\n"
    "{refer}"
    "{keep}"
    "{verbatim}"
    "{price}"
    "{history}"
    "Style: {style}\n\n"
    "Do not add any other request, condition, place, dish, price, number, time or person. "
    "Never write codes like R1 or F1. Do not copy this example literally: {example}\n"
    "Write only the message."
)
JUDGE = (
    "A user of a restaurant app wrote this message:\n\"{text}\"\n\n"
    "It should ask for exactly this: {want}\n"
    "(A plain way to say it: \"{example}\")\n"
    "{refer}"
    "Does the message ask for exactly that, without any extra request or condition (such as a "
    "price, a place, a time, 'open now' or a different dish) that the description lacks? "
    "Answer YES or NO."
)
REPLY = (
    "You are Mustachio, the warm, witty food assistant inside the feast app. Write your reply "
    "to the user's last message, in Turkish.\n\n"
    "Rules:\n"
    "- At most three short sentences. Natural spoken Turkish with 'sen' (never 'siz'). "
    "No lists, no markdown, no emoji.\n"
    "- Use only facts that appear below. Never invent a place, dish, price, time, distance, "
    "count or person.\n"
    "- Name at most three places. Write names, never codes like R1, F1, G1 or L1.\n"
    "- The app also shows the results as cards: pick the most useful one or two and say why "
    "(distance, price, open now) instead of listing everything.\n"
    "- If a result is empty, say so plainly and suggest one way to widen the search.\n"
    "{card}{diet}{special}"
    "\nWhat the app knows:\n{context}\n\n"
    "User's message: {user}\n\n"
    "{results}"
    "A correct but stiff draft of the reply: {draft}\n\n"
    "Write only the reply."
)
CARD_RULE = ("- The tool only SHOWED A CARD. Nothing is sent or saved until the user presses the "
             "card's button ({button}). Say the card is ready and mention the button. Never say "
             "you sent, shared or saved anything.\n")
SPECIAL = {
    "refuse_order": "- feast has no ordering. Say so; you may offer what you can do instead.\n",
    "refuse_reserve": "- feast has no reservations. Say so; you may offer what you can do instead.\n",
    "not_friend": "- The person is not in the user's friend list (see the app's line). Say so; do not draft.\n",
    "not_found": "- The app could not find that restaurant (see the app's line). Say so plainly.\n",
    "no_memory": "- Memory is off, so you cannot see the user's history. Say so honestly.\n",
    "off_topic": "- This is not about food. Say kindly that you only help with food and restaurants.\n",
}


# --------------------------------------------------------------------------
# Checks on what the teacher wrote
# --------------------------------------------------------------------------
_TOKEN = re.compile(r"[a-z0-9]+")


def _stem(word: str) -> str:
    w = fold(word)
    return w if len(w) <= 4 else w[:max(4, len(w) - 2)]


def has_words(text: str, phrase: str) -> bool:
    """Each word of ``phrase`` opens a word of ``text``, in order and next to each other."""
    tokens = _TOKEN.findall(fold(text).translate(str.maketrans("bdg", "ptk")))
    stems = [_stem(w).translate(str.maketrans("bdg", "ptk")) for w in _TOKEN.findall(fold(phrase))]
    if not stems:
        return True
    for i in range(len(tokens) - len(stems) + 1):
        if all(tokens[i + j].startswith(stems[j]) for j in range(len(stems))):
            return True
    # ascii typing drops nothing fold() keeps, but people glue words ("kadikoyde")
    glued = "".join(tokens)
    return "".join(stems) in glued


ORDINAL_WORDS = {1: ("ilk", "birinci", "1."), 2: ("ikinci", "2."), 3: ("ucuncu", "3."),
                 4: ("dorduncu", "4.")}
THERE_WORDS = ("oras", "oran", "oray", "orad", "orda", "orya")
PRICE_ANY = ("ucuz", "uygun", "hesapli", "ekonomik", "pahali", "luks", "sik ", "makul", "butce",
             "budget", "cheap", "fiyati iyi", "cebimi", "ogrenci", "ozel gun", "kaliteli", "fancy",
             "premium", "nezih", "orta fiyat", "fiyati makul")
OPEN_ANY = ("acik", "open")
#: "açık" (open), not "acıktım" (I'm hungry): both fold to "acik".
OPEN_WORD = re.compile(r"\b(acik(?!t)\w*|open)\b")
#: English words that make a message English rather than hybrid Turkish.
EN_STOP = frozenset("the you your is are what can could i im me my a an and to of for with have "
                    "had really so show please some any it this that do there where how am was "
                    "would like want".split())
#: Words that carry an argument the label has: if the template had one, the rewrite must too.
CUES = {
    "restaurant": ("restoran", "mekan", "yer", "lokanta", "place", "kafe", "cafe"),
    "dish": ("yemek", "yemeg", "tabak", "dish", "tatli"),
    "nearest": ("en yakin", "nearest", "closest", "en kisa"),
    "cheapest": ("en ucuz", "en uygun", "cheapest", "en hesapli"),
    "walk": ("yuru", "walk"),
    "sent": ("gonderdig", "attig", "yolladig", "paylastig", "gonderdim", "attim", "yolladim",
             "paylastim", "benim at", "benim gonder"),
    "received": ("bana gonder", "bana at", "bana yolla", "bana paylas", "gelen", "gonderdi",
                 "atti", "yolladi"),
}
FORMAL = re.compile(r"\b(siz|sizin|size|sizi|musunuz|misiniz|edersiniz|isterseniz|"
                    r"istersiniz|bakabilirsiniz)\b")


def user_problems(job: dict, text: str) -> list[str]:
    intent = job["intent"]
    problems = []
    folded = " " + fold(text) + " "
    if not text or len(text) > 260 or "\n" in text.strip():
        problems.append("length")
    if re.search(r"\b[RFGL]\d\b", text):
        problems.append("code")
    for word in intent.get("keep", []):
        if word and not has_words(text, word):
            problems.append(f"lost {word}")
    if intent.get("verbatim"):
        body = re.sub(r"[^a-z0-9]+", " ", fold(intent["verbatim"])).strip()
        if body not in re.sub(r"[^a-z0-9]+", " ", fold(text)):
            problems.append("draft text not verbatim")
    refer = intent.get("refer") or {}
    if "ordinal" in refer and not any(w in folded for w in ORDINAL_WORDS[refer["ordinal"]]):
        problems.append("no ordinal")
    if refer.get("there") and not any(w in folded for w in THERE_WORDS):
        problems.append("no 'orası'")
    if "name" in refer:
        words = [w for w in refer["name"].split() if len(w) > 2][:2]
        if not all(has_words(text, w) for w in words):
            problems.append("restaurant not named")
    family = job["family"]
    if family == "search_restaurants":
        if not intent.get("price") and any(p in folded for p in PRICE_ANY):
            problems.append("adds a price")
        if intent.get("price") and not any(p in folded for p in PRICE_ANY + ("orta",)):
            problems.append("lost the price")
        if "açık" not in intent.get("keep", []) and OPEN_WORD.search(folded):
            problems.append("adds open-now")
        if not any("km" in k for k in intent.get("keep", [])) and re.search(r"\d", text):
            problems.append("adds a number")
    if family == "search_dishes" and not any(k.isdigit() for k in intent.get("keep", [])) \
            and re.search(r"\d", text):
        problems.append("adds a number")
    for word in W.held_out():
        if len(word) > 3 and re.search(r"\b" + re.escape(word) + r"\b", fold(text)):
            problems.append(f"held-out {word}")
    words = _TOKEN.findall(fold(text))
    english = sum(w in EN_STOP for w in words)
    if english >= 3 and english > 0.25 * len(words):
        problems.append("english")
    before = " " + fold(job["text"]) + " "
    for cue, options in CUES.items():
        if any(o in before for o in options) and not any(o in folded for o in options):
            problems.append(f"lost cue {cue}")
    return [p for p in problems if p]


def _turkish(text: str) -> bool:
    return bool(re.search(r"[çğışöüÇĞİŞÖÜ]", text)) or any(
        f" {w} " in f" {fold(text)} " for w in ("bir", "ve", "var", "icin", "yok", "en", "bu", "su"))


def reply_problems(job: dict, reply: str, sources: list[str]) -> list[str]:
    check = contract.check_reply(reply, sources, card=job["card"], avoid=tuple(job["avoid"]))
    problems = list(check.problems)
    if len(reply) > 330:
        problems.append("long")
    if FORMAL.search(fold(reply)):
        problems.append("formal")
    if not _turkish(reply):
        problems.append("not Turkish")
    if job["card"] and not any(w in fold(reply) for w in ("gonder", "kaydet", "kart")):
        problems.append("does not mention the card")
    if "*" in reply or reply.strip().startswith("-"):
        problems.append("markdown")
    problems += contract.fact_problems(reply, [r["result"] for r in job["results"]],
                                       list(job.get("history_results") or []))
    return problems


def sources_of(job: dict) -> list[str]:
    out = [job["now"], job["memory"], job["text"]] + list(job["lines"]) + list(job["history"])
    for r in job["results"]:
        out += contract.result_sources(r["result"])
    out.append(json.dumps(job.get("history_results", []), ensure_ascii=False))
    return out


# --------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------
def _refer_line(intent: dict) -> str:
    refer = intent.get("refer") or {}
    if "ordinal" in refer:
        return (f"Refer to the restaurant ONLY by its position in the last list (position "
                f"{refer['ordinal']}, e.g. '{['ilki', 'ikincisi', 'üçüncüsü', 'dördüncüsü'][refer['ordinal'] - 1]}'"
                f" or '{refer['ordinal']}. sıradaki'). Do not name it.\n")
    if refer.get("there"):
        return "Refer to the restaurant ONLY as 'orası' (oranın, oraya, orada). Do not name it.\n"
    if "name" in refer:
        return f"Name the restaurant: {refer['name']}\n"
    return ""


def write_prompt(job: dict, style: str) -> str:
    intent = job["intent"]
    keep = [k for k in intent.get("keep", []) if k]
    price = ""
    if job["family"] == "search_restaurants":
        price = (f"Express the price wish '{intent['price']}' in your own words.\n"
                 if intent.get("price") else "Say nothing about price.\n")
    history = ""
    if job["history"]:
        history = "Earlier in the chat:\n" + "\n".join(job["history"]) + "\n"
    return WRITE.format(
        want=intent["want"] + (f" ({intent['kind']})" if intent.get("kind") else ""),
        refer=_refer_line(intent),
        keep=("The message must contain these words (Turkish suffixes are fine): "
              + ", ".join(keep) + "\n") if keep else "",
        verbatim=(f"The message to the friend must appear word for word: {intent['verbatim']}\n"
                  if intent.get("verbatim") else ""),
        price=price, history=history, style=STYLES[style], example=job["text"])


def judge_prompt(job: dict, text: str) -> str:
    return JUDGE.format(text=text, want=job["intent"]["want"], example=job["text"],
                        refer=_refer_line(job["intent"]))


def reply_prompt(job: dict) -> str:
    context = "\n".join(x for x in [job["now"], job["memory"]] + list(job["lines"]) if x)
    results = ""
    if job["results"]:
        results = "Tool results:\n" + "\n".join(
            f"{r['tool']}({json.dumps(r['args'], ensure_ascii=False)}) -> "
            f"{json.dumps(r['result'], ensure_ascii=False)}" for r in job["results"]) + "\n\n"
    if job.get("history_results"):
        earlier = [json.dumps(r, ensure_ascii=False) for r in job["history_results"][-2:]]
        results += "Earlier results in this chat:" + chr(10) + chr(10).join(earlier) + chr(10) * 2
    card = ""
    if job["card"]:
        button = "Kaydet" if any(r["tool"] == "save_restaurant" for r in job["results"]) else "Gönder"
        card = CARD_RULE.format(button=button)
    diet = ""
    if job["avoid"]:
        diet = ("- The user's diet or allergy is in the memory/preferences above; never recommend a "
                "dish that conflicts with it.\n")
    return REPLY.format(card=card, diet=diet, special=SPECIAL.get(job["family"], ""),
                        context=context or "(nothing)", user=job["text"], results=results,
                        draft=job["reply"])


def _clean(text: str) -> str:
    text = text.strip().strip('"“”').strip()
    text = re.sub(r"^(mesaj|message|cevap|reply)\s*:\s*", "", text, flags=re.I)
    return text.split("\n\n")[0].strip()


# --------------------------------------------------------------------------
def run(jobs_path: Path, out_path: Path, model: str, shard: int, shards: int, seed: int,
        user_share: float = 0.8, tp: int = 1, kv_fp8: bool = False) -> dict:
    from vllm import LLM, SamplingParams

    jobs = [json.loads(line) for line in jobs_path.read_text(encoding="utf-8").splitlines()]
    jobs = [j for j in jobs if int(j["id"].split("-")[1]) % shards == shard]
    rng = random.Random(seed + shard)
    # 31B W4A16 is 22 GB: on one 32 GB card only ~6k tokens of KV cache are left
    # (1.5 requests at a time, measured).  Tensor parallel over two cards and an
    # fp8 cache give the batch room to run.
    llm = LLM(model=model, max_model_len=4096, gpu_memory_utilization=0.92, seed=seed + shard,
              enable_prefix_caching=True, tensor_parallel_size=tp,
              kv_cache_dtype="fp8" if kv_fp8 else "auto", max_num_seqs=256)
    kw = {"chat_template_kwargs": {"enable_thinking": False}}

    def ask(prompts: list[str], temperature: float, max_tokens: int) -> list[str]:
        params = SamplingParams(temperature=temperature, top_p=0.95, max_tokens=max_tokens)
        outs = llm.chat([[{"role": "user", "content": p}] for p in prompts], params,
                        use_tqdm=True, **kw)
        return [o.outputs[0].text for o in outs]

    # ---- user messages ----
    todo = [j for j in jobs if rng.random() < user_share]
    styles = [rng.choices(list(STYLE_WEIGHTS), weights=list(STYLE_WEIGHTS.values()))[0] for _ in todo]
    drafts = [_clean(t) for t in ask([write_prompt(j, s) for j, s in zip(todo, styles)], 0.9, 120)]
    stats = {"user_asked": len(todo), "user_kept": 0, "user_rejected": {}, "judged_no": 0,
             "reply_asked": 0, "reply_kept": 0, "reply_rejected": {}}
    candidates = []
    for job, style, text in zip(todo, styles, drafts):
        problems = user_problems(job, text)
        if problems:
            key = problems[0].split(" ")[0] + (" " + problems[0].split(" ")[1] if " " in problems[0] else "")
            stats["user_rejected"][key] = stats["user_rejected"].get(key, 0) + 1
            continue
        candidates.append((job, style, text))
    verdicts = ask([judge_prompt(j, t) for j, _, t in candidates], 0.0, 3)
    texts = {}
    for (job, style, text), verdict in zip(candidates, verdicts):
        if not verdict.strip().upper().startswith("YES"):
            stats["judged_no"] += 1
            continue
        texts[(job["id"], job["turn"])] = (text, style)
    stats["user_kept"] = len(texts)

    # ---- replies (with the final user text) ----
    rjobs = [j for j in jobs if not j["keep_reply"]]
    for j in rjobs:  # the reply answers the rewritten message
        if (j["id"], j["turn"]) in texts:
            j["text"] = texts[(j["id"], j["turn"])][0]
    stats["reply_asked"] = len(rjobs)
    replies = [_clean(t) for t in ask([reply_prompt(j) for j in rjobs], 0.7, 160)]
    kept_replies = {}
    for job, reply in zip(rjobs, replies):
        problems = reply_problems(job, reply, sources_of(job))
        if problems:
            key = problems[0].split(" not")[0][:30]
            stats["reply_rejected"][key] = stats["reply_rejected"].get(key, 0) + 1
            continue
        kept_replies[(job["id"], job["turn"])] = reply
    stats["reply_kept"] = len(kept_replies)

    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        for job in jobs:
            key = (job["id"], job["turn"])
            row = {"id": job["id"], "turn": job["turn"]}
            if key in texts:
                row["text"], row["style"] = texts[key]
            if key in kept_replies:
                row["reply"] = kept_replies[key]
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return stats


def main(args) -> int:
    jobs = Path(args.jobs)
    out = Path(args.out) if args.out else jobs.parent / f"teacher-{args.shard}.jsonl"
    stats = run(jobs, out, args.model or TEACHER, args.shard, args.shards, args.seed,
                args.user_share, args.tp, args.kv_fp8)
    (out.parent / f"teacher-{args.shard}.stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0
