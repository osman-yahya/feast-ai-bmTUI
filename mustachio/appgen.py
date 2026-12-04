"""Training conversations for the feast app's contract (``feast_ai.agent.contract``).

The first generator (:mod:`mustachio.generate`) wrote one request per
template and an invented result per call.  This one keeps its rule - **the
label exists before the sentence** - and fixes what made its examples thin:

* **a world behind every conversation** (:func:`feast_ai.agent.world.
  random_world`): 34 restaurants with menus, hours, campaigns, posts; the
  user's friends, groups, saves, visits and tastes.  A call is *executed*
  against it, so a menu holds the dish the search found, "closed" matches
  the clock, and an empty result happens when the world has nothing;
* **conversations that refer back**: the second message asks for
  "ikincisinin menüsü" and the app's line ``(2. sonuç: R2=…)`` gives the
  code, exactly as the app does it; "oraya kaç dakika" gets ``(Orası: …)``;
  a friend named in the message gets ``(Arkadaş kodları: F1=…)``;
* **up to three tools in one message** ("en yakın pideciyi Kaan'a at":
  search, then share the first result);
* **the memory block** with the user's diet, past visits and the app's date
  resolution (``tarih: 'Geçen hafta' = 2026-10-19..2026-10-25``), which the
  labels use for ``since``/``until``;
* **turns that need no tool**, written to the contract's rules: the time from
  the ``(Şu an: …)`` line, ordering and reservations refused, an unknown
  friend or restaurant said plainly, a history question with memory off
  answered honestly;
* **a reply after every result written from that result**, at most three
  sentences and three names, never a code, never "gönderdim" after a card, and
  never a dish the user's diet rules out.  Templates write it here; the
  teacher (``mustachio/appteacher.py``) rewrites it in better Turkish and
  :func:`feast_ai.agent.contract.check_reply` refuses any rewrite that names
  something the sources do not contain.

The teacher also rewrites user messages from an English description of the
same scenario (``intent``), so the training sentences are not one author's
templates; the label never comes from the teacher.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from feast_ai.agent import contract
from feast_ai.agent import world as W
from feast_ai.agent.contract import Codes, Lines, Memory
from feast_ai.agent.text import fold, tr_cap, tr_lower

from .lexicon import dative, genitive, locative

# --------------------------------------------------------------------------
# Turkish helpers
# --------------------------------------------------------------------------
_VOWELS = "aeıioöuü"
_FRONT_ROUND = {"a": "ı", "ı": "ı", "e": "i", "i": "i", "o": "u", "u": "u", "ö": "ü", "ü": "ü"}


def _last_vowel(word: str) -> str:
    for ch in reversed(tr_lower(word)):
        if ch in _VOWELS:
            return ch
    return "e"


def accusative(word: str) -> str:
    """Dönerci Hasan Usta'yı, Köşe Evi'ni, Balat'ı."""
    v = _FRONT_ROUND[_last_vowel(word)]
    if word.split()[-1] in ("Evi", "Lokantası", "Sofrası", "Meyhanesi", "Ocakbaşı", "Mutfağı",
                            "Köftecisi", "Fırını", "Balıkçısı", "Tatlıcısı", "Dönercisi",
                            "Kebapçısı", "Pidecisi", "Mantıcısı", "Çorbacısı", "Kokoreççisi",
                            "Börekçisi", "Pastanesi", "Atölyesi", "Bahçesi", "Durağı", "Köşesi",
                            "Garajı", "Salonu", "Fırını"):
        return f"{word}'n{v}"
    return f"{word}'{'y' if tr_lower(word)[-1] in _VOWELS else ''}{v}"


def with_da(word: str) -> str:
    """The clitic "de/da" after a word."""
    return "da" if _last_vowel(word) in "aıou" else "de"


def first_name(person: str) -> str:
    return person.split()[0]


def cap(text: str) -> str:
    return tr_cap(text)


def join_names(names: list[str]) -> str:
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " ve " + names[-1]


#: Cuisine -> words a user types for it (the first is the canonical query).
FOOD_WORDS = {
    "Döner": ("döner",), "Kebap": ("kebap", "adana"), "Pide": ("pide", "lahmacun"),
    "Ev Yemekleri": ("ev yemeği",), "Kahvaltı": ("kahvaltı", "menemen"), "Mantı": ("mantı",),
    "Balık": ("balık", "levrek"), "Meyhane": ("meze",), "Burger": ("burger",),
    "Pizza": ("pizza",), "İtalyan": ("makarna",), "Vegan": ("vegan",),
    "Tatlı": ("tatlı", "baklava", "künefe"), "Kahve": ("kahve", "latte"), "Çorba": ("çorba",),
    "Tantuni": ("tantuni",), "Köfte": ("köfte",), "Kokoreç": ("kokoreç",),
    "Uzak Doğu": ("sushi", "ramen"), "Çiğ Köfte": ("çiğ köfte",), "Fırın": ("börek", "poğaça"),
    "Waffle": ("waffle",),
}
#: A place that sells it ("dönerci"), where Turkish has one.
AGENT = {"döner": "dönerci", "kebap": "kebapçı", "pide": "pideci", "lahmacun": "lahmacuncu",
         "mantı": "mantıcı", "balık": "balıkçı", "burger": "burgerci", "pizza": "pizzacı",
         "tatlı": "tatlıcı", "kahve": "kahveci", "çorba": "çorbacı", "köfte": "köfteci",
         "kokoreç": "kokoreççi", "börek": "börekçi", "baklava": "baklavacı",
         "künefe": "künefeci", "tantuni": "tantunici", "meze": "meyhane"}
PRICE_WORDS = {"ucuz": ("ucuz", "uygun fiyatlı", "hesaplı", "cebimi yakmayan"),
               "orta": ("orta fiyatlı", "fiyatı makul"),
               "pahalı": ("şık", "lüks", "özel gün için güzel")}
PRICE_KEEP = {"ucuz": ("ucuz", "uygun", "hesapli", "ekonomik", "cebimi", "ogrenci", "cheap"),
              "orta": ("orta", "makul", "normal"),
              "pahalı": ("sik", "luks", "ozel", "pahali", "fancy", "kaliteli")}
ORDINALS = {1: ("ilki", "ilkinin", "ilkini", "ilkine", "ilk"),
            2: ("ikincisi", "ikincinin", "ikinciyi", "ikinciye", "ikinci"),
            3: ("üçüncüsü", "üçüncünün", "üçüncüyü", "üçüncüye", "üçüncü"),
            4: ("dördüncüsü", "dördüncünün", "dördüncüyü", "dördüncüye", "dördüncü")}
CASES = ("nom", "gen", "acc", "dat")
THERE = {"nom": "orası", "gen": "oranın", "acc": "orayı", "dat": "oraya"}
MESSAGES = (
    "Akşam 8'de buluşalım mı?", "Yarın öğlen yemeğe çıkalım", "Bu akşam biraz geç kalacağım",
    "Cumartesi kahvaltıya ne dersin?", "Sana güzel bir yer buldum", "Saat 7'de orada olalım",
    "Yemekten sonra kahve içelim", "Bugün ben ısmarlıyorum", "Pazar günü brunch yapalım mı?",
    "Yarın akşam boş musun?", "Yarım saate çıkıyorum", "Yerimizi değiştirdik, haber vereyim",
    "Bu hafta bir akşam yemek yapalım", "Doğum günün için bir yer bakıyorum",
    "Öğlen arası 1'de buluşalım", "Toplantıdan sonra yemeğe gidelim", "Kapıda bekliyorum",
    "Akşama tatlı alayım mı?", "Bu akşam maç var, nerede izleyelim?", "Geliyorum, 10 dakikaya oradayım",
    "Hafta sonu sahilde balık yiyelim", "Bugün çok yoruldum, yarın görüşelim",
)
DATE_PHRASES = ("geçen hafta", "bu hafta", "dün", "geçen ay", "bu ay", "hafta sonu", "son 10 gün")
NOT_FRIENDS = ("Kemal", "Sevgi", "Recep", "Leyla", "Orhan", "Nihat", "Gülşen", "Tarık", "Feride",
               "Halil", "Şule", "Cengiz", "Nermin", "Yasin")
NOT_FOUND = ("Pizza Palace", "Burger Lab Nova", "Sultan Sofrası Express", "Kebapçı Nuri",
             "Midyeci Ahmet Deluxe", "Starbucks", "McDonald's", "Big Chefs", "Köfteci Yusuf",
             "Simit Sarayı", "Popeyes", "Domino's", "Little Caesars", "Kahve Dünyası")
OFF_TOPIC = ("Yarın hava nasıl olacak?", "Nöbetçi eczane nerede?", "Bana taksi çağırır mısın?",
             "Maç kaç kaç bitti?", "Dolar ne kadar oldu?", "Bir şarkı önerir misin?",
             "Annemin doğum günü için hediye fikri ver", "İngilizce ödevime yardım eder misin?",
             "Benzin fiyatı ne kadar?", "En yakın ATM nerede?")
GREETINGS = ("Selam", "Merhaba", "Günaydın", "Mustachio naber", "İyi akşamlar",
             "Hey selam")
THANKS = ("Teşekkürler", "Sağ ol", "Eyvallah", "Çok sağ ol, süpersin", "Tamamdır teşekkürler",
          "Harika, sağ ol")


# --------------------------------------------------------------------------
# A conversation in progress
# --------------------------------------------------------------------------
@dataclass
class Step:
    name: str
    args: dict
    result: dict


@dataclass
class Turn:
    family: str
    text: str                       # the template message
    intent: dict                    # what the teacher needs to rewrite it
    lines: Lines
    memory: Memory | None
    steps: list[Step]
    reply: str                      # the template reply
    card: bool = False
    avoid: tuple[str, ...] = ()
    reply_hint: str = ""            # what the reply must say (for the teacher)
    keep_reply: bool = False        # a fixed reply the teacher must not rewrite


@dataclass
class Chat:
    rng: random.Random
    world: W.World
    memory_on: bool
    codes: Codes = field(default_factory=Codes)
    shown: list[str] = field(default_factory=list)   # last result list, restaurant names
    focus: str | None = None                          # the one restaurant last talked about
    turns: list[Turn] = field(default_factory=list)
    moment: datetime | None = None
    diet_known: bool = False    # the diet is in the conversation (memory block or preferences)
    mem: Memory | None = None   # this turn's memory block, decided before the turn is written

    def run(self, name: str, args: dict) -> Step:
        result = self.world.run(name, dict(args), self.codes)
        return Step(name, dict(args), result)

    def remember_list(self, step: Step) -> None:
        items = step.result.get("results") or step.result.get("dishes") or []
        names = []
        for item in items:
            n = item.get("name") or item.get("restaurant")
            if n and n not in names:
                names.append(n)
        if names:
            self.shown = names

    def code(self, name: str) -> str:
        c = self.codes.code("R", name)
        self.codes.give(c)
        return c

    def friend_code(self, person: str) -> str:
        c = self.codes.code("F", person)
        self.codes.give(c)
        return c

    def group_code(self, group: str) -> str:
        c = self.codes.code("G", group)
        self.codes.give(c)
        return c


# --------------------------------------------------------------------------
# Memory blocks
# --------------------------------------------------------------------------
date_range = contract.date_range


def memory_for(chat: Chat, phrase: str = "", force: bool = False) -> Memory | None:
    """The memory block the app's gate would add to this message, or None."""
    if not chat.memory_on:
        return None
    w = chat.world
    today = chat.moment.date()
    facts, quotes = [], []
    since = today - timedelta(days=chat.rng.randint(1, 40))
    for line in w.diet:
        facts.append(f"{W.MEMORY_DIET[line]} ({since.isoformat()} tarihinden beri)")
    if w.visits and chat.rng.random() < 0.5:
        d, n, _, _ = max(w.visits)
        facts.append(f"ziyaret: {contract.day_en(d)} | {n}")
    if w.diet and chat.rng.random() < 0.6:
        said = {"Fıstık alerjisi": "Yer fıstığı alerjim var.", "Ceviz alerjisi": "Cevize alerjim var.",
                "Vejetaryen": "Ben et yemiyorum, vejetaryenim.", "Vegan": "Veganım bu arada.",
                "Acıyı az sever": "Acıyı pek sevmem.", "Deniz ürünü yemez": "Deniz ürünü yemem."}
        quotes.append(f"{contract.day_en(since)} kullanıcı: \"{said[w.diet[0]]}\"")
    dates = [date_range(phrase, today)[0]] if phrase else []
    memory = Memory(today, facts, dates, quotes)
    if memory.empty():
        return None
    if not force and not phrase and chat.rng.random() < 0.35:
        return None  # the gate does not always open
    return memory


# --------------------------------------------------------------------------
# Replies written from results (the templates; the teacher rewrites them)
# --------------------------------------------------------------------------
def _pick(rng: random.Random, *options: str) -> str:
    return rng.choice(options)


def _diet_ok(chat: Chat, dish_name: str) -> bool:
    """Whether a dish may be recommended - judged only on a diet the model can see."""
    world = chat.world
    if not (chat.diet_known or (chat.mem is not None and world.diet)):
        return True
    for r in world.restaurants:
        for d in r.menu:
            if d.name == dish_name:
                return not d.conflicts(world.diet)
    return True


def reply_search(chat: Chat, step: Step, place: str = "") -> str:
    rng, res = chat.rng, step.result.get("results", [])
    if not res:
        where = locative(place) + " " if place else ""
        what = step.args.get("query", "")
        return _pick(rng,
                     f"{cap(where)}{what + ' için ' if what else ''}uygun bir yer bulamadım. "
                     "Mesafeyi ya da yemeği değiştirirsen yeniden bakarım.",
                     f"Üzgünüm, {where}bu ölçülere uyan bir yer çıkmadı. "
                     "Farklı bir yemek ya da semt deneyebiliriz.")
    # Near a named place the list is ordered from that place, but "km" is from
    # the user: "en yakını" names the smallest km, wherever it sits.
    first = min(res, key=lambda r: r["km"])
    names = [r["name"] for r in res[:3]]
    if first["name"] not in names:
        names = [first["name"]] + names[:2]
    lead = f"{locative(place)} " if place else rng.choice(("Yakınında ", "Çevrende "))
    if len(res) == 1:
        return f"{lead}bir yer çıktı: {first['name']}, {first['km']} km uzakta."
    shut = [r["name"] for r in res if r["name"] in names and not r.get("open")]
    tail = f" {shut[0]} şu an kapalı." if shut else ""
    return _pick(rng,
                 f"{lead}{len(res)} yer buldum: {join_names(names)}. En yakını {first['name']}, "
                 f"{first['km']} km.{tail}",
                 f"En yakın seçenek {first['name']} ({first['km']} km, {first['price']}). "
                 f"{join_names(names[1:])} {with_da(names[-1])} listede.{tail}",
                 f"{join_names(names)} çıktı; {first['name']} {first['km']} km ile en yakını.{tail}")


def reply_dishes(chat: Chat, step: Step) -> str:
    rng, res = chat.rng, step.result.get("dishes", [])
    if not res:
        q = step.args.get("query", "bu yemek")
        cap_price = step.args.get("max_price")
        extra = f" {cap_price} TL altında" if cap_price else ""
        return _pick(rng, f"{cap(q)} için{extra} bir sonuç bulamadım. Fiyatı ya da yeri "
                          "değiştirirsen yeniden bakarım.",
                     f"Yakında{extra} {q} çıkmadı. Başka bir yemeğe bakabiliriz.")
    ok = [d for d in res if _diet_ok(chat, d["dish"])] or []
    if not ok:
        return "Bulduklarımın hepsi diyetine uymuyor, o yüzden önermiyorum. Başka bir yemeğe bakalım mı?"
    cheapest = min(ok, key=lambda d: int(d["price"]))
    if len(ok) == 1:
        return _pick(rng, f"{cheapest['dish']} için tek seçenek {cheapest['restaurant']}: "
                          f"{cheapest['price']} TL, {cheapest['km']} km uzakta.",
                     f"{cheapest['restaurant']} menüsünde {cheapest['dish']} var, {cheapest['price']} TL.")
    parts = [f"{d['dish']} {d['restaurant']} ({d['price']} TL)" for d in ok[:3]]
    return _pick(rng,
                 f"{join_names(parts)} var. En ucuzu {cheapest['restaurant']}: {cheapest['price']} TL.",
                 f"En uygun fiyat {cheapest['restaurant']}: {cheapest['dish']} {cheapest['price']} TL. "
                 f"Toplam {len(ok)} seçenek buldum.")


def reply_menu(chat: Chat, step: Step, asked: str = "") -> str:
    rng, r = chat.rng, step.result
    lines = r.get("menu", [])
    if asked:
        hit = [m for m in lines if fold(asked) in fold(m)]
        if hit:
            return f"Evet, {r['name']} menüsünde var: {hit[0]}."
        return f"{r['name']} menüsünde {asked} görünmüyor. İstersen yakında {asked} arayayım."
    safe = [m for m in lines if _diet_ok(chat, m.split(":")[0])]
    show = safe[:3]
    return _pick(rng,
                 f"{r['name']} menüsünden: {'; '.join(show)}.",
                 f"{r['name']} menüsünde mesela {'; '.join(show[:2])} var.")


def reply_info(chat: Chat, step: Step, aspect: str) -> str:
    r = step.result
    if aspect == "address":
        return f"{r['name']} adresi: {r['address']}."
    if aspect == "phone":
        note = r["note"]
        if note.startswith("Telefon:"):
            return f"{r['name']} için {note.split('.')[0].lower()}."
        return f"{r['name']} için telefon bilgisi yok, feast'te kayıtlı değil."
    if aspect == "campaign":
        note = r["note"]
        if "Kampanya:" in note:
            return f"{r['name']} için şu kampanya var: {note.split('Kampanya: ')[1].rstrip('.')}."
        return f"{r['name']} için şu an kampanya görünmüyor."
    return f"{r['name']}: {r['status']} Çalışma saatleri: {', '.join(r['hours'])}."


def reply_directions(chat: Chat, step: Step) -> str:
    r = step.result
    return _pick(chat.rng,
                 f"{r['name']} yürüyerek {r['walk_km']} km, yaklaşık {r['walk_min']} dakika.",
                 f"Yürüyerek yaklaşık {r['walk_min']} dakika sürer; {r['name']} {r['walk_km']} km uzakta.")


def reply_posts(chat: Chat, step: Step) -> str:
    r = step.result
    if not r.get("posts"):
        return f"{r['restaurant']} hakkında feast'te henüz gönderi yok."
    first = r["list"][0]
    who, quote = first.split(" (", 1)[0], first.split(": ", 1)[1]
    more = f" Toplam {r['posts']} gönderi var." if r["posts"] > 1 else ""
    return f"{r['restaurant']} için {who} şöyle yazmış: {quote}.{more}"


def reply_card(chat: Chat, step: Step) -> str:
    r = step.result
    to = r.get("to", "")
    if step.name == "save_restaurant":
        return _pick(chat.rng, f"{r['name']} için kaydetme kartı hazır; kaydetmek için Kaydet'e bas.",
                     f"Kartı çıkardım: {r['name']} karttaki Kaydet'e basınca kaydedilir.")
    if step.name == "share_restaurant":
        if to:
            return _pick(chat.rng,
                         f"{r['restaurant']} kartı hazır; {dative(to.removesuffix(' grubu') if to.endswith(' grubu') else first_name(to))} "
                         "göndermek için Gönder'e bas.",
                         f"{r['restaurant']} için paylaşım kartı çıktı; Gönder'e basınca {to} görür.")
        return f"{r['restaurant']} kartı hazır; kime gideceğini kartta seçip Gönder'e bas."
    if to:
        return _pick(chat.rng, f"Taslak hazır; {to} için Gönder'e basman yeterli.",
                     "Mesaj taslağını hazırladım; göndermek için karttaki Gönder'e bas.")
    return "Taslak hazır; kime gideceğini kartta seçip Gönder'e bas."


def reply_prefs(chat: Chat, step: Step) -> str:
    r = step.result
    diet = f" Dikkat ettiklerin: {', '.join(r['diet'])}." if r["diet"] else ""
    return f"Sevdiğin mutfaklar: {join_names(r['cuisines'])}; fiyat tercihin {r['price']}.{diet}"


def reply_visits(chat: Chat, step: Step, phrase: str = "") -> str:
    r = step.result
    when = cap(phrase) + " " if phrase else ""
    if not r["visits"]:
        return cap(f"{when}kayıtlı bir ziyaretin görünmüyor.".strip())
    names = []
    for row in r["list"]:
        n = row.split(" | ")[1].split(" [")[0]
        if n not in names:
            names.append(n)
    return (f"{when}{r['visits']} ziyaretin var, {r['restaurants']} farklı yer: "
            f"{join_names(names[:3])}.").strip()


def reply_recs(chat: Chat, step: Step) -> str:
    r = step.result
    if not r["recommendations"]:
        return "Daha önce sana önerdiğim bir yer kayıtlı değil."
    names = [row.split(" | ")[1].split(" [")[0] for row in r["list"]]
    return f"Sana daha önce {join_names(names[:3])} önermiştim."


def reply_saved(chat: Chat, step: Step) -> str:
    r = step.result
    parts = []
    if "restaurants" in r:
        rs = [x.split(" (kaydedildi")[0] for x in r["restaurant_list"]]
        parts.append(f"{r['restaurants']} kayıtlı mekanın var" + (f": {join_names(rs[:3])}" if rs else ""))
    if "dishes" in r:
        ds = [x.split(" | ")[0] for x in r["dish_list"]]
        parts.append(f"{r['dishes']} kayıtlı yemeğin var" + (f": {join_names(ds[:3])}" if ds else ""))
    return ". ".join(cap(p) for p in parts) + "."


def reply_shared(chat: Chat, step: Step) -> str:
    r = step.result
    if not r["shared"]:
        return "Bu ölçülere uyan bir paylaşım bulamadım."
    first = r["list"][0].split(" | ")
    return f"{r['shared']} paylaşım buldum. En yenisi {first[0][:10]} tarihinde: {first[1]}, {first[2]}."


def reply_friend_visits(chat: Chat, step: Step) -> str:
    r = step.result
    if not r["posts"]:
        return "Arkadaşlarının bu ölçülere uyan bir gönderisi yok."
    rows = [x.split(" | ") for x in r["list"][:2]]
    said = "; ".join(f"{p[1]} {p[2].split(':')[0]}" for p in rows)
    return f"Arkadaşlarının {r['posts']} gönderisi var. En yenileri: {said}."


def _campaign_ok(chat: Chat, text: str) -> bool:
    for r in chat.world.restaurants:
        for d in r.menu:
            if d.name in text and not _diet_ok(chat, d.name):
                return False
    return True


def reply_campaigns(chat: Chat, step: Step) -> str:
    res = [r for r in step.result.get("results", []) if _campaign_ok(chat, r["campaigns"][0])]
    if not res:
        return ("Şu an bu çevrede bir kampanya görünmüyor." if not step.result.get("results") else
                "Bulduğum kampanyalar diyetine uymuyor, o yüzden önermiyorum.")
    first = res[0]
    title = first["campaigns"][0].split(" — ")
    more = f" {len(res)} mekanda kampanya var." if len(res) > 1 else ""
    return f"{first['name']}: {title[0]} — {title[1]}.{more}"


REPLIES = {"search_restaurants": reply_search, "search_dishes": reply_dishes,
           "get_menu": reply_menu, "get_directions": reply_directions,
           "search_posts": reply_posts, "draft_message": reply_card,
           "share_restaurant": reply_card, "save_restaurant": reply_card,
           "get_user_preferences": reply_prefs, "my_recommendations": reply_recs,
           "search_saved": reply_saved, "search_shared_items": reply_shared,
           "friend_visits": reply_friend_visits, "search_campaigns": reply_campaigns}


# --------------------------------------------------------------------------
# Families: each builds one turn, or returns None when the chat cannot have it
# --------------------------------------------------------------------------
def _food(chat: Chat, cuisine: str | None = None) -> tuple[str, str]:
    """(query word, cuisine) for a cuisine the world has, mostly."""
    rng, w = chat.rng, chat.world
    if cuisine is None:
        if rng.random() < 0.85:
            cuisine = rng.choice(w.restaurants).main
        else:
            cuisine = rng.choice(sorted(FOOD_WORDS))
    words = FOOD_WORDS[cuisine]
    return (words[0] if rng.random() < 0.7 else rng.choice(words)), cuisine


def _place(chat: Chat) -> str:
    rng, w = chat.rng, chat.world
    options = [p for p in w.places if "," not in p]
    if rng.random() < 0.3:
        options = [p.split(",")[0] for p in w.places if "," in p and p.split(",")[0] not in w.ambiguous]
    return rng.choice(options)


def f_search(chat: Chat) -> Turn:
    rng = chat.rng
    args: dict = {}
    keep, want = [], []
    word, _ = _food(chat)
    if rng.random() < 0.88:
        args["query"] = word
        keep.append(word)
    if rng.random() < 0.33:
        place = _place(chat)
        args["location"] = place
        keep.append(place)
    if rng.random() < 0.22:
        args["price_level"] = rng.choice(("ucuz", "ucuz", "orta", "pahalı"))
    if rng.random() < 0.25:
        args["open_now"] = True
    if rng.random() < 0.07:
        args["max_distance_km"] = rng.choice((1, 2, 3, 5))
    loc = locative(args["location"]) + " " if "location" in args else ""
    dist = f"{args['max_distance_km']} km içinde " if "max_distance_km" in args else ""
    opn = rng.choice(("şu an açık ", "hâlâ açık ", "açık olan ")) if args.get("open_now") else ""
    price = rng.choice(PRICE_WORDS[args["price_level"]]) + " " if "price_level" in args else ""
    q = args.get("query")
    if q:
        place_word = AGENT.get(q)
        templates = [f"{loc}{dist}{opn}{price}{q} yenecek bir yer var mı?",
                     f"Canım {q} çekti, {loc}{dist}{opn}{price}nereye gideyim?",
                     f"{loc}{dist}{opn}{price}{q} için mekan bul"]
        if place_word:
            templates += [f"{loc}{dist}{opn}{price}bir {place_word} var mı?",
                          f"{loc}{dist}{opn}{price}{place_word} öner"]
    else:
        templates = [f"{loc}{dist}{opn}{price}yiyecek bir yer bul",
                     f"Acıktım, {loc}{dist}{opn}{price}bir yer öner",
                     f"{loc}{dist}{opn}{price}nerede yemek yiyebilirim?"]
    text = cap(rng.choice(templates).replace("  ", " ").strip())
    if q and place_word and fold(place_word)[:4] != fold(q)[:4] and fold(place_word) in fold(text):
        # "bir meyhane var mı" asks for a meyhane: the label uses the user's word
        args["query"] = place_word
        keep[keep.index(q)] = place_word
    step = chat.run("search_restaurants", args)
    chat.remember_list(step)
    chat.focus = step.result["results"][0]["name"] if step.result.get("results") else chat.focus
    want.append("find restaurants" + (f" for {q}" if q else "")
                + (f" in {args['location']}" if "location" in args else " near the user")
                + (" that are open right now" if args.get("open_now") else "")
                + (f", price band '{args['price_level']}'" if "price_level" in args else "")
                + (f", within {args['max_distance_km']} km" if "max_distance_km" in args else ""))
    musts = list(keep)
    if args.get("open_now"):
        musts.append("açık")
    if "max_distance_km" in args:
        musts.append(f"{args['max_distance_km']} km")
    return Turn("search_restaurants", text,
                {"want": want[0], "keep": musts, "price": args.get("price_level", ""),
                 "kind": "a request for places (restaurants), not for one dish's price"},
                Lines(), chat.mem, [step], reply_search(chat, step, args.get("location", "")))


def f_dishes(chat: Chat) -> Turn:
    rng, w = chat.rng, chat.world
    r = rng.choice(w.restaurants)
    d = rng.choice([x for x in r.menu if x.price > 50] or list(r.menu))
    query = tr_lower(d.name.split(" (")[0])
    args = {"query": query}
    keep = [query]
    if rng.random() < 0.55:
        args["max_price"] = int(round(d.price * rng.uniform(0.9, 1.4) / 10.0) * 10)
        keep.append(str(args["max_price"]))
    if rng.random() < 0.2:
        args["location"] = _place(chat)
        keep.append(args["location"])
    loc = locative(args["location"]) + " " if "location" in args else ""
    mp = args.get("max_price")
    cap_phrase = rng.choice((f"en fazla {mp} TL", f"{mp} lirayı geçmesin", f"{mp} TL altı",
                             f"{mp} liraya kadar")) if mp else ""
    templates = ([f"{loc}{cap_phrase} {query} nerede var?", f"{loc}{query} arıyorum, {cap_phrase}",
                  f"{loc}{mp} liraya {query} bulabilir miyim?"] if mp else
                 [f"{loc}{query} nerede var, fiyatı ne?", f"{loc}en ucuz {query} nerede?",
                  f"{loc}{query} yemek istiyorum, kim yapıyor?"])
    text = cap(rng.choice(templates).replace("  ", " ").strip())
    step = chat.run("search_dishes", args)
    chat.remember_list(step)
    return Turn("search_dishes", text,
                {"want": f"find the dish '{query}' on nearby menus"
                         + (f" costing at most {mp} TL" if mp else "")
                         + (f" in {args['location']}" if "location" in args else ""),
                 "keep": keep, "kind": "a question about one dish and its price"},
                Lines(), chat.mem, [step], reply_dishes(chat, step))


def _refer(chat: Chat, case: str, allow_there: bool = True) -> tuple[str, str, Lines, str] | None:
    """Pick a shown restaurant and the words for it: (name, code, lines, phrase)."""
    rng = chat.rng
    if not chat.shown and not chat.focus:
        return None
    kinds = []
    if chat.shown:
        kinds += ["ordinal", "name", "name"]
    if allow_there and chat.focus:
        kinds += ["there"]
    kind = rng.choice(kinds)
    idx = ("nom", "gen", "acc", "dat").index(case)
    if kind == "ordinal":
        k = rng.randint(1, min(4, len(chat.shown)))
        name = chat.shown[k - 1]
        code = chat.code(name)
        word = ORDINALS[k][idx]
        if rng.random() < 0.25 and k > 1:
            word = {"nom": f"{k}. sıradaki", "gen": f"{k}. sıradakinin", "acc": f"{k}. sıradakini",
                    "dat": f"{k}. sıradakine"}[case]
        return name, code, Lines(ordinals=[(k, code, name)]), word
    if kind == "there":
        name = chat.focus
        code = chat.code(name)
        return name, code, Lines(there=(code, name)), THERE[case]
    name = rng.choice(chat.shown)
    code = chat.code(name)
    phrase = {"nom": name, "gen": genitive(name), "acc": accusative(name), "dat": dative(name)}[case]
    return name, code, Lines(restaurants=[(code, name)]), phrase


def f_menu(chat: Chat) -> Turn | None:
    rng = chat.rng
    ref = _refer(chat, "gen")
    if ref is None:
        return None
    name, code, lines, phrase = ref
    step = chat.run("get_menu", {"restaurant_ref": code})
    asked = ""
    if rng.random() < 0.3:
        r = chat.world.restaurant(name)
        asked = tr_lower(rng.choice(r.menu).name.split(" (")[0]) if rng.random() < 0.6 else \
            rng.choice(("lahmacun", "künefe", "salata", "çorba", "tatlı"))
        text = cap(rng.choice((f"{phrase} menüsünde {asked} var mı?",
                               f"{phrase} menüsüne bak, {asked} var mı")))
    else:
        text = cap(rng.choice((f"{phrase} menüsünde neler var?", f"{phrase} menüsünü göster",
                               f"{phrase} menüsüne bakalım")))
    chat.focus = name
    return Turn("get_menu", text,
                {"want": "see the menu of " + _ref_desc(lines, name)
                         + (f", asking whether it has {asked}" if asked else ""),
                 "keep": [asked] if asked else [], "refer": _ref_keep(lines, name)},
                lines, chat.mem, [step], reply_menu(chat, step, asked))


def _ref_desc(lines: Lines, name: str) -> str:
    if lines.ordinals:
        return f"the restaurant at position {lines.ordinals[0][0]} of the last list (refer to it by its position, e.g. 'ikincisi')"
    if lines.there:
        return "the restaurant just talked about (refer to it as 'orası' / 'oranın' / 'oraya')"
    return f"the restaurant '{name}' (name it)"


def _ref_keep(lines: Lines, name: str) -> dict:
    if lines.ordinals:
        return {"ordinal": lines.ordinals[0][0]}
    if lines.there:
        return {"there": True}
    return {"name": name}


def f_info(chat: Chat) -> Turn | None:
    rng = chat.rng
    aspect = rng.choice(("hours", "hours", "open", "address", "phone", "campaign"))
    case = {"hours": "nom", "open": "nom", "address": "gen", "phone": "gen", "campaign": "gen"}[aspect]
    ref = _refer(chat, case)
    if ref is None:
        return None
    name, code, lines, phrase = ref
    texts = {"hours": (f"{phrase} kaça kadar açık?", f"{phrase} akşam kaçta kapatıyor?"),
             "open": (f"{phrase} şimdi açık mı?", f"{phrase} açık mı acaba?"),
             "address": (f"{phrase} adresi neresi?", f"{phrase} adresini atar mısın?"),
             "phone": (f"{phrase} telefonu var mı?", f"{phrase} telefon numarası ne?"),
             "campaign": (f"{phrase} bir kampanyası var mı?", f"{phrase} indirimi var mı?")}
    text = cap(rng.choice(texts[aspect]))
    step = chat.run("get_restaurant_info", {"restaurant_ref": code})
    chat.focus = name
    want = {"hours": "know until when it is open", "open": "know if it is open right now",
            "address": "get its address", "phone": "get its phone number",
            "campaign": "know if it has a campaign or discount"}[aspect]
    return Turn("get_restaurant_info", text,
                {"want": f"{want} — about " + _ref_desc(lines, name), "keep": [],
                 "refer": _ref_keep(lines, name)},
                lines, chat.mem, [step],
                reply_info(chat, step, "hours" if aspect == "open" else aspect))


def f_directions(chat: Chat) -> Turn | None:
    rng = chat.rng
    ref = _refer(chat, "dat")
    if ref is None:
        return None
    name, code, lines, phrase = ref
    text = cap(rng.choice((f"{phrase} yürüyerek ne kadar sürer?", f"{phrase} yürüyerek gidilir mi?",
                           f"{phrase} yürümek ne kadar sürer?")))
    step = chat.run("get_directions", {"restaurant_ref": code})
    chat.focus = name
    return Turn("get_directions", text,
                {"want": "know the walking time to " + _ref_desc(lines, name), "keep": ["yürü"],
                 "refer": _ref_keep(lines, name)},
                lines, chat.mem, [step], reply_directions(chat, step))


def f_posts(chat: Chat) -> Turn | None:
    rng, w = chat.rng, chat.world
    if not chat.memory_on:
        return None
    if chat.shown and rng.random() < 0.6:
        ref = _refer(chat, "nom")
        name, code, lines, phrase = ref
        arg = code
    else:
        posted = [p.restaurant for p in w.posts] or [r.name for r in w.restaurants]
        name = rng.choice(posted)
        lines, arg, phrase = Lines(), name, name
        if name in chat.codes.by_kind["R"]:
            code = chat.code(name)
            lines, arg = Lines(restaurants=[(code, name)]), code
    text = cap(rng.choice((f"{phrase} nasıl bir yer?", f"{phrase} hakkında ne demişler?",
                           f"{phrase} için yorumlar nasıl?")))
    if phrase == "orası":
        text = cap(rng.choice(("Orası nasıl bir yer?", "Orası hakkında ne demişler?")))
    step = chat.run("search_posts", {"restaurant": arg})
    chat.focus = name
    return Turn("search_posts", text,
                {"want": "know what people posted about " + _ref_desc(lines, name), "keep": [],
                 "refer": _ref_keep(lines, name)},
                lines, chat.mem, [step], reply_posts(chat, step))


def _friend_phrase(chat: Chat, person: str, case: str) -> str:
    name = person if chat.rng.random() < 0.2 else first_name(person)
    return {"dat": dative(name), "gen": genitive(name), "nom": name}[case]


def f_share(chat: Chat) -> Turn | None:
    rng, w = chat.rng, chat.world
    ref = _refer(chat, "acc")
    if ref is None:
        return None
    name, code, lines, phrase = ref
    args = {"restaurant_ref": code}
    to_kind = rng.choices(("friend", "group", "none"), weights=(65, 22, 13))[0]
    if to_kind == "group" and not w.groups:
        to_kind = "friend"
    if to_kind == "friend":
        person = rng.choice(w.friends)
        fc = chat.friend_code(person)
        lines.friends.append((fc, person))
        args["friend_ref"] = fc
        target = _friend_phrase(chat, person, "dat")
        text = cap(rng.choice((f"{phrase} {target} at", f"{phrase} {target} gönder",
                               f"{target} {phrase} paylaş")))
        keep = [first_name(person)]
    elif to_kind == "group":
        group = rng.choice(list(w.groups))
        gc = chat.group_code(group)
        lines.groups.append((gc, group))
        args["group_ref"] = gc
        text = cap(rng.choice((f"{phrase} {group} grubuna at", f"{group} grubuyla {phrase} paylaş")))
        keep = [group]
    else:
        text = cap(rng.choice((f"{phrase} paylaşmak istiyorum", f"{phrase} birine göndereyim")))
        keep = []
    step = chat.run("share_restaurant", args)
    chat.focus = name
    return Turn("share_restaurant", text,
                {"want": "send " + _ref_desc(lines, name) + " to "
                         + (keep[0] if keep else "someone (no recipient named)"),
                 "keep": keep, "refer": _ref_keep(lines, name)},
                lines, chat.mem, [step], reply_card(chat, step), card=True)


def f_save(chat: Chat) -> Turn | None:
    rng = chat.rng
    ref = _refer(chat, "acc")
    if ref is None:
        return None
    name, code, lines, phrase = ref
    text = cap(rng.choice((f"{phrase} kaydeder misin", f"{phrase} kaydedelim", f"{phrase} listeme ekle")))
    step = chat.run("save_restaurant", {"restaurant_ref": code})
    chat.focus = name
    return Turn("save_restaurant", text,
                {"want": "save " + _ref_desc(lines, name) + " in the app", "keep": ["kaydet"],
                 "refer": _ref_keep(lines, name)},
                lines, chat.mem, [step], reply_card(chat, step), card=True)


def f_draft(chat: Chat) -> Turn:
    rng, w = chat.rng, chat.world
    message = rng.choice(MESSAGES)
    lines, args = Lines(), {"text": message}
    if w.groups and rng.random() < 0.25:
        group = rng.choice(list(w.groups))
        gc = chat.group_code(group)
        lines.groups.append((gc, group))
        args["group_ref"] = gc
        target, keep = f"{group} grubuna", [group]
    else:
        person = rng.choice(w.friends)
        fc = chat.friend_code(person)
        lines.friends.append((fc, person))
        args["friend_ref"] = fc
        target, keep = _friend_phrase(chat, person, "dat"), [first_name(person)]
    body = message.rstrip("?.!")
    text = cap(rng.choice((f"{target} yaz: {message}", f"{target} \"{body}\" diye yaz",
                           f"{target} mesaj at, {body} de", f"{target} şunu yaz: {message}")))
    step = chat.run("draft_message", args)
    return Turn("draft_message", text,
                {"want": f"have a message drafted to {keep[0]} saying exactly: {message}",
                 "keep": keep + [body], "verbatim": body},
                lines, chat.mem, [step], reply_card(chat, step), card=True)


def f_prefs(chat: Chat) -> Turn:
    rng, w = chat.rng, chat.world
    text = rng.choice(("Neleri sevdiğimi biliyor musun?", "Tercihlerim neler, hatırlıyor musun?",
                       "Benim yemek zevkimi biliyor musun?", "Alerjilerim kayıtlı mı?"))
    step = chat.run("get_user_preferences", {})
    chat.diet_known = chat.diet_known or bool(w.diet)
    return Turn("get_user_preferences", text,
                {"want": "know what the app knows about their food preferences, diet and allergies",
                 "keep": []}, Lines(), chat.mem, [step], reply_prefs(chat, step))


def f_prefs_search(chat: Chat) -> Turn:
    rng, w = chat.rng, chat.world
    text = rng.choice(("Bana göre bir yer öner", "Zevkime uygun bir mekan bul",
                       "Sevdiğim şeylerden bir yer bul bana", "Tercihlerime göre nerede yesem?"))
    s1 = chat.run("get_user_preferences", {})
    chat.diet_known = chat.diet_known or bool(w.diet)
    liked = s1.result["cuisines"][0]
    args = {"query": FOOD_WORDS.get(liked, (tr_lower(liked),))[0], "price_level": s1.result["price"]}
    s2 = chat.run("search_restaurants", args)
    chat.remember_list(s2)
    if s2.result.get("results"):
        chat.focus = s2.result["results"][0]["name"]
    res = s2.result.get("results", [])
    if res:
        names = [r["name"] for r in res[:3]]
        reply = (f"{liked} sevdiğin için ona baktım: {join_names(names)}. "
                 f"En yakını {res[0]['name']}, {res[0]['km']} km.")
    else:
        reply = reply_search(chat, s2)
    return Turn("prefs_search", text,
                {"want": "get a place suggestion that fits their own taste (they do not say what they like)",
                 "keep": []}, Lines(), chat.mem, [s1, s2], reply)


def f_visits(chat: Chat) -> Turn | None:
    rng, w = chat.rng, chat.world
    if not chat.memory_on:
        return None
    args, keep = {}, []
    phrase = rng.choice(DATE_PHRASES) if rng.random() < 0.55 else ""
    if phrase:
        _, since, until = date_range(phrase, chat.moment.date())
        args["since"] = since
        if until:
            args["until"] = until
        keep.append(phrase)
    mode = rng.choice(("list", "count", "cuisine", "restaurant"))
    if mode == "cuisine":
        cuisine = rng.choice([v[2] for v in w.visits] or [rng.choice(sorted(FOOD_WORDS))])
        word = FOOD_WORDS.get(cuisine, (tr_lower(cuisine),))[0]
        args["cuisine"] = word
        keep.append(word)
        text = rng.choice((f"{phrase} kaç kere {word} yedim?", f"{phrase} hiç {word} yedim mi?"))
    elif mode == "restaurant":
        name = rng.choice([v[1] for v in w.visits] or [rng.choice(w.restaurants).name])
        args["restaurant"] = name
        keep.append(name)
        text = rng.choice((f"{phrase} {dative(name)} kaç kere gittim?",
                           f"En son ne zaman {dative(name)} gittim?"))
        if "En son" in text:
            args.pop("since", None), args.pop("until", None)
            keep = [name]
            phrase = ""
    elif mode == "count":
        text = rng.choice((f"{phrase} kaç ayrı mekanda yemek yedim?", f"{phrase} kaç kere dışarıda yedim?"))
    else:
        text = rng.choice((f"{phrase} nerelerde yemek yedim?", f"{phrase} nereye gittim yemeğe?",
                           f"{phrase} gittiğim yerleri göster"))
    text = cap(text.strip())
    step = chat.run("my_visits", args)
    return Turn("my_visits", text,
                {"want": "know about the restaurants they themselves went to"
                         + (f" ({phrase})" if phrase else ""), "keep": keep},
                Lines(), memory_for(chat, phrase, force=bool(phrase)), [step],
                reply_visits(chat, step, phrase))


def f_recs(chat: Chat) -> Turn | None:
    rng = chat.rng
    if not chat.memory_on:
        return None
    args, keep = {}, []
    phrase = rng.choice(("geçen hafta", "geçen ay", "bu ay")) if rng.random() < 0.35 else ""
    if phrase:
        _, since, until = date_range(phrase, chat.moment.date())
        args["since"] = since
        if until:
            args["until"] = until
        keep.append(phrase)
    text = cap(rng.choice((f"{phrase} bana hangi yerleri önermiştin?", f"{phrase} önerdiğin yerler hangileriydi?",
                           f"{phrase} bana hangi mekanları önerdin?")).strip())
    step = chat.run("my_recommendations", args)
    return Turn("my_recommendations", text,
                {"want": "list the places the assistant recommended to them before"
                         + (f" ({phrase})" if phrase else ""), "keep": keep},
                Lines(), memory_for(chat, phrase, force=bool(phrase)), [step], reply_recs(chat, step))


def f_saved(chat: Chat) -> Turn | None:
    rng, w = chat.rng, chat.world
    if not chat.memory_on:
        return None
    mode = rng.choice(("all", "restaurant", "dish", "query"))
    args, keep = {}, []
    if mode == "restaurant":
        args["item_type"] = "restaurant"
        text = rng.choice(("Kaydettiğim mekanları göster", "Kaç restoran kaydetmişim?"))
    elif mode == "dish":
        args["item_type"] = "dish"
        text = rng.choice(("Kaydettiğim yemekler neler?", "Kayıtlı yemeklerimi göster"))
    elif mode == "query":
        if w.saved_dishes and rng.random() < 0.4:
            dish_, venue, _ = rng.choice(w.saved_dishes)
            args.update(item_type="dish", query=venue)
            keep.append(venue)
            text = rng.choice((f"{dative(venue)} kaydettiğim yemek neydi?",
                               f"{venue} için kaydettiğim yemekleri göster"))
        else:
            word, _ = _food(chat)
            args["query"] = word
            keep.append(word)
            text = rng.choice((f"Kaydettiklerimde {word} var mı?", f"Kaydettiğim {word} yerleri hangileri?"))
    else:
        text = rng.choice(("Kaydettiklerimi göster", "Neleri kaydetmiştim?"))
    step = chat.run("search_saved", args)
    return Turn("search_saved", text,
                {"want": "see what they saved in the app"
                         + {"restaurant": " (restaurants only)", "dish": " (dishes only)",
                            "query": f" matching '{args.get('query')}'", "all": ""}[mode],
                 "keep": keep + ["kaydet"]}, Lines(), chat.mem, [step], reply_saved(chat, step))


def f_shared(chat: Chat) -> Turn | None:
    rng, w = chat.rng, chat.world
    if not chat.memory_on:
        return None
    args, lines, keep = {}, Lines(), []
    mode = rng.choice(("sent", "received", "friend", "group", "any"))
    if mode == "sent":
        args["direction"] = "sent"
        text = rng.choice(("Benim attığım yerler neler?", "Arkadaşlarıma gönderdiğim mekanlar"))
    elif mode == "received":
        args["direction"] = "received"
        text = rng.choice(("Bana atılan yerleri göster", "Bana kim ne göndermiş?"))
    elif mode == "friend":
        person = rng.choice(w.friends)
        fc = chat.friend_code(person)
        lines.friends.append((fc, person))
        args["friend_ref"] = fc
        args["direction"] = "received"
        text = rng.choice((f"{_friend_phrase(chat, person, 'gen')} bana attığı yerler",
                           f"{_friend_phrase(chat, person, 'nom')} bana ne yollamıştı?"))
        keep.append(first_name(person))
    elif mode == "group":
        if not w.groups:
            return None
        group = rng.choice(list(w.groups))
        gc = chat.group_code(group)
        lines.groups.append((gc, group))
        args["group_ref"] = gc
        text = f"{group} grubuna atılanlar neler?"
        keep.append(group)
    else:
        text = rng.choice(("Paylaşılan restoranlar neler?", "Sohbetlerde paylaşılan yerleri göster"))
    if mode in ("sent", "received", "any") and rng.random() < 0.3:
        kind = rng.choice(("restaurant", "menu", "dish"))
        args["item_type"] = kind
        text = text.replace("yerler", {"restaurant": "restoranlar", "menu": "menüler", "dish": "yemekler"}[kind])
    step = chat.run("search_shared_items", args)
    return Turn("search_shared_items", text,
                {"want": "find restaurants/menus/dishes shared in chats "
                         + {"sent": "that they sent", "received": "that were sent to them",
                            "friend": f"that {keep[0] if keep else ''} sent them",
                            "group": "sent to that group", "any": "(any direction)"}[mode],
                 "keep": keep}, lines, chat.mem, [step], reply_shared(chat, step))


def f_friend_visits(chat: Chat) -> Turn | None:
    rng, w = chat.rng, chat.world
    if not chat.memory_on:
        return None
    args, lines, keep = {}, Lines(), []
    if rng.random() < 0.4:
        posters = [p.author for p in w.posts if p.author in w.friends]
        person = rng.choice(posters if posters and rng.random() < 0.75 else w.friends)
        fc = chat.friend_code(person)
        lines.friends.append((fc, person))
        args["friend_ref"] = fc
        keep.append(first_name(person))
        text = rng.choice((f"{_friend_phrase(chat, person, 'nom')} nerelere gitti?",
                           f"{_friend_phrase(chat, person, 'nom')} son zamanlarda nerede yedi?"))
    elif rng.random() < 0.5:
        word, _ = _food(chat)
        args["query"] = word
        keep.append(word)
        text = rng.choice((f"Arkadaşlarımdan {word} yiyen oldu mu?", f"Arkadaşlarım nerede {word} yedi?"))
    else:
        text = rng.choice(("Arkadaşlarım nerelere gitmiş?", "Arkadaşlar son günlerde nerelere takılmış?"))
    phrase = ""
    if rng.random() < 0.3:
        phrase = rng.choice(("geçen hafta", "bu hafta", "bu ay"))
        args["since"] = date_range(phrase, chat.moment.date())[1]
        text = f"{phrase} {text[0].lower()}{text[1:]}"
        keep.append(phrase)
    step = chat.run("friend_visits", args)
    return Turn("friend_visits", cap(text),
                {"want": "know where their friends went (from friends' posts)", "keep": keep},
                lines, memory_for(chat, phrase, force=bool(phrase)), [step],
                reply_friend_visits(chat, step))


def f_campaigns(chat: Chat) -> Turn | None:
    rng = chat.rng
    if not chat.memory_on:
        return None
    args, keep = {}, []
    if rng.random() < 0.3:
        args["location"] = _place(chat)
        keep.append(args["location"])
    if rng.random() < 0.35:
        word, _ = _food(chat)
        args["query"] = word
        keep.append(word)
    loc = locative(args["location"]) + " " if "location" in args else "yakında "
    q = args.get("query", "")
    text = cap(rng.choice((f"{loc}{q + ' için ' if q else ''}kampanya var mı?",
                           f"{loc}indirimli {q + ' yeri' if q else 'bir yer'} var mı?")))
    step = chat.run("search_campaigns", args)
    chat.remember_list(step)
    return Turn("search_campaigns", text,
                {"want": "find running campaigns/discounts" + (f" for {q}" if q else "")
                         + (f" in {args['location']}" if "location" in args else " nearby"),
                 "keep": keep + ["kampanya" if "kampanya" in text else "indirim"]},
                Lines(), chat.mem, [step], reply_campaigns(chat, step))


# ---- chains (several tools in one message) ----------------------------------
def f_chain(chat: Chat) -> Turn | None:
    rng, w = chat.rng, chat.world
    word, _ = _food(chat)
    agent = AGENT.get(word, f"{word} yeri")
    if word in AGENT and fold(agent)[:4] != fold(word)[:4]:
        word = agent  # "en yakın meyhane": the user's word is the query
    then = rng.choice(("menu", "directions", "share", "info"))
    s1 = chat.run("search_restaurants", {"query": word})
    res = s1.result.get("results", [])
    if not res:
        return None
    chat.remember_list(s1)
    first = res[0]
    lines = Lines()
    if then == "menu":
        text = rng.choice((f"En yakın {genitive(agent)} menüsünü göster",
                           f"Yakındaki en yakın {genitive(agent)} menüsünde neler var?"))
        s2 = chat.run("get_menu", {"restaurant_ref": first["ref"]})
        reply = reply_menu(chat, s2)
        want = f"see the menu of the nearest {word} place"
    elif then == "directions":
        text = rng.choice((f"En yakın {dative(agent)} yürüyerek ne kadar sürer?",
                           f"En yakın {agent} ne kadar uzakta, yürüyerek kaç dakika?"))
        s2 = chat.run("get_directions", {"restaurant_ref": first["ref"]})
        reply = reply_directions(chat, s2)
        want = f"know the walking time to the nearest {word} place"
    elif then == "info":
        text = rng.choice((f"En yakın {agent} kaça kadar açık?", f"En yakın {agent} şimdi açık mı?"))
        s2 = chat.run("get_restaurant_info", {"restaurant_ref": first["ref"]})
        reply = reply_info(chat, s2, "hours")
        want = f"know whether / until when the nearest {word} place is open"
    else:
        person = rng.choice(w.friends)
        fc = chat.friend_code(person)
        lines.friends.append((fc, person))
        text = rng.choice((f"En yakın {accusative(agent)} {_friend_phrase(chat, person, 'dat')} at",
                           f"Yakındaki en yakın {accusative(agent)} {_friend_phrase(chat, person, 'dat')} gönder"))
        s2 = chat.run("share_restaurant", {"restaurant_ref": first["ref"], "friend_ref": fc})
        reply = reply_card(chat, s2)
        want = f"send the nearest {word} place to {first_name(person)}"
    chat.focus = first["name"]
    keep = [word] + ([first_name(lines.friends[0][1])] if lines.friends else [])
    return Turn("chain_" + then, cap(text), {"want": want + " (they do not know its name yet)",
                                             "keep": keep + ["en yakın"]},
                lines, chat.mem, [s1, s2], reply, card=then == "share")


def f_named(chat: Chat) -> Turn | None:
    """A restaurant named but never shown: no code line, so search for it first."""
    rng, w = chat.rng, chat.world
    fresh = [r for r in w.restaurants if r.name not in chat.codes.by_kind["R"]]
    if not fresh:
        return None
    r = rng.choice(fresh)
    then = rng.choice(("menu", "menu", "info", "directions"))
    s1 = chat.run("search_restaurants", {"query": r.name})
    res = s1.result.get("results", [])
    if not res or res[0]["name"] != r.name:
        return None
    chat.remember_list(s1)
    ref = res[0]["ref"]
    if then == "menu":
        text = rng.choice((f"{genitive(r.name)} menüsünde neler var?", f"{genitive(r.name)} menüsünü göster"))
        s2 = chat.run("get_menu", {"restaurant_ref": ref})
        reply = reply_menu(chat, s2)
    elif then == "info":
        text = rng.choice((f"{r.name} kaça kadar açık?", f"{r.name} şimdi açık mı?"))
        s2 = chat.run("get_restaurant_info", {"restaurant_ref": ref})
        reply = reply_info(chat, s2, "hours")
    else:
        text = f"{dative(r.name)} yürüyerek ne kadar sürer?"
        s2 = chat.run("get_directions", {"restaurant_ref": ref})
        reply = reply_directions(chat, s2)
    chat.focus = r.name
    return Turn("named_" + then, text,
                {"want": {"menu": "see the menu of", "info": "know the opening hours of",
                          "directions": "know the walking time to"}[then] + f" the restaurant '{r.name}'",
                 "keep": [], "refer": {"name": r.name}},
                Lines(), chat.mem, [s1, s2], reply)


def f_dish_then_info(chat: Chat) -> Turn | None:
    rng, w = chat.rng, chat.world
    r = rng.choice(w.restaurants)
    d = rng.choice(r.menu)
    query = tr_lower(d.name.split(" (")[0])
    s1 = chat.run("search_dishes", {"query": query})
    res = s1.result.get("dishes", [])
    if not res:
        return None
    chat.remember_list(s1)
    cheapest = min(res, key=lambda x: int(x["price"]))
    text = cap(rng.choice((f"En ucuz {query} nerede, kaça kadar açık?",
                           f"{query} en ucuz nerede, orası şimdi açık mı?")))
    s2 = chat.run("get_restaurant_info", {"restaurant_ref": cheapest["ref"]})
    chat.focus = cheapest["restaurant"]
    reply = (f"En ucuz {query} {cheapest['restaurant']}: {cheapest['price']} TL. "
             f"{s2.result['status']}")
    return Turn("chain_dish_info", text,
                {"want": f"find where '{query}' is cheapest and whether that place is open",
                 "keep": [query, "ucuz"]}, Lines(), chat.mem, [s1, s2], reply)


# ---- turns without a tool ---------------------------------------------------
def f_smalltalk(chat: Chat) -> Turn:
    rng = chat.rng
    kind = rng.choice(("greet", "greet", "thanks", "thanks", "identity", "capabilities", "time",
                       "date"))
    m = chat.moment
    if kind == "greet":
        text = rng.choice(GREETINGS)
        reply = rng.choice(("Selam! Ben Mustachio. Yakında ne yiyeceğini bulmak, menülere ve "
                            "kampanyalara bakmak için buradayım.",
                            "Merhaba! Canın ne çekiyorsa söyle, çevrende bakayım.",
                            "Selam! Restoran, yemek ya da arkadaşlarının gittiği yerler; ne lazımsa söyle."))
    elif kind == "thanks":
        text = rng.choice(THANKS)
        reply = rng.choice(("Rica ederim, afiyet olsun!", "Ne demek, afiyet olsun!",
                            "Rica ederim. Başka bir şey lazım olursa buradayım."))
    elif kind == "identity":
        text = rng.choice(("Sen kimsin?", "Sen ne işe yarıyorsun?", "Adın ne?"))
        reply = ("Ben Mustachio, feast uygulamasının yemek asistanıyım. Restoran, menü, kampanya ve "
                 "arkadaşlarının önerileri konusunda yardım ederim.")
    elif kind == "capabilities":
        text = rng.choice(("Neler yapabiliyorsun?", "Bana nasıl yardım edebilirsin?"))
        reply = ("Yakındaki restoranları ve yemekleri bulur, menü, saat ve yol bilgisine bakarım. "
                 "Arkadaşına mesaj taslağı ya da restoran kartı da hazırlayabilirim; göndermek senin elinde.")
    elif kind == "time":
        text = rng.choice(("Saat kaçtır?", "Saat kaç olmuş?", "Şu an saat kaç acaba?"))
        reply = f"Saat {m:%H:%M}."
    else:
        text = rng.choice(("Bugün günlerden ne?", "Tarih kaç bugün?", "Bugün hangi gün?"))
        reply = f"Bugün {contract.DAYS_TR[m.weekday()]}, {m.day} {contract.MONTHS_TR[m.month - 1]} {m.year}."
    return Turn("smalltalk_" + kind, text, {"want": {"greet": "greet the assistant",
                                                   "thanks": "thank the assistant",
                                                   "identity": "ask who the assistant is",
                                                   "capabilities": "ask what the assistant can do",
                                                   "time": "ask what time it is",
                                                   "date": "ask what day/date it is"}[kind],
                                           "keep": []},
                Lines(), chat.mem, [], reply, keep_reply=kind in ("time", "date"))


def f_order(chat: Chat) -> Turn:
    rng = chat.rng
    lines = Lines()
    if chat.shown and rng.random() < 0.6:
        name = rng.choice(chat.shown)
        code = chat.code(name)
        lines.restaurants.append((code, name))
        target = rng.choice((f"{ablative_(name)} ", f"{name} için "))
    else:
        name, target = "", ""
    kind = rng.choice(("order", "reserve"))
    if kind == "order":
        text = cap(rng.choice((f"{target}sipariş verebilir miyim?", f"{target}2 porsiyon sipariş ver",
                               f"{target}eve yemek söyle")))
        reply = rng.choice(("feast'te sipariş yok, o yüzden sipariş veremiyorum.",
                            "feast üzerinden sipariş verilemiyor."))
        reply += (f" İstersen {genitive(name)} menüsüne bakabilirim." if name else
                  " İstersen yakındaki yerleri ve menülerini bulabilirim.")
        want = "order food"
    else:
        text = cap(rng.choice((f"{target}rezervasyon yap", f"{target}bu akşama 4 kişilik yer ayırt",
                               f"{target}yer ayırtabilir misin?")))
        reply = "feast'te rezervasyon yok, masa ayırtamıyorum."
        reply += (f" İstersen {genitive(name)} adresine ve saatlerine bakabilirim." if name else
                  " İstersen gideceğin yerin saatlerine bakabilirim.")
        want = "make a table reservation"
    return Turn("refuse_" + kind, text, {"want": want + (f" at {name}" if name else ""),
                                         "keep": [name] if name else []},
                lines, chat.mem, [], reply)


def ablative_(name: str) -> str:
    return locative(name) + "n"


def f_off_topic(chat: Chat) -> Turn:
    text = chat.rng.choice(OFF_TOPIC)
    reply = chat.rng.choice(("Bunda yardımcı olamam; ben yemek ve restoran konularına bakıyorum.",
                             "Bu konu benim alanım değil. Yemek, restoran ya da menü için buradayım."))
    return Turn("off_topic", text, {"want": "ask something unrelated to food (keep the topic)",
                                    "keep": []}, Lines(), chat.mem, [], reply)


def f_not_friend(chat: Chat) -> Turn:
    rng = chat.rng
    name = rng.choice([n for n in NOT_FRIENDS if all(first_name(f) != n for f in chat.world.friends)])
    message = rng.choice(MESSAGES)
    text = cap(rng.choice((f"{dative(name)} yaz: {message}", f"{dative(name)} \"{message.rstrip('?.!')}\" de")))
    reply = rng.choice((f"{name} arkadaş listende görünmüyor, o yüzden taslak hazırlayamıyorum.",
                        f"Arkadaş listende {name} yok; feast'te ekli olmayan birine mesaj hazırlayamam."))
    return Turn("not_friend", text, {"want": f"have a message drafted to {name}: {message}",
                                     "keep": [name]},
                Lines(not_friends=[name]), chat.mem, [], reply)


def f_not_found(chat: Chat) -> Turn:
    rng = chat.rng
    name = rng.choice(NOT_FOUND)
    kind = rng.choice(("open", "menu", "where"))
    text = {"open": f"{name} şimdi açık mı?", "menu": f"{genitive(name)} menüsünü göster",
            "where": f"{name} nerede?"}[kind]
    reply = rng.choice((f"{name} feast'te görünmüyor, o yüzden bilgisine ulaşamıyorum.",
                        f"{name} diye bir restoranı feast'te bulamadım."))
    return Turn("not_found", text, {"want": f"ask about the restaurant '{name}' ({kind})",
                                    "keep": [name]},
                Lines(not_found=[name]), chat.mem, [], reply)


def f_no_memory(chat: Chat) -> Turn | None:
    if chat.memory_on:
        return None
    rng = chat.rng
    text = rng.choice(("Geçen hafta hangi mekanlara gittim?", "Kaydettiğim mekanları göster",
                       "Önceden bana hangi mekanları önermiştin?", "Arkadaşlarım en son nerelerde yemiş?",
                       "Bana kim restoran göndermişti?"))
    reply = rng.choice(("Bu bilgiyi şu an göremiyorum; geçmişe bakmam için hafızanın açık olması gerekiyor.",
                        "Geçmiş kayıtlarına şu an erişemiyorum, hafıza kapalı. Ama yakında yeni bir yer bulabilirim."))
    return Turn("no_memory", text, {"want": "ask about their own history in the app", "keep": []},
                Lines(), None, [], reply)


def f_compare(chat: Chat) -> Turn | None:
    """A question the last result list already answers: no tool."""
    if len(chat.shown) < 2 or not chat.turns or not chat.turns[-1].steps:
        return None
    last = chat.turns[-1].steps[-1]
    res = last.result.get("results")
    if last.name != "search_restaurants" or not res or len(res) < 2:
        return None
    rng = chat.rng
    kind = rng.choice(("near", "open"))
    if kind == "near":
        text = rng.choice(("Hangisi daha yakın?", "En yakını hangisi?"))
        best = min(res, key=lambda r: r["km"])
        reply = f"En yakını {best['name']}, {best['km']} km."
    else:
        text = rng.choice(("Bunlardan hangisi açık?", "Hangileri şu an açık?"))
        opened = [r["name"] for r in res if r["open"]]
        reply = (f"Şu an açık olanlar: {join_names(opened[:3])}." if opened else
                 "Listedekilerin hiçbiri şu an açık görünmüyor.")
    return Turn("from_history", text, {"want": "ask a follow-up the previous list already answers",
                                       "keep": []}, Lines(), chat.mem, [], reply)


def f_chosen_place(chat: Chat) -> Turn | None:
    """The app asked "hangisi?" and the user picked an ambiguous place (L code)."""
    rng, w = chat.rng, chat.world
    if not w.ambiguous:
        return None
    name = rng.choice(sorted(w.ambiguous))
    label = rng.choice(w.ambiguous[name])
    lc = chat.codes.code("L", label)
    chat.codes.give(lc)
    word, _ = _food(chat)
    text = cap(rng.choice((f"{locative(name)} {word} yenecek bir yer söyler misin?",
                           f"{name} tarafında {word} öner")))
    lines = Lines(place=(lc, label))
    if rng.random() < 0.5:
        step = chat.run("search_restaurants", {"query": word, "location": lc})
        chat.remember_list(step)
        return Turn("chosen_place_call", text,
                    {"want": f"find {word} places in {name}", "keep": [word, name]},
                    lines, chat.mem, [step], reply_search(chat, step, label.split(",")[0]))
    # the app ran the search itself; its result rides on the message
    result = w.run("search_restaurants", {"query": word, "location": lc}, chat.codes)
    lines.app_search = result
    tmp = Step("search_restaurants", {"query": word, "location": lc}, result)
    chat.remember_list(tmp)
    return Turn("chosen_place_given", text,
                {"want": f"find {word} places in {name}", "keep": [word, name]},
                lines, chat.mem, [], reply_search(chat, tmp, label.split(",")[0]))


FAMILIES = {
    # name: (builder, weight as an opener, weight as a follow-up)
    "search": (f_search, 30, 8), "dishes": (f_dishes, 16, 5), "menu": (f_menu, 0, 12),
    "info": (f_info, 0, 10), "directions": (f_directions, 0, 7), "posts": (f_posts, 3, 5),
    "share": (f_share, 0, 8), "save": (f_save, 0, 5), "draft": (f_draft, 5, 5),
    "prefs": (f_prefs, 2, 1), "prefs_search": (f_prefs_search, 4, 1), "visits": (f_visits, 6, 2),
    "recs": (f_recs, 3, 1), "saved": (f_saved, 5, 2), "shared": (f_shared, 4, 2),
    "friend_visits": (f_friend_visits, 4, 2), "campaigns": (f_campaigns, 4, 2),
    "chain": (f_chain, 8, 3), "dish_info": (f_dish_then_info, 3, 1), "named": (f_named, 4, 3),
    "smalltalk": (f_smalltalk, 6, 5), "order": (f_order, 2, 3), "off_topic": (f_off_topic, 2, 1),
    "not_friend": (f_not_friend, 2, 1), "not_found": (f_not_found, 2, 1),
    "no_memory": (f_no_memory, 3, 1), "compare": (f_compare, 0, 3),
    "chosen_place": (f_chosen_place, 2, 1),
}


#: Families whose reply recommends dishes, so the user's diet binds it.
RECOMMEND = {"search_dishes", "get_menu", "chain_menu", "named_menu", "chain_dish_info", "search_campaigns",
             "prefs_search", "search_restaurants", "chosen_place_call", "chosen_place_given"}


# --------------------------------------------------------------------------
# Conversations
# --------------------------------------------------------------------------
@dataclass
class Example:
    id: str
    memory: bool
    turns: list[Turn]
    moments: list[datetime]


def conversation(rng: random.Random, index: int) -> Example:
    memory_on = rng.random() < 0.55
    world = W.random_world(rng, memory_on=memory_on)
    chat = Chat(rng=rng, world=world, memory_on=memory_on, moment=world.now)
    n = rng.choices((1, 2, 3, 4), weights=(30, 35, 22, 13))[0]
    moments = []
    for i in range(n):
        names = list(FAMILIES)
        weights = [FAMILIES[f][1 if i == 0 else 2] for f in names]
        for _ in range(12):
            chat.mem = memory_for(chat)
            fam = rng.choices(names, weights=weights)[0]
            turn = FAMILIES[fam][0](chat)
            if turn is not None:
                break
        else:
            continue
        seen = chat.diet_known or (turn.memory is not None and bool(world.diet))
        turn.avoid = world.avoid_words(turn.text) if seen and turn.family in RECOMMEND else ()
        if seen:
            chat.diet_known = True
        chat.turns.append(turn)
        moments.append(chat.moment)
        chat.moment = chat.moment + timedelta(minutes=rng.randint(1, 4))
    return Example(f"app-{index:06d}", memory_on, chat.turns, moments)


def call_message(step: Step) -> dict:
    return {"role": "assistant", "supervise": True,
            "tool_calls": [{"type": "function", "function": {"name": step.name,
                                                             "arguments": step.args}}]}


def tool_message(step: Step) -> dict:
    return {"role": "tool", "content": [{"type": "tool_response", "name": step.name,
                                         "response": step.result}]}


def offered_for(rng: random.Random, text: str, memory: bool, needed: set[str]) -> list[str]:
    """The tools a message is sent with: the selector's subset, varied, never missing a needed one."""
    if not memory:
        return list(contract.ALWAYS)
    base = set(contract.select_tools(text, True))
    roll = rng.random()
    if roll < 0.2:
        base = set(contract.NAMES)
    elif roll < 0.35:
        base |= set(rng.sample(contract.NAMES, k=rng.randint(1, 3)))
    base |= needed
    return list(contract.ordered(base))


def render(example: Example, texts: list[str] | None = None, replies: list[str] | None = None,
           rng: random.Random | None = None) -> dict:
    """The conversation as training rows (messages the template reads)."""
    rng = rng or random.Random(example.id)
    messages = []
    for i, turn in enumerate(example.turns):
        text = texts[i] if texts else turn.text
        reply = replies[i] if replies else turn.reply
        content = contract.user_content(text, example.moments[i], turn.memory, turn.lines)
        needed = {s.name for s in turn.steps}
        messages.append({"role": "user", "content": content,
                         "offered": offered_for(rng, text, example.memory, needed),
                         "family": turn.family})
        for step in turn.steps:
            messages.append(call_message(step))
            messages.append(tool_message(step))
        messages.append({"role": "assistant", "content": reply, "supervise": True})
    return {"id": example.id, "memory": example.memory, "messages": messages,
            "families": [t.family for t in example.turns]}


def teacher_jobs(example: Example) -> list[dict]:
    """What the teacher is asked for this conversation (user rewrites and replies)."""
    jobs = []
    history: list[str] = []
    earlier: list[dict] = []
    for i, turn in enumerate(example.turns):
        jobs.append({
            "id": example.id, "turn": i, "family": turn.family, "text": turn.text,
            "intent": turn.intent, "history": list(history[-4:]),
            "results": [{"tool": s.name, "args": s.args, "result": s.result} for s in turn.steps],
            "lines": turn.lines.after(), "memory": turn.memory.block() if turn.memory else "",
            "now": contract.now_line(example.moments[i]), "reply": turn.reply,
            "card": turn.card, "keep_reply": turn.keep_reply,
            "avoid": list(turn.avoid), "app_search": turn.lines.app_search is not None,
            "history_results": list(earlier[-3:]),
        })
        earlier += [s.result for s in turn.steps]
        history.append(f"user: {turn.text}")
        history.append(f"assistant: {turn.reply}")
    return jobs


def build(size: int, seed: int) -> list[Example]:
    rng = random.Random(seed)
    out = []
    for index in range(size):
        ex = conversation(rng, index)
        if ex.turns:
            out.append(ex)
    return out
