"""A simulated feast neighbourhood that answers the app contract's 16 tools.

The tools of :mod:`feast_ai.agent.contract` return the shapes the feast app
returns (``{"results": [{"ref": "R1", "name": …, "area": …, "km": …}]}``
and so on).  Three users need a world behind them that is *consistent* - a
menu that holds the dish the search found, a walking time that matches the
distance, a "closed" that matches the clock, a friend's post about a place
the friend visited:

* the TUI (``agent_mode = "app"``): :func:`sample_world`, built around the
  contract's own sample data (Kadıköy, 29 Oct 2026 20:00);
* the training generator (``mustachio/appgen.py``): :func:`random_world`, a
  new neighbourhood for every conversation, from pools that never contain an
  entity of the sample world or of the held-out suite;
* the evaluation: the sample world again, so the suite runs on the app's data.

The result shapes are the training labels' inputs: a key renamed here is a
model retrained.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from . import contract
from .contract import Codes, day_tr
from .text import fold, tr_cap

# --------------------------------------------------------------------------
# Dishes: "name|price|flags".  Flags: m meat, s seafood, v vegetarian,
# V vegan, a spicy, f contains fıstık, c contains ceviz.
# --------------------------------------------------------------------------
CUISINES: dict[str, tuple[str, ...]] = {
    "Döner": ("Et Döner Dürüm|240|m", "Tavuk Döner Dürüm|180|m", "Tereyağlı Et Döner|340|m",
              "Döner Porsiyon|320|m", "Pilav Üstü Tavuk Döner|230|m", "Ayran|40|v",
              "Patates Kızartması|90|V"),
    "Kebap": ("Adana Kebap|360|am", "Urfa Kebap|350|m", "Beyti Sarma|410|m",
              "Patlıcan Kebabı|420|m", "Kuzu Şiş|450|m", "Tavuk Kanat|300|m",
              "Fıstıklı Kebap|440|mf", "Çoban Salata|90|V", "Künefe|170|v", "Acılı Ezme|70|aV"),
    "Pide": ("Lahmacun|110|am", "Kıymalı Pide|240|m", "Kaşarlı Pide|210|v",
             "Kuşbaşılı Pide|290|m", "Karışık Pide|300|m", "Ispanaklı Pide|200|v", "Ayran|40|v"),
    "Ev Yemekleri": ("Kuru Fasulye|180|m", "Pilav|80|V", "Mercimek Çorbası|110|V",
                     "Karnıyarık|240|m", "İzmir Köfte|260|m", "Zeytinyağlı Taze Fasulye|150|V",
                     "Tavuk Sote|230|m", "Etli Nohut|210|m", "Türlü|170|V", "Sütlaç|120|v"),
    "Kahvaltı": ("Serpme Kahvaltı (2 kişilik)|1100|v", "Menemen|210|v", "Sucuklu Yumurta|240|m",
                 "Simit Tabağı|160|v", "Pankek|230|v", "Gözleme|190|v", "Çay|40|V",
                 "Kaymaklı Bal|200|v", "Fıstık Ezmeli Tost|170|vf"),
    "Mantı": ("Kayseri Mantısı|280|m", "Fırın Mantı|300|m", "Vegan Mantı|270|V",
              "Su Böreği|190|v", "Çiğ Börek|150|m", "Ayran|40|v"),
    "Balık": ("Levrek Izgara|620|s", "Çipura|590|s", "Kalamar Tava|420|s",
              "Karides Güveç|480|s", "Hamsi Tava|320|s", "Balık Ekmek|220|s",
              "Roka Salata|120|V", "Tahin Helvası|130|v"),
    "Meyhane": ("Meze Tabağı|450|v", "Haydari|120|v", "Acılı Ezme|110|aV",
                "Arnavut Ciğeri|380|m", "Midye Tava|300|s", "Humus|140|V",
                "Cevizli Muhammara|150|acV", "Kalamar|420|s"),
    "Burger": ("Klasik Burger|340|m", "Cheeseburger|370|m", "Acılı Burger|390|am",
               "Tavuk Burger|300|m", "Vegan Burger|350|V", "Patates|110|V", "Milkshake|180|v",
               "Fıstık Ezmeli Burger|410|mf"),
    "Pizza": ("Margarita|330|v", "Karışık Pizza|420|m", "Sucuklu Pizza|400|m",
              "Vejetaryen Pizza|370|v", "Acılı Pizza|410|am", "Tiramisu|210|v"),
    "İtalyan": ("Trüflü Makarna|480|v", "Bolonez Makarna|390|m", "Lazanya|410|m",
                "Mantarlı Risotto|430|v", "Domatesli Spagetti|320|V", "Panna Cotta|190|v"),
    "Vegan": ("Nohut Köftesi Tabağı|290|V", "Falafel Dürüm|240|V", "Kinoa Salatası|270|V",
              "Mercimek Köftesi|180|V", "Sebzeli Wrap|250|V", "Vegan Brownie|160|V",
              "Cevizli Brownie|170|cV"),
    "Tatlı": ("Fıstıklı Baklava|380|vf", "Cevizli Baklava|330|vc", "Künefe|180|v",
              "Fıstıklı Katmer|260|vf", "Kazandibi|150|v", "Sütlaç|130|v", "Profiterol|160|v",
              "Dondurmalı İrmik Helvası|170|v"),
    "Kahve": ("Filtre Kahve|120|V", "Latte|150|v", "Türk Kahvesi|90|V", "Cheesecake|210|v",
              "Cevizli Kek|140|vc", "Soğuk Demleme|160|V", "Fıstıklı Latte|180|vf",
              "Kruvasan|130|v"),
    "Çorba": ("Mercimek Çorbası|110|V", "Ezogelin|110|V", "İşkembe|180|m", "Kelle Paça|220|m",
              "Tavuk Suyu|130|m", "Yayla Çorbası|110|v"),
    "Tantuni": ("Tantuni Dürüm|230|am", "Yarım Ekmek Tantuni|250|am", "Tavuk Tantuni|190|m",
                "Ayran|40|v", "Şalgam|45|aV"),
    "Köfte": ("Izgara Köfte|320|m", "Kasap Köfte|340|m", "Köfte Ekmek|210|m", "Piyaz|110|V",
              "İrmik Helvası|120|v"),
    "Kokoreç": ("Yarım Kokoreç|220|am", "Çeyrek Kokoreç|150|am", "Midye Dolma (10 adet)|200|s",
                "Şalgam|45|aV"),
    "Uzak Doğu": ("Kaliforniya Roll|420|s", "Somon Nigiri|380|s", "Ramen|390|m",
                  "Vegan Ramen|350|V", "Tavuk Teriyaki|360|m", "Pad Thai|380|mf",
                  "Edamame|150|V"),
    "Çiğ Köfte": ("Çiğ Köfte Dürüm|120|aV", "Çiğ Köfte Porsiyon|160|aV", "Ayran|40|v"),
    "Fırın": ("Poğaça|40|v", "Su Böreği|190|v", "Ekler|60|v", "Simit|25|V", "Açma|35|v",
              "Fıstıklı Rulo|90|vf"),
    "Waffle": ("Meyveli Waffle|290|v", "Fıstıklı Waffle|330|vf", "Çikolatalı Waffle|280|v"),
}
#: Cuisines that are shown together on one restaurant ("Döner, Kebap").
PAIRS = {"Döner": ("Kebap", "Fast Food", "Dürüm"), "Kebap": ("Ocakbaşı", "Pide", "Izgara"),
         "Pide": ("Lahmacun", "Fırın"), "Ev Yemekleri": ("Esnaf Lokantası", "Çorba"),
         "Kahvaltı": ("Kafe", "Fırın"), "Mantı": ("Ev Yemekleri", "Börek"),
         "Balık": ("Deniz Ürünleri", "Meyhane"), "Meyhane": ("Balık", "Meze"),
         "Burger": ("Fast Food", "Amerikan"), "Pizza": ("İtalyan", "Fast Food"),
         "İtalyan": ("Makarna", "Pizza"), "Vegan": ("Vejetaryen", "Salata"),
         "Tatlı": ("Baklava", "Künefe"), "Kahve": ("Kafe", "Tatlı"), "Çorba": ("Ev Yemekleri",),
         "Tantuni": ("Dürüm", "Mersin"), "Köfte": ("Izgara", "Ev Yemekleri"),
         "Kokoreç": ("Sokak Lezzeti", "Midye"), "Uzak Doğu": ("Sushi", "Asya"),
         "Çiğ Köfte": ("Dürüm", "Vegan"), "Fırın": ("Börek", "Pastane"),
         "Waffle": ("Tatlı", "Kafe")}
#: Hours a cuisine keeps (open, close; close past midnight is +24).
HOURS = {"Kahvaltı": (8, 16), "Fırın": (7, 21), "Kahve": (8, 23), "Meyhane": (17, 26),
         "Kokoreç": (12, 27), "Çorba": (7, 23), "Ev Yemekleri": (11, 21), "Tatlı": (10, 24),
         "Waffle": (11, 24), "Balık": (12, 24)}
PRICE_BAND = ((260, "ucuz"), (420, "orta"), (10 ** 6, "pahalı"))

DIETS = {  # preference line -> (flag that conflicts, words a reply must not recommend)
    "Fıstık alerjisi": ("f", ("fıstık",)),
    "Ceviz alerjisi": ("c", ("ceviz",)),
    "Vejetaryen": ("ms", ()),
    "Vegan": ("msv", ()),
    "Acıyı az sever": ("a", ()),
    "Deniz ürünü yemez": ("s", ()),
}
MEMORY_DIET = {"Fıstık alerjisi": "alerji: yer fıstığı", "Ceviz alerjisi": "alerji: ceviz",
               "Vejetaryen": "diyet: vejetaryen", "Vegan": "diyet: vegan",
               "Acıyı az sever": "sevmez: acı", "Deniz ürünü yemez": "sevmez: deniz ürünü"}


@dataclass(frozen=True)
class Dish:
    name: str
    price: int
    flags: str = ""

    @property
    def note(self) -> str:
        notes = []
        if "a" in self.flags and "acılı" not in fold(self.name):
            notes.append("acılı")
        if "V" in self.flags and "vegan" not in fold(self.name):
            notes.append("vegan")
        elif "v" in self.flags and "vejetaryen" not in fold(self.name):
            notes.append("vejetaryen")
        if "f" in self.flags and "fistik" not in fold(self.name):
            notes.append("fıstıklı")
        if "c" in self.flags and "ceviz" not in fold(self.name):
            notes.append("cevizli")
        return ", ".join(notes)

    def line(self) -> str:
        note = self.note
        return f"{self.name}: {self.price} TL" + (f" ({note})" if note else "")

    def conflicts(self, diet: list[str]) -> bool:
        for line in diet:
            bad = DIETS.get(line, ("", ()))[0]
            if line == "Vegan" and "V" not in self.flags:
                return True
            if line == "Vejetaryen" and not ({"v", "V"} & set(self.flags)):
                return True
            if line not in ("Vegan", "Vejetaryen") and set(bad) & set(self.flags):
                return True
        return False


def dish(spec: str, scale: float = 1.0) -> Dish:
    name, price, flags = (spec.split("|") + [""])[:3]
    value = int(round(int(price) * scale / 10.0) * 10) if int(price) > 60 else int(price)
    return Dish(name, max(20, value), flags)


@dataclass
class Restaurant:
    name: str
    district: str
    area: str
    city: str
    pos: tuple[float, float]
    price: str
    tags: tuple[str, ...]
    menu: tuple[Dish, ...]
    hours: tuple[int, int]
    closed_day: int | None = None          # weekday it is closed, if any
    phone: str = ""
    campaigns: tuple[str, ...] = ()

    @property
    def main(self) -> str:
        return self.tags[0]


@dataclass
class Post:
    day: date
    author: str          # friend name, "sen", or a stranger's handle
    handle: str          # "@emreyilmaz"
    restaurant: str
    text: str


@dataclass
class Shared:
    day: date
    sender: str          # "sen" or a friend
    to: str              # "sen", a friend, or "<group> grubu"
    kind: str            # restaurant | menu | dish
    item: str            # restaurant name, or "Dish (Restaurant)"
    restaurant: str


@dataclass
class World:
    now: datetime
    city: str
    home: str                    # district
    home_area: str
    user_pos: tuple[float, float]
    restaurants: list[Restaurant]
    friends: list[str]
    groups: dict[str, list[str]]
    places: dict[str, tuple[str, str, tuple[float, float]]]  # label -> (district, city, pos)
    ambiguous: dict[str, list[str]] = field(default_factory=dict)  # "Cumhuriyet" -> labels
    cuisines_liked: list[str] = field(default_factory=list)
    price_pref: str = "orta"
    diet: list[str] = field(default_factory=list)
    visits: list[tuple[date, str, str, str]] = field(default_factory=list)  # day, name, cuisine, source
    recommendations: list[tuple[date, str, str]] = field(default_factory=list)
    saved_restaurants: list[tuple[str, date]] = field(default_factory=list)
    saved_dishes: list[tuple[str, str, int]] = field(default_factory=list)
    shared: list[Shared] = field(default_factory=list)
    posts: list[Post] = field(default_factory=list)
    memory_on: bool = True

    # ---------------- lookups ----------------
    def restaurant(self, name: str) -> Restaurant | None:
        for r in self.restaurants:
            if r.name == name:
                return r
        return None

    def find_restaurant(self, words: str) -> Restaurant | None:
        """A restaurant named in free text (the app's own lookup), or None."""
        target = fold(words)
        best = None
        for r in self.restaurants:
            name = fold(r.name)
            if name in target or target in name:
                if best is None or len(r.name) > len(best.name):
                    best = r
        return best

    def km(self, r: Restaurant) -> float:
        d = math.dist(self.user_pos, r.pos)
        return max(0.1, round(d, 1))

    def is_open(self, r: Restaurant, at: datetime | None = None) -> bool:
        at = at or self.now
        hour = at.hour + at.minute / 60
        opened, closed = r.hours
        today_ok = r.closed_day != at.weekday()
        yesterday_ok = r.closed_day != (at.weekday() - 1) % 7
        if today_ok and opened <= hour < min(closed, 24):
            return True
        return closed > 24 and yesterday_ok and hour < closed - 24

    def resolve_place(self, value: str, codes: Codes | None) -> tuple[str, tuple[float, float]] | None:
        """A location argument (a name, or an ``L`` code) -> (label, position)."""
        if not value:
            return None
        if codes is not None and contract.CODE.match(value):
            label = codes.name(value)
            if label and label in self.places:
                return label, self.places[label][2]
            return None
        target = fold(value).replace("'", " ").split()
        if not target:
            return None
        head = " ".join(target)
        best = None
        for label, (district, city, pos) in self.places.items():
            for cand in (label.split(",")[0], district):
                c = fold(cand)
                if head.startswith(c) or c.startswith(head) or c == target[0]:
                    if best is None or len(cand) > len(best[0]):
                        best = (cand, label, pos)
        if best is None:
            return None
        return best[1], best[2]

    # ---------------- result items ----------------
    def _ref(self, r: Restaurant, codes: Codes) -> str:
        code = codes.code("R", r.name)
        codes.give(code)
        return code

    def item(self, r: Restaurant, codes: Codes, pos=None) -> dict:
        return {"ref": self._ref(r, codes), "name": r.name, "area": f"{r.district} · {r.area}",
                "km": self.km(r) if pos is None else max(0.1, round(math.dist(pos, r.pos), 1)),
                "price": r.price, "tags": ", ".join(r.tags[:2]), "open": self.is_open(r)}

    # ---------------- matching ----------------
    @staticmethod
    def _matches(query: str, words: list[str]) -> bool:
        """Every word of ``query`` starts like a word of ``words``.

        Folded, with the stem-final consonant alternation evened out
        (kebap/kebabı, yemek/yemeği), and compared on at most five letters, so
        "kebapçı", "ev yemeği" and "dönerci" find "Kebap", "Ev Yemekleri" and
        "Döner" while "kahve" does not find "Kahvaltı".
        """
        terms = [_norm(t) for t in fold(query).replace("'", " ").split() if len(t) >= 3]
        if not terms:
            return True
        pool = [_norm(w) for phrase in words
                for w in fold(phrase).replace("(", " ").replace(",", " ").split()]
        for term in terms:
            head = term[:5]
            if not any(w.startswith(head) or (len(w) >= 4 and term.startswith(w)) for w in pool):
                return False
        return True

    def _near(self, location: str, codes: Codes | None):
        place = self.resolve_place(location, codes) if location else None
        return place

    def _in_place(self, r: Restaurant, place) -> bool:
        if place is None:
            return True
        label, pos = place
        district = self.places[label][0]
        name = label.split(",")[0]
        return r.district == district and (name == district or fold(name) in fold(r.area)
                                           or math.dist(pos, r.pos) < 1.2) \
            or math.dist(pos, r.pos) < 0.9

    # ---------------- the 16 tools ----------------
    def run(self, name: str, args: dict, codes: Codes) -> dict:
        return getattr(self, "t_" + name)(codes=codes, **args)

    def t_search_restaurants(self, codes, query="", location="", cuisine="", max_distance_km=None,
                             price_level="", open_now=None, limit=5) -> dict:
        place = self._near(location, codes)
        if location and place is None:
            return {"results": []}
        found = []
        for r in self.restaurants:
            if not self._in_place(r, place):
                continue
            if query and not self._matches(query, list(r.tags) + [d.name for d in r.menu] + [r.name]):
                continue
            if cuisine and not self._matches(cuisine, list(r.tags)):
                continue
            if max_distance_km is not None and self.km(r) > float(max_distance_km):
                continue
            if price_level and r.price != price_level:
                continue
            if open_now and not self.is_open(r):
                continue
            found.append(r)
        found.sort(key=lambda r: (math.dist(place[1], r.pos) if place else self.km(r)))
        return {"results": [self.item(r, codes) for r in found[:limit]]}

    def t_search_dishes(self, codes, query="", location="", max_price=None, limit=5) -> dict:
        place = self._near(location, codes)
        if location and place is None:
            return {"dishes": []}
        found = []
        for r in self.restaurants:
            if not self._in_place(r, place):
                continue
            for d in r.menu:
                if query and not self._matches(query, [d.name]):
                    continue
                if max_price is not None and d.price > float(max_price):
                    continue
                found.append((r, d))
        found.sort(key=lambda rd: (self.km(rd[0]), rd[1].price))
        return {"dishes": [{"ref": self._ref(r, codes), "restaurant": r.name, "dish": d.name,
                            "price": str(d.price), "km": self.km(r)} for r, d in found[:limit]]}

    def _by_ref(self, codes: Codes, ref: str) -> Restaurant | None:
        name = codes.name(ref)
        return self.restaurant(name) if name else None

    def t_get_menu(self, codes, restaurant_ref) -> dict:
        r = self._by_ref(codes, restaurant_ref)
        if r is None:
            return {"error": f"{restaurant_ref} bulunamadı"}
        return {"ref": restaurant_ref, "name": r.name, "menu": [d.line() for d in r.menu]}

    def status(self, r: Restaurant) -> str:
        opened, closed = r.hours
        if self.is_open(r):
            return f"Şu an açık; {clock(closed % 24)}{suffix(closed % 24)} kapanıyor."
        hour = self.now.hour + self.now.minute / 60
        if r.closed_day == self.now.weekday():
            return f"Bugün kapalı; yarın {clock(opened)}{suffix(opened)} açılıyor."
        if hour < opened:
            return f"Şu an kapalı; {clock(opened)}{suffix(opened)} açılıyor."
        tomorrow = (self.now.weekday() + 1) % 7
        if r.closed_day == tomorrow:
            return "Şu an kapalı; yarın kapalı."
        return f"Şu an kapalı; yarın {clock(opened)}{suffix(opened)} açılıyor."

    def hours_lines(self, r: Restaurant) -> list[str]:
        span = f"{clock(r.hours[0])}–{clock(r.hours[1] % 24)}"
        if r.closed_day is None:
            return [f"Her gün {span}"]
        return [f"{contract.DAYS_TR[r.closed_day]} kapalı", f"Diğer günler {span}"]

    def t_get_restaurant_info(self, codes, restaurant_ref) -> dict:
        r = self._by_ref(codes, restaurant_ref)
        if r is None:
            return {"error": f"{restaurant_ref} bulunamadı"}
        phone = f"Telefon: {r.phone}." if r.phone else "Telefon bilgisi yok."
        if r.campaigns:
            camp = "Kampanya: " + "; ".join(r.campaigns) + "."
        else:
            camp = "Şu an kampanya yok."
        return {"ref": restaurant_ref, "name": r.name, "open_now": self.is_open(r),
                "status": self.status(r), "hours": self.hours_lines(r),
                "address": f"{r.district}, {r.area}, {r.city}", "note": f"{phone} {camp}"}

    def t_get_directions(self, codes, restaurant_ref) -> dict:
        r = self._by_ref(codes, restaurant_ref)
        if r is None:
            return {"error": f"{restaurant_ref} bulunamadı"}
        walk = round(self.km(r) * 1.3 + 0.1, 1)
        return {"ref": restaurant_ref, "name": r.name, "walk_km": walk,
                "walk_min": max(2, int(round(walk * 12)))}

    def t_search_campaigns(self, codes, location="", query="", limit=4) -> dict:
        place = self._near(location, codes)
        if location and place is None:
            return {"results": []}
        found = [r for r in self.restaurants if r.campaigns and self._in_place(r, place)
                 and (not query or self._matches(query, list(r.tags) + [d.name for d in r.menu]
                                                 + [r.name] + list(r.campaigns)))]
        found.sort(key=self.km)
        return {"results": [dict(self.item(r, codes), campaigns=list(r.campaigns))
                            for r in found[:limit]]}

    def t_get_user_preferences(self, codes) -> dict:
        return {"cuisines": list(self.cuisines_liked), "price": self.price_pref,
                "diet": list(self.diet)}

    @staticmethod
    def _in_range(day: date, since: str, until: str) -> bool:
        try:
            if since and day < date.fromisoformat(since):
                return False
            if until and day > date.fromisoformat(until):
                return False
        except ValueError:
            return True
        return True

    def t_my_visits(self, codes, since="", until="", restaurant="", cuisine="") -> dict:
        rows = [v for v in self.visits if self._in_range(v[0], since, until)
                and (not restaurant or self._matches(restaurant, [v[1]]))
                and (not cuisine or self._matches(cuisine, [v[2]]))]
        rows.sort(key=lambda v: v[0], reverse=True)
        told = sorted({v[2] for v in rows if v[3] == "söylediğin"})
        posted = sorted({v[2] for v in rows if v[3] == "gönderisinden"})
        return {"visits": len(rows), "restaurants": len({v[1] for v in rows}),
                "list": [f"{day_tr(d)} | {n} [{c}] | {s}" for d, n, c, s in rows[:8]],
                "cuisines_told": ", ".join(told) or "yok",
                "cuisines_from_posts": ", ".join(posted) or "yok"}

    def t_my_recommendations(self, codes, since="", until="", cuisine="") -> dict:
        rows = [v for v in self.recommendations if self._in_range(v[0], since, until)
                and (not cuisine or self._matches(cuisine, [v[2]]))]
        rows.sort(key=lambda v: v[0], reverse=True)
        return {"recommendations": len(rows),
                "list": [f"{day_tr(d)} | {n} [{c}]" for d, n, c in rows[:8]],
                "cuisines": ", ".join(sorted({c for _, _, c in rows})) or "yok"}

    def t_search_saved(self, codes, item_type="any", query="") -> dict:
        rests = [(n, d) for n, d in self.saved_restaurants
                 if not query or self._matches(query, [n] + list(
                     (self.restaurant(n).tags if self.restaurant(n) else ())))]
        dishes = [(d, r, p) for d, r, p in self.saved_dishes
                  if not query or self._matches(query, [d, r])]
        out: dict = {}
        if item_type in ("any", "restaurant", "", None):
            out["restaurants"] = len(rests)
            out["restaurant_list"] = [f"{n} (kaydedildi {d.isoformat()})" for n, d in rests[:8]]
        if item_type in ("any", "dish", "", None):
            out["dishes"] = len(dishes)
            out["dish_list"] = [f"{d} | {r} | {p} TL" for d, r, p in dishes[:8]]
        return out

    def t_search_posts(self, codes, restaurant) -> dict:
        r = self._by_ref(codes, restaurant) if contract.CODE.match(restaurant or "") else \
            self.find_restaurant(restaurant)
        name = r.name if r else restaurant
        rows = sorted([p for p in self.posts if r and p.restaurant == r.name],
                      key=lambda p: p.day, reverse=True)
        return {"restaurant": name, "posts": len(rows),
                "list": [f"{p.handle if p.author != 'sen' else 'sen'} ({p.day.isoformat()}): "
                         f"\"{p.text}\"" for p in rows[:6]]}

    def t_search_shared_items(self, codes, direction="any", item_type="any", friend_ref="",
                              group_ref="", query="") -> dict:
        friend = codes.name(friend_ref) if friend_ref else None
        group = codes.name(group_ref) if group_ref else None
        rows = []
        for s in self.shared:
            if direction == "sent" and s.sender != "sen":
                continue
            if direction == "received" and s.sender == "sen":
                continue
            if item_type not in ("any", "", None) and s.kind != item_type:
                continue
            if friend and friend not in (s.sender, s.to):
                continue
            if group and s.to != f"{group} grubu":
                continue
            if query and not self._matches(query, [s.item, s.restaurant]):
                continue
            rows.append(s)
        rows.sort(key=lambda s: s.day, reverse=True)
        label = {"restaurant": "restoran", "menu": "menü", "dish": "yemek"}
        return {"shared": len(rows),
                "list": [f"{day_tr(s.day)} | {s.sender} → {s.to} | {label[s.kind]}: {s.item}"
                         for s in rows[:8]]}

    def t_friend_visits(self, codes, friend_ref="", query="", since="") -> dict:
        friend = codes.name(friend_ref) if friend_ref else None
        rows = []
        for p in self.posts:
            if p.author not in self.friends:
                continue
            if friend and p.author != friend:
                continue
            if since and not self._in_range(p.day, since, ""):
                continue
            r = self.restaurant(p.restaurant)
            if query and not self._matches(query, [p.restaurant, p.text]
                                           + (list(r.tags) if r else [])):
                continue
            rows.append(p)
        rows.sort(key=lambda p: p.day, reverse=True)
        return {"posts": len(rows),
                "list": [f"{day_tr(p.day)} | {p.author} | {p.restaurant}: \"{p.text}\""
                         for p in rows[:6]]}

    def _to(self, codes: Codes, friend_ref: str, group_ref: str) -> str:
        if friend_ref:
            return codes.name(friend_ref) or ""
        if group_ref:
            name = codes.name(group_ref)
            return f"{name} grubu" if name else ""
        return ""

    def t_draft_message(self, codes, text, friend_ref="", group_ref="") -> dict:
        to = self._to(codes, friend_ref, group_ref)
        out = {"status": "draft_shown"}
        if to:
            out["to"] = to
        out["say"] = ("Taslak hazır; göndermek için Gönder'e bas." if to else
                      "Taslak hazır; kime gideceğini kartta seçip Gönder'e bas.")
        return out

    def t_share_restaurant(self, codes, restaurant_ref, friend_ref="", group_ref="") -> dict:
        r = self._by_ref(codes, restaurant_ref)
        if r is None:
            return {"error": f"{restaurant_ref} bulunamadı"}
        to = self._to(codes, friend_ref, group_ref)
        out = {"status": "card_shown", "restaurant": r.name}
        if to:
            out["to"] = to
        out["say"] = (f"{r.name} kartı hazır; göndermek için Gönder'e bas." if to else
                      f"{r.name} kartı hazır; kime göndereceğini kartta seçip Gönder'e bas.")
        return out

    def t_save_restaurant(self, codes, restaurant_ref) -> dict:
        r = self._by_ref(codes, restaurant_ref)
        if r is None:
            return {"error": f"{restaurant_ref} bulunamadı"}
        return {"status": "card_shown", "name": r.name,
                "say": f"{r.name} için kart hazır; kaydetmek için Kaydet'e bas."}

    # ---------------- what a reply must not recommend ----------------
    def avoid_words(self, asked: str = "") -> tuple[str, ...]:
        """Dish names the user's diet rules out, for checking a recommendation.

        A dish the user named themselves (``asked``) is not a recommendation,
        and a dish whose name is part of a restaurant's ("Künefe" in "… Künefe
        Salonu") cannot be told apart from it, so neither is listed.
        """
        if not self.diet:
            return ()
        venues = " ".join(fold(r.name) for r in self.restaurants)
        dishes = {fold(d.name) for r in self.restaurants for d in r.menu}
        names = {d.name for r in self.restaurants for d in r.menu if d.conflicts(self.diet)}

        def inside_another(n: str) -> bool:  # "Ramen" in "Vegan Ramen"
            return any(fold(n) in other and fold(n) != other for other in dishes)

        return tuple(sorted(n for n in names if fold(n) not in fold(asked)
                            and fold(n) not in venues and not inside_another(n)))


_ALTERNATION = str.maketrans("bdg", "ptk")


def _norm(word: str) -> str:
    return word.translate(_ALTERNATION)


# --------------------------------------------------------------------------
# Clock words
# --------------------------------------------------------------------------
_HOUR_SUFFIX = {0: "'da", 1: "'de", 2: "'de", 3: "'te", 4: "'te", 5: "'te", 6: "'da", 7: "'de",
                8: "'de", 9: "'da", 10: "'da", 11: "'de", 12: "'de", 13: "'te", 14: "'te",
                15: "'te", 16: "'da", 17: "'de", 18: "'de", 19: "'da", 20: "'de", 21: "'de",
                22: "'de", 23: "'te"}


def clock(hour: float) -> str:
    h = int(hour) % 24
    m = int(round((hour - int(hour)) * 60))
    return f"{h:02d}:{m:02d}"


def suffix(hour: float) -> str:
    """The locative after a clock time ("23:00'te", "20:00'de", "00:00'da")."""
    if hour != int(hour):
        return "'da"  # :30 -> otuzda
    return _HOUR_SUFFIX[int(hour) % 24]


# --------------------------------------------------------------------------
# Places
# --------------------------------------------------------------------------
#: district -> (city, position km, areas)
DISTRICTS: dict[str, tuple[str, tuple[float, float], tuple[str, ...]]] = {
    "Kadıköy": ("İstanbul", (0, 0), ("Moda Caddesi", "Çarşı", "Söğütlüçeşme", "Yeldeğirmeni",
                                      "Bahariye", "Caferağa")),
    "Üsküdar": ("İstanbul", (-1, 4), ("Çarşı", "Kuzguncuk", "Salacak", "Altunizade", "Bağlarbaşı")),
    "Beşiktaş": ("İstanbul", (-3.5, 6), ("Abbasağa", "Çarşı", "Sinanpaşa", "Akaretler")),
    "Ortaköy": ("İstanbul", (-2, 8), ("Meydan", "Mecidiye", "İskele")),
    "Bebek": ("İstanbul", (-1, 11), ("Cevdetpaşa Caddesi", "Sahil", "Küçükbebek")),
    "Şişli": ("İstanbul", (-6, 8.5), ("Halaskargazi Caddesi", "Kurtuluş", "Feriköy", "Bomonti")),
    "Nişantaşı": ("İstanbul", (-5, 7.5), ("Teşvikiye", "Abdi İpekçi", "Valikonağı")),
    "Cihangir": ("İstanbul", (-5, 5), ("Akarsu Yokuşu", "Susam Sokak")),
    "Karaköy": ("İstanbul", (-5.5, 4), ("Kemankeş", "Mumhane Caddesi", "Rıhtım")),
    "Beyoğlu": ("İstanbul", (-6, 5.5), ("İstiklal Caddesi", "Asmalımescit", "Galata", "Tünel")),
    "Fatih": ("İstanbul", (-9, 3), ("Aksaray", "Çarşamba", "Kocamustafapaşa", "Vefa")),
    "Balat": ("İstanbul", (-10, 5), ("Vodina Caddesi", "Fener")),
    "Eminönü": ("İstanbul", (-7.5, 3), ("Mısır Çarşısı", "Sirkeci", "Tahtakale")),
    "Bakırköy": ("İstanbul", (-17, -2), ("Çarşı", "Ataköy", "Yeşilköy Yolu", "Kartaltepe")),
    "Ataşehir": ("İstanbul", (5, 1), ("Barbaros", "Atatürk Mahallesi", "Finans Merkezi")),
    "Maltepe": ("İstanbul", (7, -4), ("Bağdat Caddesi", "Sahil", "Altayçeşme")),
    "Kartal": ("İstanbul", (12, -7), ("Sahil", "Yakacık", "Çarşı")),
    "Bostancı": ("İstanbul", (5, -3), ("İskele", "Bağdat Caddesi")),
    "Göztepe": ("İstanbul", (3, -2), ("Bağdat Caddesi", "Tütüncü Mehmet Efendi")),
    "Fenerbahçe": ("İstanbul", (1, -2.5), ("Fener Kalamış", "Yoğurtçu Parkı")),
    "Acıbadem": ("İstanbul", (2, 2), ("Çeçen Sokak", "Koşuyolu")),
    "Levent": ("İstanbul", (-5, 11), ("Çarşı", "Gonca Sokak")),
    "Etiler": ("İstanbul", (-3, 11), ("Nispetiye Caddesi", "Akatlar")),
    "Sarıyer": ("İstanbul", (-3, 20), ("Sahil", "Yeniköy", "Tarabya")),
    "Çengelköy": ("İstanbul", (1, 7), ("Sahil", "Çınaraltı")),
    "Mecidiyeköy": ("İstanbul", (-6, 9.5), ("Büyükdere Caddesi", "Şişli Camii")),
    "Beylikdüzü": ("İstanbul", (-35, -2), ("Yakuplu", "Adnan Kahveci")),
    "Zeytinburnu": ("İstanbul", (-13, 0), ("Sahil", "Merkezefendi")),
    "Çankaya": ("Ankara", (0, 0), ("Tunalı Hilmi Caddesi", "Kızılay", "Bahçelievler", "Ayrancı")),
    "Kızılay": ("Ankara", (0.5, 1.5), ("Sakarya Caddesi", "Meşrutiyet Caddesi")),
    "Ümitköy": ("Ankara", (-12, -2), ("Galeria", "Çayyolu Yolu")),
    "Yenimahalle": ("Ankara", (-4, 5), ("Demetevler", "Batıkent Yolu")),
    "Alsancak": ("İzmir", (0, 0), ("Kıbrıs Şehitleri Caddesi", "Kordon", "Gazi Kadınlar")),
    "Karşıyaka": ("İzmir", (2, 6), ("Çarşı", "Sahil", "Bostanlı")),
    "Bornova": ("İzmir", (7, 2), ("Küçükpark", "Erzene")),
    "Konak": ("İzmir", (-1, -1.5), ("Kemeraltı", "Göztepe Sahil")),
    "Urla": ("İzmir", (-30, -3), ("İskele", "Çarşı")),
}
#: Neighbourhood names that exist in more than one district (the app asks "hangisi?").
AMBIGUOUS = {
    "Cumhuriyet": ("Şişli", "Beylikdüzü", "Üsküdar"),
    "Bahçelievler": ("Çankaya", "Bakırköy"),
    "Esentepe": ("Şişli", "Kartal"),
    "Barbaros": ("Ataşehir", "Beşiktaş"),
    "Hürriyet": ("Kartal", "Bakırköy"),
    "Merkez": ("Sarıyer", "Şişli", "Bakırköy"),
    "Mimar Sinan": ("Üsküdar", "Fatih"),
    "Yıldıztepe": ("Bakırköy", "Ümitköy"),
    "Zafer": ("Bakırköy", "Bornova"),
    "Fevzi Çakmak": ("Kartal", "Bakırköy"),
}

# --------------------------------------------------------------------------
# Name pools.  The sample world (and the held-out suite on it) uses its own
# entities; :data:`HELD_OUT` lists them and random worlds never draw one.
# --------------------------------------------------------------------------
FIRST = ("Ahmet", "Mehmet", "Mustafa", "Ali", "Hüseyin", "Murat", "Ömer", "Yusuf", "Fatma",
         "Merve", "Büşra", "Esra", "Hatice", "Seda", "Gizem", "Ece", "Cem", "Onur", "Barış",
         "Tolga", "Kaan", "Mert", "Berk", "Oğuz", "Serkan", "Volkan", "Gökhan", "Nazlı", "Derya",
         "Pınar", "Tuğba", "Gamze", "Sinem", "Duygu", "İrem", "Melis", "Damla", "Ebru", "Aslı",
         "Utku", "Sarp", "Ozan", "Efe", "Arda", "Batuhan", "Hande", "Ceren", "Buse", "Yağmur",
         "Kübra", "Rabia", "Sena", "Doruk", "Alp", "Umut", "Taylan", "Eren", "Tuna", "Ilgın")
LAST = ("Yıldız", "Aydın", "Arslan", "Doğan", "Kılıç", "Aslan", "Çetin", "Kara", "Koç", "Kurt",
        "Özdemir", "Polat", "Şimşek", "Güneş", "Aksoy", "Bulut", "Taş", "Ateş", "Keskin", "Uçar",
        "Tekin", "Korkmaz", "Özkan", "Yavuz", "Turan", "Acar", "Sarı", "Çakır", "Erdem", "Oral",
        "Başaran", "Karaca", "Duman", "Ekinci", "Tuncer", "Akın", "Bozkurt", "Coşkun")
GROUPS = ("Ofis Ekibi", "Kuzenler", "Basket Takımı", "Lise Kankaları", "Cuma Kahvaltısı",
          "Yoga Grubu", "Ev Arkadaşları", "Kampüs", "Proje Ekibi", "Hafta Sonu Kafilesi", "Aile",
          "Kızlar", "Doğum Günü Organizasyonu", "Futbol Ekibi", "Komşular", "Tez Grubu",
          "Bisiklet Grubu", "Yazılım Ekibi", "Kitap Kulübü", "Gezi Ekibi")
HANDLES = ("gurmeali", "yemekcikiz", "lezzetavcisi", "istanbulyiyor", "tabakdolu", "acikgozler",
           "sokaklezzeti", "doymazbey", "kahvekolik", "tatlikriz", "mezeci", "ocakbasici",
           "kahvaltisever", "porsiyonpolisi", "fiyatperformans", "gececi_yemek")
CONCEPT_FIRST = ("Liman", "Köşe", "Sahil", "Çınaraltı", "Tarihi", "Meşhur", "Usta", "Dede",
                 "Yeşil", "Ateş", "Sakin", "Avlu", "Bahçe", "Kuzey", "Mavi", "Kırmızı", "Bakır",
                 "Odun", "Taş", "Asma", "Fener", "Pera", "Çarşı", "Doğa", "Lale", "Nar", "Zeytin",
                 "Defne", "Kekik", "Fesleğen", "Mısır", "Ada", "Vapur", "Martı")
KIND_NAMES = {
    "Döner": ("Döner", "Dönercisi", "Döner Evi", "Dürüm Durağı"),
    "Kebap": ("Kebap", "Ocakbaşı", "Kebap Salonu", "Kebapçısı"),
    "Pide": ("Pide Salonu", "Pidecisi", "Lahmacun Fırını", "Fırın"),
    "Ev Yemekleri": ("Lokantası", "Esnaf Lokantası", "Sofrası", "Mutfağı"),
    "Kahvaltı": ("Kahvaltı Evi", "Kahvaltı Bahçesi", "Serpme Kahvaltı", "Sabah Sofrası"),
    "Mantı": ("Mantı Evi", "Mantıcısı", "Mantı Atölyesi"),
    "Balık": ("Balıkçısı", "Balık Evi", "Balık Restoran"),
    "Meyhane": ("Meyhanesi", "Meyhane", "Rakı Sofrası"),
    "Burger": ("Burger", "Burger Atölyesi", "Burger Garajı"),
    "Pizza": ("Pizza", "Pizzeria", "Pizza Fırını"),
    "İtalyan": ("Trattoria", "Bistro", "Makarna Evi"),
    "Vegan": ("Vegan Mutfak", "Yeşil Tabak", "Bitki Mutfağı"),
    "Tatlı": ("Tatlıcısı", "Baklava Evi", "Künefe Salonu"),
    "Kahve": ("Kahve", "Kahve Durağı", "Kafe", "Coffee Lab"),
    "Çorba": ("Çorbacısı", "Çorba Evi"),
    "Tantuni": ("Tantuni", "Tantuni Köşesi"),
    "Köfte": ("Köftecisi", "Köfte Evi"),
    "Kokoreç": ("Kokoreççisi", "Kokoreç Durağı"),
    "Uzak Doğu": ("Sushi Bar", "Noodle House", "Asya Mutfağı"),
    "Çiğ Köfte": ("Çiğ Köftecisi", "Çiğ Köfte Durağı"),
    "Fırın": ("Fırını", "Börekçisi", "Pastanesi"),
    "Waffle": ("Waffle", "Waffle Evi"),
}
POST_TEXTS = (
    "{dish} efsaneydi", "{dish} biraz tuzluydu ama porsiyon büyük", "{dish} için bile gidilir",
    "{dish} her zamanki gibi", "Fiyatına göre {dish} gayet iyi", "{dish} soğuk geldi, servis yavaş",
    "Mekan küçük ama {dish} çok lezzetli", "{dish} tam kıvamındaydı", "Manzara güzel, {dish} idare eder",
    "{dish} beklediğimden iyi çıktı", "Kalabalıktı ama {dish} değdi", "{dish} pahalı ama kaliteli",
    "{dish} yağlıydı, bir daha almam", "Çalışanlar çok güler yüzlü, {dish} de güzel",
    "{dish} ve çay ikramı süperdi", "{dish} porsiyonu küçük kaldı",
)
#: (title, body, cuisines it suits or None for any, minimum dish price)
CAMPAIGNS = (
    ("Öğle menüsü", "{dish} + ayran {price} TL, 12:00–15:00 arası", None, 150),
    ("Öğrenci indirimi", "öğrenci kartına %15 indirim", None, 0),
    ("Hafta içi akşam", "{dish} {price} TL, 18:00–21:00 arası", None, 150),
    ("İkinci tatlı yarı fiyatına", "tatlı siparişlerinde ikincisi %50 indirimli",
     ("Tatlı", "Waffle", "Kahve", "Fırın"), 0),
    ("Kahve + tatlı", "{dish} ile filtre kahve {price} TL", ("Kahve", "Tatlı", "Waffle"), 100),
    ("Hafta sonu kahvaltı", "{dish} {price} TL, cumartesi ve pazar", ("Kahvaltı",), 150),
    ("2 al 1 öde", "{dish} siparişlerinde üçüncüsü bizden", None, 60),
)

#: Entities the sample world (TUI, contract samples, held-out suite) uses.
SAMPLE_PEOPLE = ("Emre Yılmaz", "Elif Şahin", "Can Öztürk", "Zeynep Kaya", "Ayşe Demir",
                 "Deniz Aktaş", "Selin Erkan", "Burak Çelik", "Kerem")
SAMPLE_GROUPS = ("Akşam Yemeği Ekibi", "İş Çıkışı", "Kampçılar")
SAMPLE_DISTRICTS = ("Kadıköy", "Moda", "Cihangir", "Cumhuriyet")
SAMPLE_DISHES = ("Ali Nazik", "Hünkar Beğendi", "Kuzu Tandır", "Mıhlama", "Islama Köfte",
                 "Hamsili Pilav", "Kumru", "Boyoz")


def held_out() -> tuple[str, ...]:
    """Folded words a random world must never produce (the sample world's)."""
    words = set()
    for name in SAMPLE_PEOPLE:
        words.add(fold(name.split()[0]))
    for name in SAMPLE_GROUPS + SAMPLE_DISTRICTS + SAMPLE_DISHES:
        words.add(fold(name))
    for r in _SAMPLE_RESTAURANTS:
        words.add(fold(r[0]))
    return tuple(sorted(words))


# --------------------------------------------------------------------------
# Random worlds (training)
# --------------------------------------------------------------------------
def _band(menu: tuple[Dish, ...]) -> str:
    mains = sorted(d.price for d in menu if d.price > 100) or [d.price for d in menu]
    median = mains[len(mains) // 2]
    for limit, band in PRICE_BAND:
        if median < limit:
            return band
    return "pahalı"


def _phone(rng: random.Random, city: str) -> str:
    area = {"İstanbul": rng.choice(("0216", "0212")), "Ankara": "0312", "İzmir": "0232"}[city]
    return f"{area} {rng.randint(200, 699)} {rng.randint(10, 99)} {rng.randint(10, 99)}"


def _restaurant_name(rng: random.Random, cuisine: str, district: str, area: str,
                     used: set[str]) -> str:
    kinds = KIND_NAMES[cuisine]
    for _ in range(30):
        style = rng.random()
        kind = rng.choice(kinds)
        if style < 0.3:
            name = f"{rng.choice(FIRST)} Usta {kind}" if rng.random() < 0.4 else \
                f"{rng.choice(FIRST)} {kind}"
        elif style < 0.55:
            place = area.split()[0] if rng.random() < 0.5 else district
            name = f"{place} {kind}"
        elif style < 0.85:
            name = f"{rng.choice(CONCEPT_FIRST)} {kind}"
        else:
            name = f"{rng.choice(LAST)} {kind}"
        if name not in used and not any(h in fold(name) for h in _BANNED):
            used.add(name)
            return name
    name = f"{rng.choice(CONCEPT_FIRST)} {rng.choice(LAST)} {kinds[0]}"
    used.add(name)
    return name


def _menu(rng: random.Random, cuisine: str, scale: float) -> tuple[Dish, ...]:
    specs = list(CUISINES[cuisine])
    extra_from = PAIRS.get(cuisine, ())
    for other in extra_from:
        if other in CUISINES and rng.random() < 0.4:
            specs += rng.sample(CUISINES[other], k=min(2, len(CUISINES[other])))
    keep = max(4, int(len(specs) * rng.uniform(0.6, 1.0)))
    chosen = rng.sample(specs, k=min(keep, len(specs)))
    seen, out = set(), []
    for spec in chosen:
        d = dish(spec, scale * rng.uniform(0.9, 1.12))
        if d.name not in seen:
            seen.add(d.name)
            out.append(d)
    return tuple(out)


def _campaign(rng: random.Random, menu: tuple[Dish, ...], now: datetime,
              cuisine: str = "") -> str:
    options = [c for c in CAMPAIGNS if c[2] is None or cuisine in c[2]]
    for _ in range(10):
        title, body, _, floor = rng.choice(options)
        fitting = [d for d in menu if d.price >= floor]
        if fitting:
            break
    else:
        title, body, floor, fitting = "Öğrenci indirimi", "öğrenci kartına %15 indirim", 0, list(menu)
    d = rng.choice(fitting)
    price = int(round(d.price * rng.uniform(0.7, 0.9) / 5.0) * 5)
    end = (now + timedelta(days=rng.randint(3, 240))).date().isoformat()
    return f"{title} — {body.format(dish=d.name, price=price)} — son gün {end}"


def random_world(rng: random.Random, now: datetime | None = None, memory_on: bool = True,
                 n_restaurants: int = 34) -> World:
    """A fresh neighbourhood: restaurants, the user's friends, history and tastes."""
    if now is None:
        start = datetime(2026, 9, 1)
        now = start + timedelta(days=rng.randint(0, 200), hours=rng.choice(
            (8, 9, 10, 11, 12, 12, 13, 13, 14, 15, 16, 17, 18, 19, 19, 20, 20, 21, 21, 22, 23, 0, 1)),
            minutes=rng.choice((0, 5, 10, 15, 20, 30, 40, 45, 50)))
    city = rng.choices(("İstanbul", "Ankara", "İzmir"), weights=(80, 10, 10))[0]
    districts = [d for d, (c, _, _) in DISTRICTS.items() if c == city
                 and fold(d) not in _BANNED]
    home = rng.choice(districts)
    _, home_pos, areas = DISTRICTS[home]
    home_area = rng.choice(areas)
    user_pos = (home_pos[0] + rng.uniform(-0.4, 0.4), home_pos[1] + rng.uniform(-0.4, 0.4))

    places: dict[str, tuple[str, str, tuple[float, float]]] = {}
    for d in districts:
        c, pos, d_areas = DISTRICTS[d]
        places[d] = (d, c, pos)
        for i, a in enumerate(d_areas):
            places[f"{a}, {d}"] = (d, c, (pos[0] + 0.5 * math.cos(i * 2.1),
                                          pos[1] + 0.5 * math.sin(i * 2.1)))
    ambiguous: dict[str, list[str]] = {}
    for name, homes in AMBIGUOUS.items():
        if fold(name) in _BANNED:
            continue
        labels = []
        for d in homes:
            if d in DISTRICTS and DISTRICTS[d][0] == city:
                pos = DISTRICTS[d][1]
                label = f"{name}, {d}"
                places[label] = (d, city, (pos[0] + rng.uniform(-0.6, 0.6),
                                           pos[1] + rng.uniform(-0.6, 0.6)))
                labels.append(label)
        if len(labels) >= 2:
            ambiguous[name] = labels

    scale = rng.uniform(0.85, 1.2)
    used: set[str] = set()
    restaurants: list[Restaurant] = []
    near = [d for d in districts if math.dist(DISTRICTS[d][1], home_pos) < 9] or [home]
    for i in range(n_restaurants):
        if i < n_restaurants * 0.55:
            district = home
        else:
            district = rng.choice(near + [rng.choice(districts)])
        c, pos, d_areas = DISTRICTS[district]
        area = rng.choice(d_areas)
        cuisine = rng.choice(list(CUISINES))
        menu = _menu(rng, cuisine, scale)
        tags = (cuisine,) + ((rng.choice(PAIRS[cuisine]),) if cuisine in PAIRS else ())
        hours = HOURS.get(cuisine, rng.choice(((11, 23), (11, 22), (12, 24), (10, 22), (12, 25))))
        r = Restaurant(
            name=_restaurant_name(rng, cuisine, district, area, used), district=district,
            area=area, city=c,
            pos=(pos[0] + rng.uniform(-1.1, 1.1), pos[1] + rng.uniform(-1.1, 1.1)),
            price=_band(menu), tags=tags, menu=menu, hours=hours,
            closed_day=rng.choice((None, None, None, None, 0, 6)),
            phone=_phone(rng, c) if rng.random() < 0.6 else "",
            campaigns=tuple(_campaign(rng, menu, now, cuisine) for _ in range(
                rng.choices((0, 1, 2), weights=(60, 32, 8))[0])))
        restaurants.append(r)

    people = rng.sample([f"{f} {s}" for f in FIRST for s in LAST], k=rng.randint(5, 9))
    friends = [p for p in people if fold(p.split()[0]) not in _BANNED]
    groups = {g: rng.sample(friends, k=min(len(friends), rng.randint(2, 4)))
              for g in rng.sample(GROUPS, k=rng.randint(1, 3))}
    world = World(now=now, city=city, home=home, home_area=home_area, user_pos=user_pos,
                  restaurants=restaurants, friends=friends, groups=groups, places=places,
                  ambiguous=ambiguous, memory_on=memory_on)
    _history(rng, world)
    return world


def _history(rng: random.Random, world: World) -> None:
    """Tastes, visits, saves, shares and posts consistent with the world."""
    now = world.now
    world.cuisines_liked = rng.sample(sorted(CUISINES), k=rng.randint(2, 4))
    world.price_pref = rng.choice(("ucuz", "orta", "orta", "pahalı"))
    world.diet = rng.sample(sorted(DIETS), k=rng.choices((0, 1, 2), weights=(45, 40, 15))[0])
    if "Vegan" in world.diet and "Vejetaryen" in world.diet:
        world.diet.remove("Vejetaryen")
    rs = world.restaurants

    def past(days: int) -> date:
        return (now - timedelta(days=rng.randint(1, days))).date()

    if world.memory_on or rng.random() < 0.3:
        for _ in range(rng.choices((0, 1, 2, 3, 4, 6, 9), weights=(10, 15, 20, 20, 15, 12, 8))[0]):
            r = rng.choice(rs)
            world.visits.append((past(60), r.name, r.main,
                                 rng.choice(("gönderisinden", "gönderisinden", "söylediğin"))))
        for _ in range(rng.choices((0, 1, 2, 3, 5), weights=(25, 30, 20, 15, 10))[0]):
            r = rng.choice(rs)
            world.recommendations.append((past(45), r.name, r.main))
    for r in rng.sample(rs, k=rng.randint(0, 6)):
        world.saved_restaurants.append((r.name, past(120)))
    for _ in range(rng.randint(0, 5)):
        r = rng.choice(rs)
        d = rng.choice(r.menu)
        world.saved_dishes.append((d.name, r.name, d.price))
    groups = list(world.groups)
    for _ in range(rng.randint(0, 8)):
        r = rng.choice(rs)
        kind = rng.choice(("restaurant", "restaurant", "menu", "dish"))
        item = r.name if kind != "dish" else f"{rng.choice(r.menu).name} ({r.name})"
        if rng.random() < 0.5:
            sender, to = "sen", (rng.choice(world.friends) if rng.random() < 0.7 or not groups
                                 else f"{rng.choice(groups)} grubu")
        else:
            sender = rng.choice(world.friends)
            to = "sen" if rng.random() < 0.7 or not groups else f"{rng.choice(groups)} grubu"
        world.shared.append(Shared(past(50), sender, to, kind, item, r.name))
    for _ in range(rng.randint(3, 14)):
        r = rng.choice(rs)
        author = rng.choice(world.friends + ["sen"] + ["@" + h for h in HANDLES])
        handle = author if author.startswith("@") else (
            "@" + fold(author).replace(" ", "") if author != "sen" else "sen")
        text = rng.choice(POST_TEXTS).format(dish=rng.choice(r.menu).name)
        world.posts.append(Post(past(40), author if not author.startswith("@") else author,
                                handle, r.name, tr_cap(text)))


# --------------------------------------------------------------------------
# The sample world (TUI and the held-out suite): the contract's own data
# --------------------------------------------------------------------------
#: name, district, area, (x, y), tags, menu specs, hours, closed_day, phone, campaigns
_SAMPLE_RESTAURANTS = (
    ("Kadıköy İskender Evi", "Kadıköy", "Moda Caddesi", (0.1, -0.3), ("Döner", "Kebap"),
     ("İskender (1,5 porsiyon)|420|m", "Tereyağlı Et Döner|340|m", "Adana Kebap|360|am",
      "Kaşarlı Pide|210|v", "Künefe|160|v", "Ali Nazik|430|m"), (11, 23), None, "", ()),
    ("Dönerci Hasan Usta", "Kadıköy", "Çarşı", (0.3, 0.2), ("Döner", "Dürüm"),
     ("İskender|310|m", "Et Döner Dürüm|230|m", "Tavuk Döner Dürüm|170|m", "Ayran|40|v",
      "Patates Kızartması|85|V"), (10, 24), None, "0216 345 12 34",
     ("Öğle menüsü — Et döner ekmek arası + ayran 189 TL, 12:00–15:00 arası — son gün 2027-06-30",)),
    ("Bereket Döner", "Kadıköy", "Söğütlüçeşme", (0.5, 0.3), ("Döner", "Fast Food"),
     ("Et Döner Dürüm|210|m", "Tavuk Döner Dürüm|160|m", "Döner Porsiyon|290|m",
      "Ayran|35|v"), (9, 26), None, "", ()),
    ("Beşiktaş Dürüm Dünyası", "Beşiktaş", "Abbasağa", (-3.5, 4.9), ("Döner", "Dürüm"),
     ("Et Döner Dürüm|220|m", "Tavuk Döner Dürüm|170|m", "Kumru|190|m"), (11, 26), None, "", ()),
    ("Mersin Tantuni", "Kadıköy", "Yeldeğirmeni", (0.2, 0.7), ("Tantuni", "Dürüm"),
     ("Tantuni Dürüm|230|am", "Yarım Ekmek Tantuni|250|am", "Şalgam|45|aV", "Ayran|40|v"),
     (11, 25), 0, "", ()),
    ("Moda Mantı Atölyesi", "Kadıköy", "Moda Caddesi", (-0.3, -0.8), ("Mantı", "Ev Yemekleri"),
     ("Kayseri Mantısı|260|m", "Fırın Mantı|290|m", "Vegan Mantı|270|V", "Su Böreği|180|v",
      "Hünkar Beğendi|390|m"), (11, 22), 0, "0216 418 22 10", ()),
    ("Moda Vegan Mutfak", "Kadıköy", "Moda Caddesi", (-0.2, -0.9), ("Vegan", "Vejetaryen"),
     ("Nohut Köftesi Tabağı|290|V", "Falafel Dürüm|240|V", "Kinoa Salatası|270|V",
      "Vegan Brownie|160|V", "Fıstıklı Enerji Topu|90|Vf"), (10, 22), None, "", ()),
    ("Cihangir Bistro", "Cihangir", "Akarsu Yokuşu", (-5, 5), ("İtalyan", "Bistro"),
     ("Trüflü Makarna|480|v", "Lazanya|420|m", "Mantarlı Risotto|440|v", "Tiramisu|230|v"),
     (12, 24), None, "0212 249 33 21", ("Öğle menüsü — Makarna + salata 390 TL, 12:00–15:00 arası "
                                        "— son gün 2026-12-31",)),
    ("Rıhtım Balıkçısı", "Kadıköy", "Rıhtım", (-0.4, 0.6), ("Balık", "Meyhane"),
     ("Levrek Izgara|640|s", "Kalamar Tava|430|s", "Hamsi Tava|330|s", "Balık Ekmek|230|s",
      "Hamsili Pilav|360|s", "Roka Salata|120|V"), (12, 24), None, "0216 336 40 50", ()),
    ("Güneşlibahçe Kebap", "Kadıköy", "Çarşı", (0.15, 0.1), ("Kebap", "Ocakbaşı"),
     ("Adana Kebap|380|am", "Urfa Kebap|370|m", "Fıstıklı Katmer|280|vf", "Ali Nazik|440|m",
      "Çoban Salata|90|V"), (11, 24), None, "0216 337 11 22",
     ("Hafta içi akşam — Adana Kebap 320 TL, 18:00–21:00 arası — son gün 2026-11-30",)),
    ("Lahmacun Durağı", "Kadıköy", "Bahariye", (0.4, -0.4), ("Pide", "Lahmacun"),
     ("Lahmacun|110|am", "Kıymalı Pide|240|m", "Kaşarlı Pide|200|v", "Ayran|40|v"),
     (11, 23), None, "", ()),
    ("Moda Kahve Durağı", "Kadıköy", "Moda Caddesi", (-0.1, -0.6), ("Kahve", "Kafe"),
     ("Filtre Kahve|120|V", "Latte|150|v", "Cheesecake|210|v", "Fıstıklı Latte|180|vf",
      "Kruvasan|130|v"), (8, 23), None, "", ("Kahve + tatlı — Cheesecake ile filtre kahve 280 TL "
                                             "— son gün 2026-11-15",)),
    ("Yeldeğirmeni Kahvaltı Evi", "Kadıköy", "Yeldeğirmeni", (0.3, 0.9), ("Kahvaltı", "Kafe"),
     ("Serpme Kahvaltı (2 kişilik)|1150|v", "Menemen|220|v", "Mıhlama|260|v",
      "Sucuklu Yumurta|240|m", "Çay|40|V"), (8, 16), None, "0216 330 90 90", ()),
    ("Caferağa Burger", "Kadıköy", "Caferağa", (-0.2, 0.1), ("Burger", "Fast Food"),
     ("Klasik Burger|350|m", "Cheeseburger|380|m", "Vegan Burger|360|V", "Patates|110|V",
      "Fıstık Ezmeli Burger|420|mf"), (12, 25), None, "", ()),
    ("Söğütlüçeşme Köftecisi", "Kadıköy", "Söğütlüçeşme", (0.6, 0.5), ("Köfte", "Izgara"),
     ("Izgara Köfte|320|m", "Islama Köfte|280|m", "Piyaz|110|V", "İrmik Helvası|120|v"),
     (11, 22), 6, "", ()),
    ("Fenerbahçe Tatlıcısı", "Kadıköy", "Bahariye", (0.5, -1.2), ("Tatlı", "Baklava"),
     ("Fıstıklı Baklava|390|vf", "Cevizli Baklava|340|vc", "Künefe|180|v", "Kazandibi|150|v",
      "Sütlaç|130|v"), (10, 24), None, "", ("İkinci tatlı yarı fiyatına — tatlı siparişlerinde "
                                            "ikincisi %50 indirimli — son gün 2026-11-20",)),
    ("Cumhuriyet Ocakbaşı", "Şişli", "Cumhuriyet", (-6.2, 8.8), ("Kebap", "Ocakbaşı"),
     ("Adana Kebap|370|am", "Kuzu Tandır|520|m", "Çoban Salata|90|V"), (12, 24), None, "", ()),
    ("Beylikdüzü Cumhuriyet Pide", "Beylikdüzü", "Cumhuriyet", (-35, -2.2), ("Pide", "Lahmacun"),
     ("Kıymalı Pide|220|m", "Lahmacun|100|am"), (11, 23), None, "", ()),
    ("Bebek Sahil Balık", "Bebek", "Sahil", (-1, 11), ("Balık", "Deniz Ürünleri"),
     ("Levrek Izgara|750|s", "Karides Güveç|560|s", "Midye Tava|320|s"), (12, 24), None,
     "0212 263 44 55", ()),
)


def sample_world(now: datetime | None = None, memory_on: bool = True) -> World:
    """The app's own sample neighbourhood (Kadıköy, Thursday 29 Oct 2026, 20:00)."""
    now = now or datetime(2026, 10, 29, 20, 0)
    places: dict[str, tuple[str, str, tuple[float, float]]] = {}
    for d, (c, pos, areas) in DISTRICTS.items():
        if c != "İstanbul":
            continue
        places[d] = (d, c, pos)
        for i, a in enumerate(areas):
            places[f"{a}, {d}"] = (d, c, (pos[0] + 0.5 * math.cos(i * 2.1),
                                          pos[1] + 0.5 * math.sin(i * 2.1)))
    places["Moda"] = ("Kadıköy", "İstanbul", (-0.3, -0.8))
    ambiguous = {"Cumhuriyet": ["Cumhuriyet, Şişli", "Cumhuriyet, Beylikdüzü"]}
    places["Cumhuriyet, Şişli"] = ("Şişli", "İstanbul", (-6.2, 8.8))
    places["Cumhuriyet, Beylikdüzü"] = ("Beylikdüzü", "İstanbul", (-35, -2.2))
    restaurants = [Restaurant(name=n, district=d, area=a, city="İstanbul", pos=pos, price="",
                              tags=tags, menu=tuple(dish(s) for s in menu), hours=hours,
                              closed_day=closed, phone=phone, campaigns=camp)
                   for n, d, a, pos, tags, menu, hours, closed, phone, camp in _SAMPLE_RESTAURANTS]
    for r in restaurants:
        r.price = _band(r.menu)
    friends = [p for p in SAMPLE_PEOPLE if " " in p]
    world = World(now=now, city="İstanbul", home="Kadıköy", home_area="Moda Caddesi",
                  user_pos=(0, 0), restaurants=restaurants, friends=friends,
                  groups={"Akşam Yemeği Ekibi": ["Emre Yılmaz", "Can Öztürk", "Zeynep Kaya"],
                          "İş Çıkışı": ["Selin Erkan", "Burak Çelik"],
                          "Kampçılar": ["Deniz Aktaş", "Elif Şahin"]},
                  places=places, ambiguous=ambiguous, memory_on=memory_on)
    d = date.fromisoformat
    world.cuisines_liked = ["Kebap", "Ev Yemekleri", "Kahvaltı"]
    world.price_pref = "orta"
    world.diet = ["Fıstık alerjisi", "Acıyı az sever"]
    world.visits = [(d("2026-10-26"), "Mersin Tantuni", "Tantuni", "gönderisinden"),
                    (d("2026-10-19"), "Moda Mantı Atölyesi", "Mantı", "gönderisinden")]
    world.recommendations = [(d("2026-10-22"), "Moda Vegan Mutfak", "Vegan")]
    world.saved_restaurants = [("Cihangir Bistro", d("2026-09-19")),
                               ("Rıhtım Balıkçısı", d("2026-10-04")),
                               ("Moda Vegan Mutfak", d("2026-10-21"))]
    world.saved_dishes = [("Trüflü Makarna", "Cihangir Bistro", 480),
                          ("Kayseri Mantısı", "Moda Mantı Atölyesi", 260)]
    world.shared = [
        Shared(d("2026-10-24"), "Can Öztürk", "Akşam Yemeği Ekibi grubu", "restaurant",
               "Rıhtım Balıkçısı", "Rıhtım Balıkçısı"),
        Shared(d("2026-10-20"), "Emre Yılmaz", "sen", "dish", "Adana Kebap (Güneşlibahçe Kebap)",
               "Güneşlibahçe Kebap"),
        Shared(d("2026-10-15"), "sen", "Ayşe Demir", "restaurant", "Moda Vegan Mutfak",
               "Moda Vegan Mutfak"),
        Shared(d("2026-09-29"), "sen", "Zeynep Kaya", "menu", "Cihangir Bistro", "Cihangir Bistro"),
    ]
    world.posts = [
        Post(d("2026-10-27"), "Emre Yılmaz", "@emreyilmaz", "Lahmacun Durağı",
             "Lahmacun her zamanki gibi"),
        Post(d("2026-10-25"), "Elif Şahin", "@elifsahin", "Moda Vegan Mutfak",
             "Nohut köftesi tabağı doyurucu, brownie de güzel"),
        Post(d("2026-10-23"), "Emre Yılmaz", "@emreyilmaz", "Güneşlibahçe Kebap",
             "Adana'sı efsane, acısı tam kıvamında"),
        Post(d("2026-10-17"), "Can Öztürk", "@canozturk", "Rıhtım Balıkçısı",
             "Kalamar biraz yağlıydı ama manzara çok güzel"),
        Post(d("2026-10-14"), "Zeynep Kaya", "@zeynepkaya", "Güneşlibahçe Kebap",
             "Katmer için bile gidilir"),
        Post(d("2026-10-09"), "sen", "sen", "Güneşlibahçe Kebap", "Adana tam kıvamında"),
        Post(d("2026-10-21"), "Deniz Aktaş", "@denizaktas", "Moda Mantı Atölyesi",
             "Mantı ev yapımı gibi, yoğurdu bol"),
        Post(d("2026-10-12"), "@gurmeali", "@gurmeali", "Kadıköy İskender Evi",
             "İskender tereyağı bol, porsiyon doyurucu"),
    ]
    return world


_BANNED: tuple[str, ...] = ()


def _init_banned() -> None:
    global _BANNED
    _BANNED = held_out()


_init_banned()
