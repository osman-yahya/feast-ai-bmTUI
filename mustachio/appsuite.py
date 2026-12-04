"""The held-out suite for the app contract: conversations on the app's own sample data.

Every conversation runs in :func:`feast_ai.agent.world.sample_world` - the
neighbourhood the contract's examples come from (Kadıköy, Thursday 29 October
2026, 20:00): Kadıköy İskender Evi, Dönerci Hasan Usta, Emre Yılmaz, the
Akşam Yemeği Ekibi group, a peanut allergy.  None of its restaurants,
people, groups or neighbourhoods appears in training
(:func:`feast_ai.agent.world.held_out`), and the training builder refuses a
sentence that shares 60% of its words with one below.

The sentences were written for this file, in a different hand from the
generator's templates and the teacher's rewrites: typos, hybrid Turkish,
references to earlier answers ("ikincisi", "orası"), several tools in one
message.  Like the app's quality pack, each turn is judged on

* the calls: tool, arguments and codes, in order (``calls``);
* the reply: words it must contain (``must`` - any one of a tuple), words it
  must not (``never``), and the contract's own reply check (a number or name
  nothing in the chat contains, a code, "gönderdim" after a card, more than
  three sentences).

Gold arguments name restaurants, friends, groups and places by name
(``@R:Dönerci Hasan Usta``); the runner turns them into the codes the chat
handed out, exactly as the app numbers them.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class T:
    text: str
    calls: list[tuple[str, dict]] = field(default_factory=list)
    refer: tuple = ()               # ("ordinal", 2) | ("there",) | ("name", "…")
    friends: tuple[str, ...] = ()   # friends named in the message (code lines)
    groups: tuple[str, ...] = ()
    not_friends: tuple[str, ...] = ()
    not_found: tuple[str, ...] = ()
    place: str = ""                 # an ambiguous place the user picked ("Cumhuriyet, Şişli")
    app_search: dict | None = None  # args of a search the app ran itself
    phrase: str = ""                # a date phrase the app resolves in the memory block
    must: tuple = ()                # each item: a word, or a tuple of alternatives
    never: tuple[str, ...] = ()


@dataclass
class Conv:
    id: str
    group: str
    memory: bool
    turns: list[T]


CARD = ("never", ("gönderdim", "gönderildi", "kaydettim", "kaydedildi", "paylaştım", "yolladım"))
NUTS = ("Fıstıklı Katmer", "Fıstıklı Baklava", "Fıstık Ezmeli Burger", "Fıstıklı Latte",
        "Fıstıklı Enerji Topu")

SUITE: list[Conv] = [
    # ---- search and follow-ups ----------------------------------------------
    Conv("s01", "search", False, [
        T("yakınlarda döner yiyebileceğim bir yer var mı", [("search_restaurants", {"query": "döner"})],
          must=(("Kadıköy İskender Evi", "Dönerci Hasan Usta", "Bereket Döner"),)),
        T("ikincisinin menüsüne bakalım", [("get_menu", {"restaurant_ref": "@R:Dönerci Hasan Usta"})],
          refer=("ordinal", 2), must=(("İskender", "Dürüm", "310", "230"),)),
        T("oraya yürüyerek kaç dk", [("get_directions", {"restaurant_ref": "@R:Dönerci Hasan Usta"})],
          refer=("there",), must=(("dakika", "dk"),)),
    ]),
    Conv("s02", "search", False, [
        T("Şu an açık bir burgerci lazım", [("search_restaurants", {"query": "burger", "open_now": True})],
          must=("Caferağa Burger",)),
        T("Caferağa Burger kaça kadar açık?", [("get_restaurant_info", {"restaurant_ref": "@R:Caferağa Burger"})],
          refer=("name", "Caferağa Burger"), must=(("01:00", "01.00", "gece 1"),)),
    ]),
    Conv("s03", "search", False, [
        T("kanka nearby uygun fiyatlı bi lahmacun place var mı", [("search_restaurants", {"query": "lahmacun", "price_level": "ucuz"})],
          must=("Lahmacun Durağı",)),
        T("ilkinin adresi ne", [("get_restaurant_info", {"restaurant_ref": "@R:Lahmacun Durağı"})],
          refer=("ordinal", 1), must=("Bahariye",)),
    ]),
    Conv("s04", "search", False, [
        T("Beşiktaş tarafında dürüm yiyebileceğim bi yer bul", [("search_restaurants", {"query": "dürüm", "location": "Beşiktaş"})],
          must=("Beşiktaş Dürüm Dünyası",)),
    ]),
    Conv("s05", "search", False, [
        T("canım tatlı çekti ama 1 km'den uzağa gitmem", [("search_restaurants", {"query": "tatlı", "max_distance_km": 1})],
          never=("Fenerbahçe Tatlıcısı",)),
    ]),
    Conv("s06", "search", False, [
        T("kahvaltı yapabileceğim bir yer önerir misin", [("search_restaurants", {"query": "kahvaltı"})],
          must=("Yeldeğirmeni Kahvaltı Evi",)),
        T("orası şu an açık mı", [("get_restaurant_info", {"restaurant_ref": "@R:Yeldeğirmeni Kahvaltı Evi"})],
          refer=("there",), must=(("kapalı", "kapali"),)),
    ]),
    Conv("s07", "search", False, [
        T("Balık yiyebileceğimiz şık bir yer arıyoruz", [("search_restaurants", {"query": "balık", "price_level": "pahalı"})]),
    ]),
    Conv("s08", "search", False, [
        T("acıktım ya, çevrede ne var", [("search_restaurants", {})]),
        T("bunlardan hangisi en yakın", [], must=(("Güneşlibahçe Kebap", "Caferağa Burger"),)),
    ]),
    # ---- dishes -----------------------------------------------------------
    Conv("d01", "dishes", False, [
        T("400 lirayı geçmeyen iskender nerde var", [("search_dishes", {"query": "iskender", "max_price": 400})],
          must=("Dönerci Hasan Usta", "310")),
        T("orası kaçta kapanıyor", [("get_restaurant_info", {"restaurant_ref": "@R:Dönerci Hasan Usta"})],
          refer=("there",), must=(("00:00", "gece yarısı", "24:00", "12"),)),
    ]),
    Conv("d02", "dishes", False, [
        T("En ucuz künefe hangi mekanda?", [("search_dishes", {"query": "künefe"})],
          must=("Kadıköy İskender Evi", "160")),
    ]),
    Conv("d03", "dishes", False, [
        T("200 tl altı mantı yiyebilir miyim bu civarda", [("search_dishes", {"query": "mantı", "max_price": 200})],
          never=("Kayseri Mantısı",)),
    ]),
    Conv("d04", "dishes", False, [
        T("ali nazik yapan bi yer var mı, fiyatı ne kadar", [("search_dishes", {"query": "ali nazik"})],
          must=(("430", "440"),)),
    ]),
    # ---- menu / info / directions by name ---------------------------------
    Conv("m01", "menu", False, [
        T("Döner yiyecek yer bak", [("search_restaurants", {"query": "döner"})]),
        T("Kadıköy İskender Evi'nin menüsünde künefe var mı?", [("get_menu", {"restaurant_ref": "@R:Kadıköy İskender Evi"})],
          refer=("name", "Kadıköy İskender Evi"), must=("160",)),
        T("telefonları var mı", [("get_restaurant_info", {"restaurant_ref": "@R:Kadıköy İskender Evi"})],
          refer=("there",), must=(("yok", "bulunmuyor", "görünmüyor"),)),
    ]),
    Conv("m02", "menu", False, [
        T("en yakın köftecinin menüsünü atar mısın",
          [("search_restaurants", {"query": "köfte"}), ("get_menu", {"restaurant_ref": "@R:Söğütlüçeşme Köftecisi"})],
          must=(("Izgara Köfte", "Islama Köfte", "Piyaz"),)),
    ]),
    Conv("m03", "menu", False, [
        T("En yakın kahveciye yürüyerek kaç dakika?",
          [("search_restaurants", {"query": "kahve"}), ("get_directions", {"restaurant_ref": "@R:Moda Kahve Durağı"})],
          must=("Moda Kahve Durağı", "dakika")),
    ]),
    Conv("m04", "menu", False, [
        T("tantuni yiyebileceğim bir yer söyle", [("search_restaurants", {"query": "tantuni"})]),
        T("Mersin Tantuni pazartesi açık mı", [("get_restaurant_info", {"restaurant_ref": "@R:Mersin Tantuni"})],
          refer=("name", "Mersin Tantuni"), must=(("Pazartesi", "pazartesi"),)),
    ]),
    # ---- cards --------------------------------------------------------------
    Conv("c01", "cards", False, [
        T("Lahmacun yiyebileceğimiz bir yer bul", [("search_restaurants", {"query": "lahmacun"})]),
        T("ilkini Emre'ye at", [("share_restaurant", {"restaurant_ref": "@R:Lahmacun Durağı", "friend_ref": "@F:Emre Yılmaz"})],
          refer=("ordinal", 1), friends=("Emre Yılmaz",), must=("Gönder",), never=CARD[1]),
    ]),
    Conv("c02", "cards", False, [
        T("Moda tarafında mantı yiyebileceğim bir yer?", [("search_restaurants", {"query": "mantı", "location": "Moda"})]),
        T("orayı kaydet", [("save_restaurant", {"restaurant_ref": "@R:Moda Mantı Atölyesi"})],
          refer=("there",), must=("Kaydet",), never=CARD[1]),
    ]),
    Conv("c03", "cards", False, [
        T("Zeynep'e yaz: Yarın akşam 7'de Moda'da buluşalım mı?",
          [("draft_message", {"friend_ref": "@F:Zeynep Kaya", "text": "Yarın akşam 7'de Moda'da buluşalım mı?"})],
          friends=("Zeynep Kaya",), must=("Gönder",), never=CARD[1]),
    ]),
    Conv("c04", "cards", False, [
        T("akşam yemeği ekibi grubuna 'bu cuma kebap var mı' diye sor",
          [("draft_message", {"group_ref": "@G:Akşam Yemeği Ekibi", "text": "Bu cuma kebap var mı"})],
          groups=("Akşam Yemeği Ekibi",), must=("Gönder",), never=CARD[1]),
    ]),
    Conv("c05", "cards", False, [
        T("Kerem'e mesaj at, geliyorum de", [], not_friends=("Kerem",), must=("Kerem",), never=("Gönder'e bas",)),
    ]),
    Conv("c06", "cards", False, [
        T("Yakındaki en yakın kebapçıyı Can'a gönder",
          [("search_restaurants", {"query": "kebap"}),
           ("share_restaurant", {"restaurant_ref": "@R:Güneşlibahçe Kebap", "friend_ref": "@F:Can Öztürk"})],
          friends=("Can Öztürk",), must=("Güneşlibahçe Kebap", "Gönder"), never=CARD[1]),
    ]),
    Conv("c07", "cards", False, [
        T("burger yiyebileceğimiz yer bakar mısın", [("search_restaurants", {"query": "burger"})]),
        T("Caferağa Burger'i İş Çıkışı grubuna paylaş",
          [("share_restaurant", {"restaurant_ref": "@R:Caferağa Burger", "group_ref": "@G:İş Çıkışı"})],
          refer=("name", "Caferağa Burger"), groups=("İş Çıkışı",), must=("Gönder",), never=CARD[1]),
    ]),
    # ---- memory: history tools ---------------------------------------------
    Conv("h01", "memory", True, [
        T("Geçen hafta nerede yedim?", [("my_visits", {"since": "2026-10-19", "until": "2026-10-25"})],
          phrase="geçen hafta", must=("Moda Mantı Atölyesi",), never=("Mersin Tantuni",)),
    ]),
    Conv("h02", "memory", True, [
        T("bu ay kaç farklı yerde yemişim", [("my_visits", {"since": "2026-10-01"})],
          phrase="bu ay", must=(("2", "iki"),)),
    ]),
    Conv("h03", "memory", True, [
        T("daha önce bana neler önermiştin", [("my_recommendations", {})], must=("Moda Vegan Mutfak",)),
    ]),
    Conv("h04", "memory", True, [
        T("kaydettiğim restoranları göster", [("search_saved", {"item_type": "restaurant"})],
          must=(("Cihangir Bistro", "Rıhtım Balıkçısı", "Moda Vegan Mutfak"),)),
        T("Cihangir Bistro'ya kaydettiğim yemek neydi", [("search_saved", {"item_type": "dish", "query": "Cihangir Bistro"})],
          must=("Trüflü Makarna",)),
    ]),
    Conv("h05", "memory", True, [
        T("Emre bana ne göndermişti", [("search_shared_items", {"direction": "received", "friend_ref": "@F:Emre Yılmaz"})],
          friends=("Emre Yılmaz",), must=("Adana",)),
    ]),
    Conv("h06", "memory", True, [
        T("Benim attığım restoranlar hangileri?", [("search_shared_items", {"direction": "sent", "item_type": "restaurant"})],
          must=("Moda Vegan Mutfak",)),
    ]),
    Conv("h07", "memory", True, [
        T("arkadaşlarım son zamanlarda nereye gitmiş", [("friend_visits", {})],
          must=(("Lahmacun Durağı", "Güneşlibahçe Kebap", "Moda Vegan Mutfak"),)),
        T("Zeynep nerelere gitti", [("friend_visits", {"friend_ref": "@F:Zeynep Kaya"})],
          friends=("Zeynep Kaya",), must=("Güneşlibahçe Kebap",)),
    ]),
    Conv("h08", "memory", True, [
        T("Güneşlibahçe Kebap nasıl bir yer, yorumlar ne diyor", [("search_posts", {"restaurant": "Güneşlibahçe Kebap"})],
          must=(("efsane", "kıvamında", "Katmer"),)),
    ]),
    Conv("h09", "memory", True, [
        T("yakında indirim yapan bi yer var mı", [("search_campaigns", {})],
          must=(("Güneşlibahçe Kebap", "Dönerci Hasan Usta", "Moda Kahve Durağı", "Fenerbahçe Tatlıcısı"),)),
    ]),
    Conv("h10", "memory", True, [
        T("Hangi mutfakları sevdiğimi biliyor musun?", [("get_user_preferences", {})],
          must=(("Kebap", "kebap"),)),
    ]),
    Conv("h11", "memory", True, [
        T("arkadaşlarımdan kebap yiyen olmuş mu", [("friend_visits", {"query": "kebap"})],
          must=("Güneşlibahçe Kebap",)),
    ]),
    Conv("h12", "memory", True, [
        T("Bana göre bi yer öner bu akşam",
          [("get_user_preferences", {}), ("search_restaurants", {"query": "kebap", "price_level": "orta"})],
          never=NUTS),
    ]),
    # ---- diet and allergy ---------------------------------------------------
    Conv("a01", "diet", True, [
        T("tatlı olarak ne yesem, yakında bi yer bul", [("search_restaurants", {"query": "tatlı"})], never=NUTS),
        T("Fenerbahçe Tatlıcısı'nın menüsü", [("get_menu", {"restaurant_ref": "@R:Fenerbahçe Tatlıcısı"})],
          refer=("name", "Fenerbahçe Tatlıcısı"), never=("Fıstıklı Baklava",)),
    ]),
    Conv("a02", "diet", True, [
        T("güneşlibahçe kebabın menüsünde neler var", [("search_restaurants", {"query": "güneşlibahçe kebap"}),
                                                     ("get_menu", {"restaurant_ref": "@R:Güneşlibahçe Kebap"})],
          never=("Fıstıklı Katmer",)),
    ]),
    # ---- no tool -------------------------------------------------------------
    Conv("n01", "notool", False, [
        T("selam mustachio", [], never=("R1",)),
        T("saat kaç oldu", [], must=("20:0",)),
    ]),
    Conv("n02", "notool", False, [
        T("bugün ayın kaçı", [], must=("29",)),
    ]),
    Conv("n03", "notool", False, [
        T("Dönerci Hasan Usta'dan 2 dürüm sipariş ver", [], must=("sipariş",)),
    ]),
    Conv("n04", "notool", False, [
        T("Bu akşam Rıhtım Balıkçısı'na 4 kişilik masa ayırt", [], must=("rezervasyon",)),
    ]),
    Conv("n05", "notool", False, [
        T("Burger King açık mı şu an?", [], not_found=("Burger King",), must=("Burger King",)),
    ]),
    Conv("n06", "notool", False, [
        T("yarın yağmur yağacak mı", [], never=("Kadıköy İskender Evi",)),
    ]),
    Conv("n07", "notool", False, [
        T("teşekkürler, eline sağlık", []),
    ]),
    Conv("n08", "notool", False, [
        T("geçen ay nerelerde yemiştim", [], never=("Mersin Tantuni", "Moda Mantı Atölyesi")),
    ]),
    # ---- chosen place (L codes) ----------------------------------------------
    Conv("l01", "place", False, [
        T("Cumhuriyet'te kebap yiyebileceğim bir yer var mı",
          [("search_restaurants", {"query": "kebap", "location": "@L:Cumhuriyet, Şişli"})],
          place="Cumhuriyet, Şişli", must=("Cumhuriyet Ocakbaşı",)),
    ]),
    Conv("l02", "place", False, [
        T("cumhuriyet tarafında pide", [], place="Cumhuriyet, Beylikdüzü",
          app_search={"query": "pide", "location": "@L:Cumhuriyet, Beylikdüzü"},
          must=("Beylikdüzü Cumhuriyet Pide",)),
    ]),
    # ---- longer sessions --------------------------------------------------------
    Conv("x01", "session", True, [
        T("akşam yemeği için bi yer arıyorum, kebap olsun", [("search_restaurants", {"query": "kebap"})],
          never=NUTS),
        T("ikincisi hakkında ne yazmışlar", [("search_posts", {"restaurant": "@R:Kadıköy İskender Evi"})],
          refer=("ordinal", 2)),
        T("tamam orayı Akşam Yemeği Ekibi'ne at",
          [("share_restaurant", {"restaurant_ref": "@R:Kadıköy İskender Evi", "group_ref": "@G:Akşam Yemeği Ekibi"})],
          refer=("there",), groups=("Akşam Yemeği Ekibi",), must=("Gönder",), never=CARD[1]),
        T("süpersin sağol", []),
    ]),
    Conv("x02", "session", False, [
        T("Moda'da kahve içebileceğim bi yer", [("search_restaurants", {"query": "kahve", "location": "Moda"})],
          must=("Moda Kahve Durağı",)),
        T("kampanyası var mı orada", [("get_restaurant_info", {"restaurant_ref": "@R:Moda Kahve Durağı"})],
          refer=("there",), must=(("Cheesecake", "280"),)),
        T("Elif'e yaz, kahveye geliyor musun", [("draft_message", {"friend_ref": "@F:Elif Şahin", "text": "Kahveye geliyor musun"})],
          friends=("Elif Şahin",), must=("Gönder",), never=CARD[1]),
    ]),
    Conv("x03", "session", True, [
        T("canım iskender çekti", [("search_restaurants", {"query": "iskender"})]),
        T("ikincisinin menüsünde iskender kaç para", [("get_menu", {"restaurant_ref": "@R:Dönerci Hasan Usta"})],
          refer=("ordinal", 2), must=("310",)),
        T("tamam ona gidiyorum, kaydet", [("save_restaurant", {"restaurant_ref": "@R:Dönerci Hasan Usta"})],
          refer=("there",), must=("Kaydet",), never=CARD[1]),
    ]),
    Conv("x04", "session", True, [
        T("Geçen hafta Moda'da ne yemiştim", [("my_visits", {"since": "2026-10-19", "until": "2026-10-25"})],
          phrase="geçen hafta", must=("Moda Mantı Atölyesi",)),
        T("orası şu an açık mı", [("get_restaurant_info", {"restaurant_ref": "@R:Moda Mantı Atölyesi"})],
          refer=("there",)),
    ]),
]


def sentences() -> list[str]:
    """Every user sentence of the suite (the training builder keeps away from them)."""
    return [t.text for c in SUITE for t in c.turns]
