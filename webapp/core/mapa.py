"""Mapa kombinacija: indeksiranje prostora 7/39 i raspored na 2D
(plan_mapa_kombinacija.md, Faza 1).

Pojmovi (fiksni za ceo modul i sve generisane pločice):
  rang    = leksikografski redni broj kombinacije, 0 .. 15.380.936. Jednak je
            indeksu u itertools.combinations(1..39, 7), pa se ceo prostor može
            nabrojati u rastućem rangu bez ijednog poziva formule.
  (x, y)  = ćelija kvadrata 4096x4096 dobijena Hilbertovom krivom reda 12 nad
            rangom; x je kolona, y je red (raste nadole, kao kod pločica).

Kvadrat ima 16.777.216 ćelija, a kombinacija je 15.380.937, pa je poslednjih
oko 8% krive prazno — na mapi je to providna oblast, ne podatak.

Raspored je deterministički i trajan: promena RED_KRIVE ili DIMENZIJE znači
regeneraciju svih pločica.

Modul ne čita bazu i ne računa statistiku. Radi samo nad kombinacijama: indeks,
koordinate, osobine (zbir, raspon, parni, dekade), preklapanje uzastopnih
kombinacija (boja putanje) i dužine skokova po mapi (sekcija „Test").

Izuzetak je sloj `ocena`: to je skor Generatora, koji zavisi od stanja baze.
Modul ga računa samo iz gotovih parametara (`generator.parametri_skora`), pa ni
tu ne dodiruje bazu.
"""

from math import comb

import numpy as np

from . import konfig, razlicitost_teorija as T

MAX_BROJ = konfig.MAX_BROJ
BROJEVA = konfig.BROJEVA_U_KOMBINACIJI
UKUPNO_KOMBINACIJA = comb(MAX_BROJ, BROJEVA)      # 15.380.937 za 7/39

RED_KRIVE = 12                                     # Hilbertova kriva reda 12
DIMENZIJA = 1 << RED_KRIVE                         # 4096 x 4096 ćelija
VELICINA_PLOCICE = 256
MAX_ZOOM = RED_KRIVE - 8                           # 4: na njemu je 1 piksel = 1 kombinacija

# Osobine kojima se boji pozadina mape. `ocena` (skor Generatora) dolazi u
# kasnijoj fazi jer zavisi od stanja baze, ne samo od kombinacije.
OSOBINE = {
    "zbir":   {"opis": "Zbir sedam brojeva", "tip": "sekvencijalna",
               "opseg": (sum(range(1, BROJEVA + 1)),
                         sum(range(MAX_BROJ - BROJEVA + 1, MAX_BROJ + 1)))},
    "raspon": {"opis": "Razlika najvećeg i najmanjeg broja", "tip": "sekvencijalna",
               "opseg": (BROJEVA - 1, MAX_BROJ - 1)},
    "parni":  {"opis": "Koliko je parnih brojeva", "tip": "diskretna",
               "opseg": (0, BROJEVA)},
    "dekade": {"opis": "Koliko dekada kombinacija dodiruje", "tip": "diskretna",
               "opseg": (1, (MAX_BROJ - 1) // 10 + 1)},
    # `ocena` je jedina osobina koja zavisi od baze (skor Generatora). Opseg joj
    # nije unapred poznat nego se meri pri pečenju pločica i piše u meta.json.
    "ocena": {"opis": "Ocena Generatora", "tip": "sekvencijalna",
              "opseg": None, "iz_baze": True},
}

# Osobine koje se računaju samo iz same kombinacije (sve osim `ocena`).
OSOBINE_SAME = [n for n, o in OSOBINE.items() if not o.get("iz_baze")]

# Histogram dužina skokova (sekcija „Test"): koliko kanti i dokle idu. Gornja
# granica je dijagonala kvadrata, jer dalji skok od nje ne postoji.
BROJ_KANTI_SKOKOVA = 24

# Seed kontrolnog (slučajnog) sloja. Fiksan je da bi se ista „lažna istorija"
# uvek iscrtala isto i da bi poređenje sa stvarnim tačkama bilo ponovljivo.
SEED_KONTROLE = 20260905

# Kontrolne tačke skale (viridis). Ovde su, a ne u generatoru pločica, da bi
# legenda u browseru i ispečene boje došle iz istog izvora.
SKALA_BOJA = [
    (68, 1, 84), (72, 40, 120), (62, 74, 137), (49, 104, 142),
    (38, 130, 142), (31, 158, 137), (53, 183, 121), (109, 205, 89),
    (180, 222, 44), (253, 231, 37),
]


def proveri_kombinaciju(komb):
    """Vraća sortiranu n-torku ili diže ValueError ako kombinacija nije ispravna."""
    b = sorted(int(x) for x in komb)
    if len(b) != BROJEVA:
        raise ValueError(f"Kombinacija mora imati {BROJEVA} brojeva, dobijeno {len(b)}.")
    if len(set(b)) != BROJEVA:
        raise ValueError("Brojevi u kombinaciji moraju biti različiti.")
    if b[0] < 1 or b[-1] > MAX_BROJ:
        raise ValueError(f"Brojevi moraju biti u opsegu 1..{MAX_BROJ}.")
    return tuple(b)


# ----------------------------------------------------------------------------
# Rang: kombinacija <-> redni broj u leksikografskom poretku
# ----------------------------------------------------------------------------

def rang(komb):
    """Leksikografski rang kombinacije, 0 .. UKUPNO_KOMBINACIJA-1.

    Za svaku poziciju i sabira koliko kombinacija ima isti prefiks a manji broj
    na toj poziciji; zbir tih blokova (hokej-štap identitet) daje zatvoren oblik
    C(n-p, k-i) - C(n-c+1, k-i), gde je p prethodni broj u kombinaciji.
    """
    b = proveri_kombinaciju(komb)
    r, prethodni = 0, 0
    for i, c in enumerate(b):
        preostalo = BROJEVA - i
        r += comb(MAX_BROJ - prethodni, preostalo) - comb(MAX_BROJ - c + 1, preostalo)
        prethodni = c
    return r


def unrang(r):
    """Kombinacija sa datim leksikografskim rangom (inverz funkcije `rang`)."""
    r = int(r)
    if not 0 <= r < UKUPNO_KOMBINACIJA:
        raise ValueError(f"Rang mora biti u opsegu 0..{UKUPNO_KOMBINACIJA - 1}.")
    b, prethodni = [], 0
    for i in range(BROJEVA):
        preostalo = BROJEVA - i - 1
        c = prethodni + 1
        while True:
            blok = comb(MAX_BROJ - c, preostalo)   # koliko kombinacija ima taj broj na toj poziciji
            if r < blok:
                break
            r -= blok
            c += 1
        b.append(c)
        prethodni = c
    return tuple(b)


def sve_kombinacije():
    """Sve kombinacije u rastućem rangu kao niz (UKUPNO_KOMBINACIJA, 7) uint8.

    Redni broj vrste JESTE rang, pa generisanje pločica ne poziva `rang` ni
    jednom. Zauzima oko 107 MB i pravi se za nekoliko sekundi.
    """
    from itertools import chain, combinations
    ravno = chain.from_iterable(combinations(range(1, MAX_BROJ + 1), BROJEVA))
    return np.fromiter(ravno, dtype=np.uint8,
                       count=UKUPNO_KOMBINACIJA * BROJEVA).reshape(-1, BROJEVA)


# ----------------------------------------------------------------------------
# Hilbertova kriva (radi i nad skalarom i nad numpy nizom)
# ----------------------------------------------------------------------------

def _kao_niz(v):
    return np.atleast_1d(np.asarray(v, dtype=np.int64)).copy()


def hilbert_xy(d, red=RED_KRIVE):
    """Rang -> (x, y) na kvadratu 2^red. Skalar daje int, niz daje dva niza."""
    skalar = np.ndim(d) == 0
    t = _kao_niz(d)
    x = np.zeros_like(t)
    y = np.zeros_like(t)
    n = 1 << red
    s = 1
    while s < n:
        rx = (t >> 1) & 1
        ry = (t ^ rx) & 1
        okreni = ry == 0                       # rotacija kvadranta
        obrni = okreni & (rx == 1)
        x[obrni] = s - 1 - x[obrni]
        y[obrni] = s - 1 - y[obrni]
        x[okreni], y[okreni] = y[okreni], x[okreni]
        x += s * rx
        y += s * ry
        t >>= 2
        s <<= 1
    if skalar:
        return int(x[0]), int(y[0])
    return x, y


def hilbert_d(x, y, red=RED_KRIVE):
    """(x, y) -> rang na krivi (inverz funkcije `hilbert_xy`)."""
    skalar = np.ndim(x) == 0 and np.ndim(y) == 0
    x = _kao_niz(x)
    y = _kao_niz(y)
    n = 1 << red
    d = np.zeros(np.broadcast(x, y).shape, dtype=np.int64)
    s = n >> 1
    while s > 0:
        rx = ((x & s) > 0).astype(np.int64)
        ry = ((y & s) > 0).astype(np.int64)
        d += s * s * ((3 * rx) ^ ry)
        okreni = ry == 0
        obrni = okreni & (rx == 1)
        x[obrni] = n - 1 - x[obrni]
        y[obrni] = n - 1 - y[obrni]
        x[okreni], y[okreni] = y[okreni], x[okreni]
        s >>= 1
    if skalar:
        return int(d[0])
    return d


def koordinate(r):
    """Rang kombinacije -> (x, y) ćelija na mapi."""
    return hilbert_xy(r)


def rang_iz_koordinata(x, y):
    """(x, y) -> rang kombinacije, ili None ako ćelija pada u prazan deo krive."""
    r = hilbert_d(x, y)
    return None if r >= UKUPNO_KOMBINACIJA else r


def kombinacija_na_koordinati(x, y):
    """(x, y) -> kombinacija na toj ćeliji, ili None za praznu ćeliju."""
    r = rang_iz_koordinata(x, y)
    return None if r is None else unrang(r)


# ----------------------------------------------------------------------------
# Osobine kombinacije (boja pozadine)
# ----------------------------------------------------------------------------

def _dekada(b):
    """Indeks dekade broja: 1-10 -> 0, 11-20 -> 1, 21-30 -> 2, 31-39 -> 3."""
    return min((b - 1) // 10, (MAX_BROJ - 1) // 10)


def osobine(komb):
    """Sve osobine jedne kombinacije kao dict (isti nazivi kao u OSOBINE)."""
    b = proveri_kombinaciju(komb)
    return {
        "zbir": sum(b),
        "raspon": b[-1] - b[0],
        "parni": sum(1 for x in b if x % 2 == 0),
        "dekade": len({_dekada(x) for x in b}),
    }


def preklapanja_uzastopnih(kombinacije):
    """Koliko brojeva svaka kombinacija deli sa prethodnom u nizu (prva: None).

    Ovo je boja segmenta putanje na mapi. Računa se istom funkcijom kao na strani
    „Različitost", da isti pojam ne bi bio izmeren na dva načina: mapa je drugi
    prikaz tog testa, ne nova statistika.
    """
    izlaz, prethodna = [], None
    for komb in kombinacije:
        b = proveri_kombinaciju(komb)
        izlaz.append(None if prethodna is None else T.preklapanje_brojeva(prethodna, b))
        prethodna = b
    return izlaz


def ocena_niz(kombinacije, parametri):
    """Skor Generatora za niz (N, 7) — vektorska verzija `generator.izracunaj_skor`.

    Skor je zbir dva dela: član blizine proseka, koji zavisi samo od zbira
    kombinacije, i zbir težina pojedinačnih brojeva (svežina + ritam). Zato se sve
    svodi na tabelu od 39 težina i jednu formulu nad zbirom; `parametri` dolaze iz
    `generator.parametri_skora(analiza)`, a test čuva da se dva puta ne raziđu.
    """
    k = np.asarray(kombinacije)
    tezine = np.asarray(parametri["tezine"], dtype=np.float32)
    if tezine.shape[0] != MAX_BROJ + 1:
        raise ValueError(f"Tabela težina mora imati {MAX_BROJ + 1} mesta (indeks = broj).")
    skor = tezine[k].sum(axis=1, dtype=np.float32)
    std = float(parametri["std"])
    if std > 0:
        sredina = k.sum(axis=1, dtype=np.float32) / BROJEVA
        udaljenost = np.abs(sredina - float(parametri["prosek"]))
        skor += np.maximum(0.0, 100.0 * (1.0 - udaljenost / (2.0 * std)))
    return skor


# ----------------------------------------------------------------------------
# Dužine skokova po mapi (sekcija „Test": stvarne tačke vs. kontrolne)
# ----------------------------------------------------------------------------

def duzine_skokova(x, y):
    """Udaljenosti uzastopnih tačaka na mreži, u ćelijama (za n tačaka daje n-1)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError("x i y moraju biti iste dužine.")
    if x.size < 2:
        return np.empty(0, dtype=np.float64)
    return np.hypot(np.diff(x), np.diff(y))


def ivice_skokova(broj_kanti=BROJ_KANTI_SKOKOVA):
    """Zajedničke ivice kanti za oba niza — bez njih histogrami nisu uporedivi."""
    return np.linspace(0.0, DIMENZIJA * np.sqrt(2.0), int(broj_kanti) + 1)


def histogram_skokova(duzine, ivice=None):
    """Raspodela dužina skokova: udeli po kantama, prosek i medijana."""
    d = np.asarray(duzine, dtype=np.float64)
    ivice = ivice_skokova() if ivice is None else np.asarray(ivice, dtype=np.float64)
    brojaci, _ = np.histogram(d, bins=ivice)
    n = int(brojaci.sum())
    return {
        "broj": n,
        "brojaci": [int(v) for v in brojaci],
        "udeli": [round(float(100.0 * v / n), 3) if n else 0.0 for v in brojaci],
        "prosek": round(float(d.mean()), 1) if n else None,
        "medijana": round(float(np.median(d)), 1) if n else None,
    }


def slucajni_rangovi(n, seed=SEED_KONTROLE):
    """n rangova izvučenih ravnomerno iz celog prostora (kontrolni sloj mape).

    Ravnomeran izbor po rangu je isto što i ravnomeran izbor kombinacije, jer je
    rang bijekcija. Isti seed uvek daje isti set, pa je slika ponovljiva.
    """
    if n < 0:
        raise ValueError("Broj tačaka ne može biti negativan.")
    rng = np.random.default_rng(int(seed))
    return rng.integers(0, UKUPNO_KOMBINACIJA, size=int(n), dtype=np.int64)


def detalj_kombinacije(brojevi):
    """Sve što se o kombinaciji zna bez baze: rang, ćelija na mapi i osobine."""
    b = proveri_kombinaciju(brojevi)
    r = rang(b)
    x, y = koordinate(r)
    return {"brojevi": list(b), "rang": r, "x": x, "y": y, "osobine": osobine(b)}


def detalj_celije(x, y):
    """Isto, ali polazi od ćelije; za praznu ćeliju vraća samo koordinate."""
    x, y = int(x), int(y)
    if not (0 <= x < DIMENZIJA and 0 <= y < DIMENZIJA):
        raise ValueError(f"Koordinate moraju biti u opsegu 0..{DIMENZIJA - 1}.")
    r = rang_iz_koordinata(x, y)
    if r is None:
        return {"brojevi": None, "rang": None, "x": x, "y": y, "osobine": None}
    d = detalj_kombinacije(unrang(r))
    d["x"], d["y"] = x, y
    return d


def osobina_niz(naziv, kombinacije):
    """Vektorska verzija `osobine` za niz (N, 7): vraća N vrednosti kao int16.

    Koristi je generator pločica; rezultat je za svaki red isti kao
    `osobine(komb)[naziv]` (pokriveno testom).
    """
    k = np.asarray(kombinacije)
    if naziv == "zbir":
        return k.sum(axis=1, dtype=np.int16)
    if naziv == "raspon":
        return k.max(axis=1).astype(np.int16) - k.min(axis=1).astype(np.int16)
    if naziv == "parni":
        return (k % 2 == 0).sum(axis=1).astype(np.int16)
    if naziv == "dekade":
        dek = np.minimum((k.astype(np.int16) - 1) // 10, (MAX_BROJ - 1) // 10)
        broj = np.zeros(len(k), dtype=np.int16)
        for i in range((MAX_BROJ - 1) // 10 + 1):
            broj += (dek == i).any(axis=1)
        return broj
    if naziv == "ocena":
        raise ValueError("Ocena zavisi od stanja baze — koristi ocena_niz(kombinacije, parametri).")
    raise ValueError(f"Nepoznata osobina: {naziv}")


# ----------------------------------------------------------------------------
# Test ravnomernosti po zonama (hi-kvadrat nad kvadratnim zonama mape)
# ----------------------------------------------------------------------------
#
# Mapa se deli na g x g jednakih kvadrata. Kod Hilbertove krive je svaki takav
# kvadrat (poravnat, stranica stepen dvojke) jedan NEPREKIDAN komad krive, pa je
# zona isto što i interval uzastopnih rangova: „zona na mapi" i „zona po rednom
# broju kombinacije" su ista podela. Zato je očekivani broj pogodaka u zoni tačno
# proporcionalan broju kombinacija u njoj, bez ikakve aproksimacije.
#
# Poslednjih ~8% krive je prazno, pa neke zone nemaju nijednu kombinaciju (ne
# ulaze u test), a jedna je delimično popunjena (očekivanje joj je srazmerno manje).

STRANE_ZONA = (4, 8, 16)            # 16, 64 ili 256 zona
PODRAZUMEVANA_STRANA_ZONA = 8
# Kokranovo pravilo za hi-kvadrat aproksimaciju: nijedna zona ne očekuje manje
# od 1, a najviše 20% zona očekuje manje od 5.
MIN_OCEKIVANO = 1.0
PRAG_MALIH = 5.0
UDEO_MALIH = 0.20


def kapaciteti_zona(g=PODRAZUMEVANA_STRANA_ZONA):
    """Koliko kombinacija ima u svakoj zoni mreže g x g, kao niz (g, g) [red, kolona]."""
    g = int(g)
    if g < 1 or g > DIMENZIJA or (g & (g - 1)):
        raise ValueError(f"Broj zona po strani mora biti stepen dvojke do {DIMENZIJA}.")
    strana = DIMENZIJA // g
    blok = strana * strana
    kol, red = np.meshgrid(np.arange(g), np.arange(g))
    # početak komada krive = Hilbertov indeks bilo koje ćelije bloka, zaokružen na blok
    pocetak = (hilbert_d(kol.ravel() * strana, red.ravel() * strana) // blok) * blok
    kap = np.clip(UKUPNO_KOMBINACIJA - pocetak, 0, blok)
    return kap.reshape(g, g)


def zone_rangova(rangovi, g=PODRAZUMEVANA_STRANA_ZONA):
    """Broj rangova u svakoj zoni mreže g x g, kao niz (g, g) [red, kolona]."""
    g = int(g)
    strana = DIMENZIJA // g
    brojaci = np.zeros((g, g), dtype=np.int64)
    r = np.asarray(rangovi, dtype=np.int64)
    if r.size:
        x, y = hilbert_xy(r)
        np.add.at(brojaci, (y // strana, x // strana), 1)
    return brojaci


def test_ravnomernosti(rangovi, g=PODRAZUMEVANA_STRANA_ZONA):
    """Hi-kvadrat test: da li rangovi padaju u zone mape srazmerno njihovoj veličini.

    H0: svaka kombinacija ima istu verovatnoću (ispravan bubanj). Pod H0 je broj
    pogodaka po zonama multinomijalan sa verovatnoćama kapacitet / ukupno.
    Vraća statistiku, p-vrednost i mrežu zona za toplotnu mapu; p je None kad
    ima premalo podataka za pouzdanu aproksimaciju (Kokranovo pravilo).
    """
    from scipy.stats import chi2 as _chi2

    kap = kapaciteti_zona(g)
    obs = zone_rangova(rangovi, g)
    n = int(obs.sum())
    aktivne = kap > 0
    ocek = n * kap / UKUPNO_KOMBINACIJA
    hi2 = float((((obs - ocek) ** 2)[aktivne] / ocek[aktivne]).sum()) if n else 0.0
    df = int(aktivne.sum()) - 1
    min_ocek = float(ocek[aktivne].min()) if n else 0.0
    udeo_malih = float((ocek[aktivne] < PRAG_MALIH).mean()) if n else 1.0
    dovoljno = bool(n and df > 0 and min_ocek >= MIN_OCEKIVANO and udeo_malih <= UDEO_MALIH)
    p = float(_chi2.sf(hi2, df)) if dovoljno else None
    with np.errstate(divide="ignore", invalid="ignore"):
        odstupanje = np.where(aktivne & (ocek > 0), (obs - ocek) / np.sqrt(ocek), 0.0)

    strana = DIMENZIJA // g
    zone = []
    for red in range(g):
        for kol in range(g):
            if not aktivne[red, kol]:
                continue
            pocetak = int(hilbert_d(kol * strana, red * strana)) // (strana * strana) * (strana * strana)
            zone.append({
                "red": red, "kol": kol,
                "kombinacija": int(kap[red, kol]),
                "rang_od": pocetak,
                "rang_do": pocetak + int(kap[red, kol]) - 1,
                "posmatrano": int(obs[red, kol]),
                "ocekivano": round(float(ocek[red, kol]), 3),
                "odstupanje": round(float(odstupanje[red, kol]), 3),   # (o - e) / √e
            })
    return {
        "strana": int(g),
        "broj_zona": int(aktivne.sum()),
        "praznih_zona": int(g * g - aktivne.sum()),
        "velicina_zone": strana * strana,
        "broj": n,
        "chi2": round(hi2, 3),
        "df": df,
        "p": p,
        "min_ocekivano": round(min_ocek, 2),
        "prosek_ocekivano": round(n / int(aktivne.sum()), 2) if n else 0.0,
        "dovoljno_podataka": dovoljno,
        "max_odstupanje": round(float(np.abs(odstupanje).max()), 3) if n else 0.0,
        "zone": zone,
    }
