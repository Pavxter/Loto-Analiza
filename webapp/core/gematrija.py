"""GEMATRIJA 7/39, verzija pravila v1.0: hebrejska numerologija i kalendar kao izvor
karakteristika, pod istim walk-forward uslovima kao ostali modeli Laboratorije.

Implementacija dokumenta „GEMATRIA 7/39 — eksperimentalni modul". Sva pravila ispod
su zapisana PRE prvog pokretanja na stvarnoj istoriji i ne podešavaju se prema
rezultatu; svaka izmena mora da poveća VERZIJA.

1. Hebrejski datum kola
   - Konverzija: biblioteka pyluach (HebrewDate.from_pydate), ne ručno.
   - Hebrejski dan počinje zalaskom sunca. Loto se izvlači u Beogradu u VREME_IZVLACENJA
     (20:00 po lokalnom vremenu). Ako je to u trenutku zalaska ili posle njega (zalazak
     za Beograd računa biblioteka astral, NOAA algoritam), kolu pripada hebrejski
     datum SLEDEĆEG građanskog dana. Zimi je zalazak oko 16 h, pa je to skoro uvek
     slučaj; leti (zalazak do ~20:30) nije.

2. Zapis koji se boduje (jedan, fiksan)
   Hebrejski datum slovima, kako ga piše pyluach: hebrew_date_string() bez hiljada,
   npr. 7. tevet 5787 → „ז׳ טבת תשפ״ז" (kolo u utorak 15.12.2026 uveče je već 6. tevet). Boduju se samo hebrejska slova;
   geresh, gershayim i razmaci se izbacuju. Dani 15 i 16 su ט״ו i ט״ז (tradicionalno),
   prestupni mesec je „אדר א׳" / „אדר ב׳" (slovo א ili ב se boduje).

3. Gematrijske vrednosti zapisa
   standardna (Mispar Hechrechi): א=1 … ת=400; završni oblici (ך ם ן ף ץ) = osnovno slovo.
   mala (Mispar Katan): vrednost svakog slova bez nula (י=1, ק=1, ר=2 …), pa zbir.
     Napomena: digitalni koren male i standardne vrednosti je uvek isti (10ᵏ ≡ 1 mod 9),
     razlikuju se samo mod 39 i sefirotski ciklus.
   proširena (Mispar Gadol): kao standardna, ali ך=500, ם=600, ן=700, ף=800, ץ=900.
     pyluach ne koristi završne oblike u godini (npr. תש״פ), pa se proširena razlikuje
     od standardne samo kod meseci sa završnim slovom: ניסן, סיון, חשון.

4. Vrednosti po kalendaru (V)
   gregorijanski: dan u mesecu, mesec, zbir cifara datuma (17.12.2026 → 21), dan u godini.
     Dan u nedelji se ne koristi: Loto se izvlači samo utorkom i petkom.
   hebrejski: dan u mesecu, mesec (pyluach: nisan = 1 … adar II = 13), standardna,
     mala i proširena gematrija zapisa.

5. Transformacije vrednosti V u kandidate 1..39 (svaka daje indikator 0/1 za broj n)
   mod 39:   n = 1 + (V − 1) mod 39             (347 → 35)
   koren:    digitalni koren n = digitalni koren V   (mala redukcija zbira: 347 → 14 → 5)
   sefira:   1 + (n − 1) mod 10 = 1 + (V − 1) mod 10   (sefirotski ciklus 1–10)

6. Modeli (jednake težine, skor = broj ispunjenih indikatora)
   GEM-GREG  samo gregorijanske vrednosti (4 × 3 indikatora)
   GEM-HEB   samo hebrejske vrednosti (5 × 3 indikatora)
   GEM-OBA   oba kalendara (9 × 3 indikatora)
   Tiket = 7 brojeva sa najvišim skorom. Izjednačenja razbija šum sa semenom iz
   verzije pravila, modela i datuma, pa je tiket za isti datum uvek isti.
   Statistička osnova (Model A) i slučajna kontrola (K) su već u Laboratoriji.

Provera: isti walk-forward, tačna hipergeometrijska p, Holm preko svih testiranih
modela Laboratorije, plus permutacioni test (izvučene kombinacije se preraspodele
po kolima, datumi ostaju) i bootstrap 95 % interval, kao kod NUM-LOTTO.
Tačna raspodela je granica Monte Carlo poređenja sa slučajnim listićima, pa poseban
Monte Carlo nije potreban.

Gematrija nije potvrđena metoda predviđanja; skor nije verovatnoća dobitka.
"""

import datetime
import functools
import hashlib
import zoneinfo

import numpy as np
from astral import Observer
from astral.sun import sunset
from pyluach import dates as hdates

VERZIJA = "GEMATRIJA-739 v1.0"
N_BROJEVA = 39
IZBOR = 7
VREME_IZVLACENJA = datetime.time(20, 0)
ZONA = zoneinfo.ZoneInfo("Europe/Belgrade")
BEOGRAD = Observer(latitude=44.8125, longitude=20.4612, elevation=117)
PERMUTACIJA = 199
SEED = 739039

BROJEVI = np.arange(1, N_BROJEVA + 1)

MODELI = {
    "GEM-GREG": "GEM-GREG — gregorijanski kalendar",
    "GEM-HEB": "GEM-HEB — hebrejski kalendar i gematrija",
    "GEM-OBA": "GEM-OBA — oba kalendara",
}
VREDNOSTI_GREG = ("g_dan", "g_mesec", "g_zbir", "g_dan_u_godini")
VREDNOSTI_HEB = ("h_dan", "h_mesec", "h_standardna", "h_mala", "h_prosirena")
GRUPE = {
    "GEM-GREG": VREDNOSTI_GREG,
    "GEM-HEB": VREDNOSTI_HEB,
    "GEM-OBA": VREDNOSTI_GREG + VREDNOSTI_HEB,
}
TRANSFORMACIJE = ("mod39", "koren", "sefira")

# ---------------------------------------------------------------------------
# Gematrija
# ---------------------------------------------------------------------------

STANDARDNA = {
    "א": 1, "ב": 2, "ג": 3, "ד": 4, "ה": 5, "ו": 6, "ז": 7, "ח": 8, "ט": 9,
    "י": 10, "כ": 20, "ל": 30, "מ": 40, "נ": 50, "ס": 60, "ע": 70, "פ": 80, "צ": 90,
    "ק": 100, "ר": 200, "ש": 300, "ת": 400,
    "ך": 20, "ם": 40, "ן": 50, "ף": 80, "ץ": 90,
}
PROSIRENA = {**STANDARDNA, "ך": 500, "ם": 600, "ן": 700, "ף": 800, "ץ": 900}


def _bez_nula(v):
    """Mala vrednost slova: 10 → 1, 200 → 2, 7 → 7."""
    while v % 10 == 0:
        v //= 10
    return v


MALA = {c: _bez_nula(v) for c, v in STANDARDNA.items()}


def slova(tekst):
    """Samo hebrejska slova (א–ת), bez geresh/gershayim, razmaka i interpunkcije."""
    return "".join(c for c in str(tekst) if c in STANDARDNA)


def standardna(tekst):
    return sum(STANDARDNA[c] for c in slova(tekst))


def mala(tekst):
    return sum(MALA[c] for c in slova(tekst))


def prosirena(tekst):
    return sum(PROSIRENA[c] for c in slova(tekst))


def zbir_cifara(n):
    return sum(int(c) for c in str(abs(int(n))))


def koren(n):
    n = abs(int(n))
    return 0 if n == 0 else 1 + (n - 1) % 9


def mod39(v):
    return 1 + (int(v) - 1) % N_BROJEVA


def sefira(v):
    return 1 + (int(v) - 1) % 10


# ---------------------------------------------------------------------------
# Kalendar
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=8192)
def zalazak(d):
    """Zalazak sunca u Beogradu na dan d, lokalno vreme (datetime sa zonom)."""
    return sunset(BEOGRAD, date=d, tzinfo=ZONA)


def posle_zalaska(d):
    """Da li je izvlačenje (VREME_IZVLACENJA, Beograd) u trenutku zalaska ili posle njega."""
    izvlacenje = datetime.datetime.combine(d, VREME_IZVLACENJA, tzinfo=ZONA)
    return izvlacenje >= zalazak(d)


@functools.lru_cache(maxsize=8192)
def hebrejski_datum(d):
    """pyluach.HebrewDate koji važi u trenutku izvlačenja na građanski dan d."""
    return hdates.HebrewDate.from_pydate(d + datetime.timedelta(days=1) if posle_zalaska(d) else d)


@functools.lru_cache(maxsize=8192)
def karakteristike_datuma(d):
    """Sve vrednosti V za kolo izvučeno na građanski dan d (datetime.date)."""
    h = hebrejski_datum(d)
    zapis = h.hebrew_date_string()
    return {
        "datum": d.isoformat(),
        "zalazak": zalazak(d).strftime("%H:%M"),
        "posle_zalaska": posle_zalaska(d),
        "hebrejski": f"{h.day}. {h.month_name()} {h.year}",
        "zapis": zapis,
        "g_dan": d.day, "g_mesec": d.month,
        "g_zbir": zbir_cifara(d.strftime("%d%m%Y")),
        "g_dan_u_godini": d.timetuple().tm_yday,
        "h_dan": h.day, "h_mesec": h.month,
        "h_standardna": standardna(zapis), "h_mala": mala(zapis), "h_prosirena": prosirena(zapis),
    }


_KOREN = np.array([koren(n) for n in BROJEVI])
_SEFIRA = np.array([sefira(n) for n in BROJEVI])


def indikatori_vrednosti(v):
    """{transformacija: niz 0/1 za n = 1..39} za jednu vrednost V."""
    return {
        "mod39": 1.0 * (BROJEVI == mod39(v)),
        "koren": 1.0 * (_KOREN == koren(v)),
        "sefira": 1.0 * (_SEFIRA == sefira(v)),
    }


def skorovi(f):
    """Skor svakog modela za n = 1..39: broj ispunjenih indikatora."""
    ind = {k: indikatori_vrednosti(f[k]) for k in VREDNOSTI_GREG + VREDNOSTI_HEB}
    return {m: sum(ind[k][t] for k in g for t in TRANSFORMACIJE) for m, g in GRUPE.items()}


def sum_izjednacenja(datum, model):
    kljuc = f"{VERZIJA}|{model}|{datum}"
    return np.random.default_rng(int(hashlib.sha256(kljuc.encode()).hexdigest()[:16], 16)).random(N_BROJEVA)


def izaberi(skor, sum):
    red = np.lexsort((sum, -np.asarray(skor, dtype=float)))
    return np.sort(red[:IZBOR])


def tiketi_za_datum(d):
    """{model: indeksi 0..38 sedam izabranih brojeva}, skorovi."""
    f = karakteristike_datuma(d)
    sk = skorovi(f)
    return {m: izaberi(sk[m], sum_izjednacenja(f["datum"], m)) for m in MODELI}, sk, f


# ---------------------------------------------------------------------------
# Walk-forward, permutacija, bootstrap
# ---------------------------------------------------------------------------

def _datum(d):
    from webapp.core.laboratorija import parsiraj_datum
    return parsiraj_datum(d)


def _matrica(istorija):
    D = np.zeros((len(istorija), N_BROJEVA))
    for i, (_k, _d, b) in enumerate(istorija):
        D[i, np.asarray(b, dtype=int) - 1] = 1.0
    return D


def izbori_istorije(istorija, start):
    """{model: matrica (kola × 7) indeksa} za kola start..n−1 (samo kola sa datumom),
    i indeksi tih kola. Tiket zavisi samo od datuma kola, ne od ranijih izvlačenja."""
    idx, izb = [], {m: [] for m in MODELI}
    for i in range(start, len(istorija)):
        d = _datum(istorija[i][1])
        if d is None:
            continue
        t, _sk, _f = tiketi_za_datum(d)
        idx.append(i)
        for m in MODELI:
            izb[m].append(t[m])
    idx = np.asarray(idx, dtype=int)
    return idx, {m: np.asarray(v, dtype=int).reshape(len(idx), IZBOR) for m, v in izb.items()}


def _pogoci(D, idx, izb):
    return {m: D[idx[:, None], izb[m]].sum(axis=1).astype(int) for m in MODELI}


def walk_forward(istorija, start):
    idx, izb = izbori_istorije(istorija, start)
    return _pogoci(_matrica(istorija), idx, izb)


def permutacioni_test(istorija, start, uoceno=None, broj=PERMUTACIJA, seed=SEED):
    """p = (1 + #{permutacija sa ≥ pogodaka}) / (broj + 1), za svaki model."""
    D = _matrica(istorija)
    idx, izb = izbori_istorije(istorija, start)
    if uoceno is None:
        uoceno = _pogoci(D, idx, izb)
    obs = {m: int(h.sum()) for m, h in uoceno.items()}
    vece = {m: 0 for m in MODELI}
    rng = np.random.default_rng([seed, len(istorija)])
    for _ in range(broj):
        h = _pogoci(D[rng.permutation(len(D))], idx, izb)
        for m in MODELI:
            vece[m] += int(h[m].sum() >= obs[m])
    return {m: (1 + vece[m]) / (broj + 1) for m in MODELI}


def udeo_posle_zalaska(istorija):
    ds = [_datum(d) for _k, d, _b in istorija]
    ds = [d for d in ds if d]
    return round(sum(posle_zalaska(d) for d in ds) / len(ds), 4) if ds else None


# ---------------------------------------------------------------------------
# Predlog za jedno buduće kolo
# ---------------------------------------------------------------------------

NAZIVI_VREDNOSTI = {
    "g_dan": "dan", "g_mesec": "mesec", "g_zbir": "zbir cifara datuma", "g_dan_u_godini": "dan u godini",
    "h_dan": "hebrejski dan", "h_mesec": "hebrejski mesec", "h_standardna": "standardna gematrija",
    "h_mala": "mala gematrija", "h_prosirena": "proširena gematrija",
}


def predlog(d):
    """Tiket svakog modela za kolo na građanski dan d, sa svim vrednostima i skorovima."""
    t, sk, f = tiketi_za_datum(d)
    return {
        "verzija": VERZIJA,
        "datum": f,
        "vrednosti": [{"kljuc": k, "naziv": NAZIVI_VREDNOSTI[k], "kalendar": "gregorijanski" if k.startswith("g_") else "hebrejski",
                       "v": int(f[k]), "mod39": mod39(f[k]), "koren": koren(f[k]), "sefira": sefira(f[k])}
                      for k in VREDNOSTI_GREG + VREDNOSTI_HEB],
        "izbori": {m: [int(BROJEVI[i]) for i in t[m]] for m in MODELI},
        "tabela": [{"broj": int(n), "koren": int(_KOREN[i]), "sefira": int(_SEFIRA[i]),
                    **{m: int(sk[m][i]) for m in MODELI}} for i, n in enumerate(BROJEVI)],
    }
