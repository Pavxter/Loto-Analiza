"""Laboratorija modela: numerologija, statistika i hibrid naspram slučajnog izbora.

Prvi korak predloga „Numerology Engine": numerološke tvrdnje se prevode u tačna
pravila, a zatim se, zajedno sa statističkim i hibridnim modelom, puštaju kroz
istoriju pod istim uslovima i porede sa slučajnim izborom.

Tok (walk-forward): za svako kolo i, od kola MIN_START nadalje, svaki model vidi
SAMO kola pre i (i, za numerologiju, datum i redni broj kola i, koji su poznati
unapred), bira 7 brojeva i beleži se koliko ih je izvučeno.

Modeli (pravila i težine su zapisani ovde unapred i NE podešavaju se prema
rezultatu; svako „štelovanje dok ne proradi" bi obesmislilo test):

  A — statistika:    S_A(n) = z(F_100) + z(F_sve) − z(I)
                     F_100 = pojavljivanja u poslednjih 100 kola, F_sve = u celoj
                     prošlosti, I = koliko kola broj nije izvučen.
  B — numerologija:  N(n)  = 2·[k(n) = k(datuma)] + 2·[k(n) = k(rednog broja kola)]
                           + 1·[k(n) = k(dana)] + 1·[k(n) = k(meseca)]
                           + 1·[n je dan, mesec ili obrnuti dan]
                     k = digitalni koren. Istorija se ne koristi.
  C — hibrid:        S_C(n) = z(S_A) + z(N), jednake težine.
  K — slučajna kontrola: 7 nasumičnih brojeva.

Jednaki skorovi se razbijaju nasumično (fiksno seme po kolu), da redosled 1..39
ne bi postao skriveni „model".

Nulta hipoteza: izbor napravljen pre izvlačenja ne utiče na bubanj, pa je broj
pogodaka u svakom kolu hipergeometrijski (39 brojeva, 7 izvučeno, 7 izabrano),
μ = 49/39 ≈ 1,256, nezavisno od toga KAKO je izbor napravljen. Zbir pogodaka
kroz n kola ima tačnu raspodelu (n-struka konvolucija), iz nje jednostrana
p-vrednost „bar ovoliko pogodaka". Tri modela su tri testa, pa se p koriguje
Holmovom metodom. Kontrola K se testira isto, kao provera da test ne „vidi"
efekat tamo gde ga sigurno nema.
"""

import datetime
import functools
import math
import re

import numpy as np
from scipy.signal import fftconvolve

N_BROJEVA = 39
IZBOR = 7
PROZOR = 100          # isti prozor kao ostali prediktori (konfig.SEKV_PERIOD)
MIN_START = 50        # prvih 50 kola samo puni istoriju (konfig.SEKV_MIN_START)
SEED = 20261211
ALFA = 0.05
BROJ_PERIODA = 4      # stabilnost: prosek pogodaka u četiri uzastopne četvrtine
TEZINA_C = (1.0, 1.0)  # hibrid: (statistika, numerologija), unapred jednako

MODELI = {
    "A": "Model A — statistika",
    "B": "Model B — numerologija",
    "C": "Model C — hibrid",
    "K": "Slučajna kontrola",
}
TESTIRANI = ("A", "B", "C")    # ulaze u korekciju za višestruko testiranje

BROJEVI = np.arange(1, N_BROJEVA + 1)


# ---------------------------------------------------------------------------
# Sloj 1 — numerološke karakteristike
# ---------------------------------------------------------------------------

def zbir_cifara(n):
    return sum(int(c) for c in str(abs(int(n))))


def koren(n):
    """Digitalni koren: ponovljeni zbir cifara do jedne cifre (0 samo za 0)."""
    n = abs(int(n))
    return 0 if n == 0 else 1 + (n - 1) % 9


def obrnuti(n):
    """Broj zapisan unazad: 23 → 32, 10 → 1."""
    return int(str(abs(int(n)))[::-1])


def parsiraj_datum(s):
    """Datum iz baze: 2026-12-11, 2026-12-11 00:00:00, 11.12.2026(.), 11/12/2026."""
    if s is None:
        return None
    if isinstance(s, (datetime.date, datetime.datetime)):
        return s if isinstance(s, datetime.date) and not isinstance(s, datetime.datetime) else s.date()
    t = str(s).strip()
    try:
        m = re.match(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", t)
        if m:
            return datetime.date(int(m[1]), int(m[2]), int(m[3]))
        m = re.match(r"^(\d{1,2})[./-](\d{1,2})[./-](\d{4})", t)
        if m:
            return datetime.date(int(m[3]), int(m[2]), int(m[1]))
    except ValueError:
        return None
    return None


def koren_datuma(d):
    """Zbir svih cifara dana, meseca i godine, sveden na jednu cifru (11.12.2026 → 15 → 6)."""
    return koren(zbir_cifara(d.day) + zbir_cifara(d.month) + zbir_cifara(d.year))


def redni_broj(kolo):
    """Kolo je zapisano kao GGGGnnn (2026072); redni broj u godini je nnn."""
    kolo = int(kolo)
    return kolo % 1000 if kolo >= 1_000_000 else kolo


def karakteristike_broja(n):
    return {"broj": int(n), "zbir_cifara": zbir_cifara(n), "koren": koren(n), "obrnuti": obrnuti(n)}


def kontekst(kolo, datum):
    """Numerološki „otisak" kola: ono što je poznato pre izvlačenja."""
    d = parsiraj_datum(datum)
    rb = redni_broj(kolo)
    k = {"kolo": int(kolo), "redni_broj": rb, "koren_kola": koren(rb),
         "datum": d.isoformat() if d else None}
    if d:
        k.update({"dan": d.day, "mesec": d.month, "godina": d.year,
                  "koren_datuma": koren_datuma(d), "koren_dana": koren(d.day),
                  "koren_meseca": koren(d.month)})
    return k


_KOREN_BROJA = np.array([koren(n) for n in BROJEVI])


def skor_numerologije(kolo, datum):
    """N(n) za n = 1..39 (vidi zaglavlje modula). Bez datuma ostaje samo član kola."""
    k = kontekst(kolo, datum)
    s = 2.0 * (_KOREN_BROJA == k["koren_kola"])
    if k["datum"]:
        s = s + 2.0 * (_KOREN_BROJA == k["koren_datuma"])
        s = s + 1.0 * (_KOREN_BROJA == k["koren_dana"])
        s = s + 1.0 * (_KOREN_BROJA == k["koren_meseca"])
        posebni = {k["dan"], k["mesec"], obrnuti(k["dan"])}
        s = s + 1.0 * np.isin(BROJEVI, list(posebni))
    return s


# ---------------------------------------------------------------------------
# Sloj 2 — statistika (samo prošlost)
# ---------------------------------------------------------------------------

def _z(x):
    x = np.asarray(x, dtype=float)
    s = x.std()
    return (x - x.mean()) / s if s > 0 else np.zeros_like(x)


def skor_statistike(f_prozor, f_sve, interval):
    return _z(f_prozor) + _z(f_sve) - _z(interval)


def skor_hibrida(s_a, s_b):
    return TEZINA_C[0] * _z(s_a) + TEZINA_C[1] * _z(s_b)


def izaberi(skor, rng):
    """7 brojeva sa najvećim skorom; jednaki skorovi nasumično (rng)."""
    red = np.lexsort((rng.random(N_BROJEVA), -np.asarray(skor, dtype=float)))
    return sorted(int(b) for b in BROJEVI[red[:IZBOR]])


def _rng(i, model):
    return np.random.default_rng([SEED, int(i), "ABCK".index(model)])


# ---------------------------------------------------------------------------
# Nulta raspodela
# ---------------------------------------------------------------------------

def hipergeometrijska():
    """P(k pogodaka) za 7 izabranih od 39 kad se izvlači 7, k = 0..7."""
    ukupno = math.comb(N_BROJEVA, IZBOR)
    return np.array([math.comb(IZBOR, k) * math.comb(N_BROJEVA - IZBOR, IZBOR - k) / ukupno
                     for k in range(IZBOR + 1)])


PMF = hipergeometrijska()
MU = float(np.dot(np.arange(IZBOR + 1), PMF))                       # 49/39
SIGMA = float(math.sqrt(np.dot((np.arange(IZBOR + 1) - MU) ** 2, PMF)))


@functools.lru_cache(maxsize=8)
def raspodela_zbira(n):
    """Tačna raspodela zbira pogodaka kroz n nezavisnih kola (stepenovanje konvolucijom)."""
    rez, baza, k = np.array([1.0]), PMF.copy(), int(n)
    while k:
        if k & 1:
            rez = np.clip(fftconvolve(rez, baza), 0, None)
        k >>= 1
        if k:
            baza = np.clip(fftconvolve(baza, baza), 0, None)
    return rez / rez.sum()


def p_bar_ovoliko(ukupno, n):
    """Jednostrana p: verovatnoća da slučajan izbor kroz n kola da ≥ `ukupno` pogodaka."""
    r = raspodela_zbira(n)
    return float(min(1.0, max(r[int(ukupno):].sum(), 0.0)))


def holm(p):
    """Holm–Bonferroni korigovane p-vrednosti (isti redosled kao ulaz)."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    red = np.argsort(p)
    kor = np.empty(m)
    tekuca = 0.0
    for r, i in enumerate(red):
        tekuca = max(tekuca, min(1.0, (m - r) * p[i]))
        kor[i] = tekuca
    return kor.tolist()


# ---------------------------------------------------------------------------
# Walk-forward
# ---------------------------------------------------------------------------

def _matrica(istorija):
    M = np.zeros((len(istorija), N_BROJEVA), dtype=np.int32)
    for i, (_k, _d, b) in enumerate(istorija):
        M[i, np.asarray(b) - 1] = 1
    return M


def _stat_ulaz(kum, poslednje, i):
    """F_100, F_sve i interval za kolo i, iz kumulativnih zbirova (samo kola < i)."""
    f_prozor = kum[i] - kum[max(0, i - PROZOR)]
    f_sve = kum[i]
    interval = np.where(poslednje >= 0, i - poslednje, i + 1)
    return f_prozor, f_sve, interval


def izbori_za_kolo(i, kolo, datum, kum, poslednje):
    """Izbor sva četiri modela za kolo sa indeksom i (vidi samo kola < i)."""
    s_a = skor_statistike(*_stat_ulaz(kum, poslednje, i))
    s_b = skor_numerologije(kolo, datum)
    return {
        "A": izaberi(s_a, _rng(i, "A")),
        "B": izaberi(s_b, _rng(i, "B")),
        "C": izaberi(skor_hibrida(s_a, s_b), _rng(i, "C")),
        "K": sorted(int(b) for b in _rng(i, "K").choice(BROJEVI, IZBOR, replace=False)),
    }, s_a, s_b


def walk_forward(istorija, start=MIN_START):
    """istorija = [(kolo, datum, brojevi)] hronološki. Vraća pogotke po modelu i kolu."""
    n = len(istorija)
    M = _matrica(istorija)
    kum = np.vstack([np.zeros((1, N_BROJEVA), dtype=np.int64), np.cumsum(M, axis=0)])
    poslednje = np.full(N_BROJEVA, -1)
    pogoci = {m: [] for m in MODELI}
    for i in range(n):
        if i >= start:
            kolo, datum, izvuceno = istorija[i]
            izbori, _a, _b = izbori_za_kolo(i, kolo, datum, kum, poslednje)
            izv = set(izvuceno)
            for m, izb in izbori.items():
                pogoci[m].append(len(izv.intersection(izb)))
        poslednje[M[i] == 1] = i
    return {m: np.asarray(v, dtype=int) for m, v in pogoci.items()}


def istorija_iz_conn(conn):
    """[(kolo, datum, brojevi)] hronološki, istim redom kao ostale strane (po id)."""
    redovi = conn.execute(
        "SELECT kolo, datum, b1, b2, b3, b4, b5, b6, b7 FROM istorijski_rezultati ORDER BY id ASC"
    ).fetchall()
    return [(int(r[0]), r[1], tuple(int(x) for x in r[2:9])) for r in redovi]


def _r(v, dec=4):
    return round(float(v), dec)


def sazetak_modela(h):
    n = len(h)
    ukupno = int(h.sum())
    blokovi = np.array_split(h, BROJ_PERIODA)
    raspodela = np.bincount(h, minlength=IZBOR + 1)[: IZBOR + 1]
    return {
        "kola": n,
        "pogodaka": ukupno,
        "prosek": _r(h.mean()),
        "razlika": _r(h.mean() - MU),
        "z": _r((ukupno - n * MU) / (SIGMA * math.sqrt(n))),
        "p": _r(p_bar_ovoliko(ukupno, n), 6),
        "bar3": _r(np.mean(h >= 3)),
        "periodi": [_r(b.mean()) if len(b) else None for b in blokovi],
        "raspodela": raspodela.tolist(),
        # Kumulativni višak pogodaka: zbir (pogoci − μ). Kod slučajnosti luta oko 0.
        "visak": [_r(v, 2) for v in np.cumsum(h - MU)],
    }


def analiza(istorija, datum_sledeceg=None):
    """Ceo eksperiment + predlog svakog modela za sledeće kolo.

    istorija = [(kolo, datum, brojevi)] hronološki; datum_sledeceg je datum
    sledećeg izvlačenja (ako nije dat, uzima se danas).
    """
    n = len(istorija)
    sa_datumom = sum(1 for _k, d, _b in istorija if parsiraj_datum(d))
    osnova = {
        "modeli": MODELI, "testirani": list(TESTIRANI), "broj_kola": n,
        "min_kola": MIN_START + 50, "prozor": PROZOR, "start": MIN_START,
        "kola_sa_datumom": sa_datumom, "alfa": ALFA,
        "ocekivano": _r(MU), "sigma": _r(SIGMA),
        "pmf": [_r(p, 6) for p in PMF],
    }
    if n < MIN_START + 50:
        return {**osnova, "ok": False,
                "poruka": f"Za laboratoriju treba bar {MIN_START + 50} kola, u bazi ih je {n}."}

    pogoci = walk_forward(istorija)
    rez = {m: sazetak_modela(h) for m, h in pogoci.items()}
    kor = holm([rez[m]["p"] for m in TESTIRANI])
    for m, pk in zip(TESTIRANI, kor):
        rez[m]["p_holm"] = _r(pk, 6)
        rez[m]["znacajno"] = pk <= ALFA
    rez["K"]["p_holm"] = None
    rez["K"]["znacajno"] = rez["K"]["p"] <= ALFA
    testirano = istorija[MIN_START:]
    granice = [int(len(b)) for b in np.array_split(np.arange(len(testirano)), BROJ_PERIODA)]
    periodi, poc = [], 0
    for g in granice:
        periodi.append({"od": testirano[poc][0], "do": testirano[poc + g - 1][0]} if g else None)
        poc += g

    return {
        **osnova, "ok": True,
        "kola_test": [k for k, _d, _b in testirano],
        "periodi": periodi,
        "rezultati": rez,
        "broj_znacajnih": sum(1 for m in TESTIRANI if rez[m]["znacajno"]),
        "predlog": predlog(istorija, datum_sledeceg),
    }


def predlog(istorija, datum_sledeceg=None):
    """Šta bi svaki model izabrao za sledeće kolo, uz faktore numerologije."""
    n = len(istorija)
    datum = parsiraj_datum(datum_sledeceg) or datetime.date.today()
    kolo = istorija[-1][0] + 1 if n else 1
    if kolo >= 1_000_000 and datum.year > kolo // 1000:
        kolo = datum.year * 1000 + 1          # prvo kolo nove godine (GGGG001)
    M = _matrica(istorija)
    kum = np.vstack([np.zeros((1, N_BROJEVA), dtype=np.int64), np.cumsum(M, axis=0)])
    poslednje = np.full(N_BROJEVA, -1)
    for i in range(n):
        poslednje[M[i] == 1] = i
    izbori, s_a, s_b = izbori_za_kolo(n, kolo, datum.isoformat(), kum, poslednje)
    s_c = skor_hibrida(s_a, s_b)
    return {
        "kontekst": kontekst(kolo, datum.isoformat()),
        "izbori": izbori,
        "skorovi": [{**karakteristike_broja(b), "statistika": _r(s_a[b - 1], 3),
                     "numerologija": _r(s_b[b - 1], 1), "hibrid": _r(s_c[b - 1], 3)}
                    for b in BROJEVI],
    }
