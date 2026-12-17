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
  D — tri ciklusa:   S_D(n) = z(N_ciklus) + z(S_stat) + z(S_din) + 1·[sva tri > 0]
                     numerološki ciklus: N + 1·[k(n) = k(godine)];
                     statistički ciklus: prosek z(F_w) za w = 10, 25, 50, 100 i sve;
                     dinamički ciklus: z(F_25/25 − F_100/100), brojevi u usponu;
                     poslednji član nagrađuje poklapanje sva tri ciklusa.
  K — slučajna kontrola: 7 nasumičnih brojeva.
  NUM-* — NUM-LOTTO 7/39 v0.1: osam numeroloških režima prema specifikaciji
          (Pitagorejska i Kaldejska slova srpskih naziva brojeva, digitalni koren,
          ciklusi 1–9, glavni brojevi, istorijska kalibracija, ensemble), vidi
          webapp/core/num_lotto.py. Uz tačnu p dobijaju i permutacioni test i
          bootstrap interval.
  GEM-* — GEMATRIJA 7/39 v1.0: gregorijanski kalendar, hebrejski kalendar sa
          gematrijom zapisa datuma, i oba zajedno (webapp/core/gematrija.py).
          Isti dodatni testovi kao NUM-LOTTO.

Pored modela, dve grupe testova bez ikakvih parametara (ne uče ništa, pa nema
ni čega da „procuri" iz budućnosti):

  Redosled izvlačenja: da li broj na poziciji k (1. izvučeni, 2. izvučeni, …)
  češće nego slučajno ima isti digitalni koren kao datum, odnosno redni broj
  kola. Kod ispravnog bubnja broj na svakoj poziciji je ravnomeran na 1..39, pa
  je verovatnoća poklapanja tačno (koliko brojeva ima taj koren)/39.

  Entropija: Shannonova entropija učestalosti u kliznom prozoru od w kola.
  Pristrasan bubanj daje nižu entropiju, smena „režima" veće kolebanje entropije
  kroz vreme. Oba se porede sa istim merama na 199 simuliranih ispravnih
  istorija iste dužine.

Jednaki skorovi se razbijaju nasumično (fiksno seme po kolu), da redosled 1..39
ne bi postao skriveni „model".

Nulta hipoteza: izbor napravljen pre izvlačenja ne utiče na bubanj, pa je broj
pogodaka u svakom kolu hipergeometrijski (39 brojeva, 7 izvučeno, 7 izabrano),
μ = 49/39 ≈ 1,256, nezavisno od toga KAKO je izbor napravljen. Zbir pogodaka
kroz n kola ima tačnu raspodelu (n-struka konvolucija), iz nje jednostrana
p-vrednost „bar ovoliko pogodaka". Svaki testirani model (A–D, osam NUM-LOTTO
režima i tri GEM modela) je jedan test, pa se p koriguje Holmovom metodom preko svih. Kontrola K se testira isto, kao provera da test ne „vidi"
efekat tamo gde ga sigurno nema.
"""

import datetime
import functools
import math
import re

import numpy as np
from scipy.signal import fftconvolve

from webapp.core import gematrija, num_lotto

N_BROJEVA = 39
IZBOR = 7
PROZOR = 100          # isti prozor kao ostali prediktori (konfig.SEKV_PERIOD)
MIN_START = 50        # prvih 50 kola samo puni istoriju (konfig.SEKV_MIN_START)
SEED = 20261211
ALFA = 0.05
BROJ_PERIODA = 4      # stabilnost: prosek pogodaka u četiri uzastopne četvrtine
TEZINA_C = (1.0, 1.0)  # hibrid: (statistika, numerologija), unapred jednako

PROZORI_CIKLUSA = (10, 25, 50, 100, None)   # statistički ciklus; None = cela prošlost
ENTROPIJA_PROZORI = (25, 50, 100)
ENTROPIJA_SIMULACIJA = 199     # najmanja moguća p = 1/200
POZICIJE = 7

MODELI = {
    "A": "Model A — statistika",
    "B": "Model B — numerologija",
    "C": "Model C — hibrid",
    "D": "Model D — tri ciklusa",
    "K": "Slučajna kontrola",
}
# NUM-LOTTO 7/39 v0.1 (webapp/core/num_lotto.py): osam numeroloških režima.
NUM_MODELI = dict(num_lotto.REZIMI)
# Svi testirani modeli ulaze u istu korekciju za višestruko testiranje.
# GEMATRIJA 7/39 v1.0 (webapp/core/gematrija.py): tri kalendarska modela.
GEM_MODELI = dict(gematrija.MODELI)
TESTIRANI = ("A", "B", "C", "D", *NUM_MODELI, *GEM_MODELI)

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


def skor_numerologije(kolo, datum, sa_godinom=False):
    """N(n) za n = 1..39 (vidi zaglavlje modula). Bez datuma ostaje samo član kola."""
    k = kontekst(kolo, datum)
    s = 2.0 * (_KOREN_BROJA == k["koren_kola"])
    if k["datum"]:
        s = s + 2.0 * (_KOREN_BROJA == k["koren_datuma"])
        s = s + 1.0 * (_KOREN_BROJA == k["koren_dana"])
        s = s + 1.0 * (_KOREN_BROJA == k["koren_meseca"])
        posebni = {k["dan"], k["mesec"], obrnuti(k["dan"])}
        s = s + 1.0 * np.isin(BROJEVI, list(posebni))
        if sa_godinom:
            s = s + 1.0 * (_KOREN_BROJA == koren(zbir_cifara(k["godina"])))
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


def skor_ciklusa(n_ciklus, f_prozori, f_sve):
    """Model D: tri ciklusa sa jednakim težinama + nagrada za poklapanje."""
    stat = np.mean([_z(f_prozori[w] if w else f_sve) for w in PROZORI_CIKLUSA], axis=0)
    din = _z(f_prozori[25] / 25.0 - f_prozori[100] / 100.0)
    zn, zs, zd = _z(n_ciklus), _z(stat), _z(din)
    return zn + zs + zd + 1.0 * ((zn > 0) & (zs > 0) & (zd > 0))


def izaberi(skor, rng):
    """7 brojeva sa najvećim skorom; jednaki skorovi nasumično (rng)."""
    red = np.lexsort((rng.random(N_BROJEVA), -np.asarray(skor, dtype=float)))
    return sorted(int(b) for b in BROJEVI[red[:IZBOR]])


def _rng(i, model):
    return np.random.default_rng([SEED, int(i), "ABCKD".index(model)])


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


def _f_prozori(kum, i):
    return {w: (kum[i] - kum[max(0, i - w)]).astype(float) for w in PROZORI_CIKLUSA if w}


def svi_skorovi(i, kolo, datum, kum, poslednje):
    """Skorovi svih modela za kolo sa indeksom i (vide samo kola < i)."""
    f_prozor, f_sve, interval = _stat_ulaz(kum, poslednje, i)
    s_a = skor_statistike(f_prozor, f_sve, interval)
    s_b = skor_numerologije(kolo, datum)
    return {
        "A": s_a,
        "B": s_b,
        "C": skor_hibrida(s_a, s_b),
        "D": skor_ciklusa(skor_numerologije(kolo, datum, sa_godinom=True),
                          _f_prozori(kum, i), f_sve.astype(float)),
    }


def izbori_za_kolo(i, kolo, datum, kum, poslednje):
    """Izbor svih modela za kolo sa indeksom i (vidi samo kola < i)."""
    sk = svi_skorovi(i, kolo, datum, kum, poslednje)
    izb = {m: izaberi(sk[m], _rng(i, m)) for m in sk}
    izb["K"] = sorted(int(b) for b in _rng(i, "K").choice(BROJEVI, IZBOR, replace=False))
    return izb, sk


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
            izbori, _sk = izbori_za_kolo(i, kolo, datum, kum, poslednje)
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


# ---------------------------------------------------------------------------
# Redosled izvlačenja: koren broja na poziciji k naspram korena datuma i kola
# ---------------------------------------------------------------------------

_BROJ_PO_KORENU = {r: int(np.sum(_KOREN_BROJA == r)) for r in range(1, 10)}   # 5 za 1–3, 4 za 4–9
CILJEVI = {"datum": "koren datuma", "kolo": "koren rednog broja kola"}


def _rep_zbira_binomnih(gornja, n5, n4):
    """P(X ≥ gornja), X = Bin(n5, 5/39) + Bin(n4, 4/39): tačno, konvolucijom."""
    from scipy.stats import binom
    a = binom.pmf(np.arange(n5 + 1), n5, 5 / N_BROJEVA)
    b = binom.pmf(np.arange(n4 + 1), n4, 4 / N_BROJEVA)
    r = np.convolve(a, b)
    return float(min(1.0, max(0.0, r[int(gornja):].sum())))


def pozicioni_testovi(istorija):
    """Za svaku poziciju 1..7 i svaki cilj: koliko puta broj na toj poziciji ima isti
    koren kao cilj, naspram tačnog očekivanja; Holm preko svih 14 testova."""
    redovi = []
    for cilj in CILJEVI:
        mete = []
        for kolo, datum, b in istorija:
            if cilj == "datum":
                d = parsiraj_datum(datum)
                if not d:
                    continue
                mete.append((koren_datuma(d), b))
            else:
                mete.append((koren(redni_broj(kolo)), b))
        if not mete:
            continue
        n5 = sum(1 for r, _b in mete if _BROJ_PO_KORENU[r] == 5)
        n4 = len(mete) - n5
        ocek = (5 * n5 + 4 * n4) / N_BROJEVA
        for k in range(POZICIJE):
            pogodak = sum(1 for r, b in mete if koren(b[k]) == r)
            redovi.append({
                "pozicija": k + 1, "cilj": cilj, "kola": len(mete),
                "poklapanja": pogodak, "ocekivano": _r(ocek, 2),
                "udeo": _r(pogodak / len(mete)), "ocekivani_udeo": _r(ocek / len(mete)),
                "p": _r(_rep_zbira_binomnih(pogodak, n5, n4), 6),
            })
    for r, pk in zip(redovi, holm([r["p"] for r in redovi]) if redovi else []):
        r["p_holm"] = _r(pk, 6)
        r["znacajno"] = pk <= ALFA
    sortiranih = sum(1 for _k, _d, b in istorija if list(b) == sorted(b))
    return {
        "redovi": redovi,
        "ciljevi": CILJEVI,
        "sortiranih": sortiranih,
        # Kod pravog redosleda rastući niz se javlja u 1/7! ≈ 0,02 % kola.
        "redosled_ok": sortiranih <= max(3, 0.05 * len(istorija)),
        "broj_znacajnih": sum(1 for r in redovi if r["znacajno"]),
    }


# ---------------------------------------------------------------------------
# Entropija u kliznom prozoru
# ---------------------------------------------------------------------------

H_MAX = float(np.log2(N_BROJEVA))


def _entropija_niza(M, w):
    """Shannonova entropija (bitovi) učestalosti u prozoru od w kola, za svaki kraj prozora."""
    kum = np.vstack([np.zeros((1, N_BROJEVA)), np.cumsum(M, axis=0)])
    C = kum[w:] - kum[:-w]
    p = C / C.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.sum(np.where(p > 0, p * np.log2(p), 0.0), axis=1)


@functools.lru_cache(maxsize=4)
def _entropija_simulacije(n, broj=ENTROPIJA_SIMULACIJA, seed=SEED):
    """Za svaki prozor: (prosek, kolebanje) entropije u `broj` ispravnih istorija dužine n,
    i kvantili pojedinačnih vrednosti (pojas za grafikon)."""
    rng = np.random.default_rng([seed, n])
    proseci = {w: [] for w in ENTROPIJA_PROZORI}
    kolebanja = {w: [] for w in ENTROPIJA_PROZORI}
    uzorak = {w: [] for w in ENTROPIJA_PROZORI}
    for _ in range(broj):
        red = np.argsort(rng.random((n, N_BROJEVA)), axis=1)[:, :IZBOR]
        M = np.zeros((n, N_BROJEVA))
        np.put_along_axis(M, red, 1.0, axis=1)
        for w in ENTROPIJA_PROZORI:
            if n <= w:
                continue
            h = _entropija_niza(M, w)
            proseci[w].append(h.mean())
            kolebanja[w].append(h.std())
            uzorak[w].append(h[:: max(1, w // 5)])
    pojas = {w: (np.quantile(np.concatenate(uzorak[w]), [0.05, 0.5, 0.95]) if uzorak[w] else None)
             for w in ENTROPIJA_PROZORI}
    return ({w: np.asarray(v) for w, v in proseci.items()},
            {w: np.asarray(v) for w, v in kolebanja.items()}, pojas)


def entropija(istorija):
    n = len(istorija)
    M = _matrica(istorija).astype(float)
    proseci, kolebanja, pojas = _entropija_simulacije(n)
    rez, testovi = [], []
    for w in ENTROPIJA_PROZORI:
        if n <= w + 1:
            continue
        h = _entropija_niza(M, w)
        sp, sk = proseci[w], kolebanja[w]
        r = {
            "prozor": w,
            "kola": [istorija[i + w - 1][0] for i in range(len(h))],
            "niz": [_r(v, 4) for v in h],
            "pojas": {"od": _r(pojas[w][0]), "medijana": _r(pojas[w][1]), "do": _r(pojas[w][2])},
            "prosek": _r(h.mean()), "prosek_sim": _r(sp.mean()),
            "kolebanje": _r(h.std()), "kolebanje_sim": _r(sk.mean()),
            # Niža entropija = koncentracija (pristrasnost), veće kolebanje = smena režima.
            "p_niza": _r((1 + np.sum(sp <= h.mean())) / (len(sp) + 1)),
            "p_kolebanje": _r((1 + np.sum(sk >= h.std())) / (len(sk) + 1)),
        }
        rez.append(r)
        testovi += [r["p_niza"], r["p_kolebanje"]]
    kor = holm(testovi) if testovi else []
    for j, r in enumerate(rez):
        r["p_niza_holm"], r["p_kolebanje_holm"] = _r(kor[2 * j]), _r(kor[2 * j + 1])
        r["nize"] = r["p_niza_holm"] <= ALFA
        r["kolebljivije"] = r["p_kolebanje_holm"] <= ALFA
    return {"prozori": rez, "h_max": _r(H_MAX), "simulacija": ENTROPIJA_SIMULACIJA,
            "broj_znacajnih": sum(int(r["nize"]) + int(r["kolebljivije"]) for r in rez)}


# ---------------------------------------------------------------------------
# Ceo eksperiment
# ---------------------------------------------------------------------------

def analiza(istorija, kolo_sledeceg=None, datum_sledeceg=None, raspored=None):
    """Ceo eksperiment + predlog svakog modela za sledeće kolo.

    istorija = [(kolo, datum, brojevi)] hronološki; za predlog vidi `predlog`.
    """
    n = len(istorija)
    sa_datumom = sum(1 for _k, d, _b in istorija if parsiraj_datum(d))
    osnova = {
        "modeli": {**MODELI, **NUM_MODELI, **GEM_MODELI}, "testirani": list(TESTIRANI), "broj_kola": n,
        "min_kola": MIN_START + 50, "prozor": PROZOR, "start": MIN_START,
        "kola_sa_datumom": sa_datumom, "alfa": ALFA,
        "ocekivano": _r(MU), "sigma": _r(SIGMA),
        "pmf": [_r(p, 6) for p in PMF],
    }
    if n < MIN_START + 50:
        return {**osnova, "ok": False,
                "poruka": f"Za laboratoriju treba bar {MIN_START + 50} kola, u bazi ih je {n}."}

    pogoci = walk_forward(istorija)
    pogoci_num = num_lotto.walk_forward(istorija, MIN_START)
    pogoci.update(pogoci_num)
    rez = {m: sazetak_modela(h) for m, h in pogoci.items()}
    p_perm = num_lotto.permutacioni_test(istorija, MIN_START, pogoci_num)
    for m, h in pogoci_num.items():
        od, do = num_lotto.bootstrap(h)
        rez[m].update({"p_perm": _r(p_perm[m], 4), "interval": [_r(od), _r(do)]})
    pogoci_gem = gematrija.walk_forward(istorija, MIN_START)
    p_perm_gem = gematrija.permutacioni_test(istorija, MIN_START, pogoci_gem)
    for m, h in pogoci_gem.items():
        rez[m] = sazetak_modela(h)
        od, do = num_lotto.bootstrap(h)
        rez[m].update({"p_perm": _r(p_perm_gem[m], 4), "interval": [_r(od), _r(do)]})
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
        "redosled": pozicioni_testovi(istorija),
        "entropija": entropija(istorija),
        "num": {
            "verzija": num_lotto.VERZIJA, "modeli": NUM_MODELI,
            "verzija_podataka": num_lotto.otisci(istorija)[-1],
            "prvo_kolo": istorija[0][0], "permutacija": num_lotto.PERMUTACIJA,
            "bootstrap": num_lotto.BOOTSTRAP, "alfa_zagladjivanja": num_lotto.ALFA_ZAGLADJIVANJA,
            "broj_znacajnih": sum(1 for m in NUM_MODELI if rez[m]["znacajno"]),
            "broj_perm_znacajnih": sum(1 for m in NUM_MODELI if rez[m]["p_perm"] <= ALFA),
            "provera": num_lotto.proveri_istoriju(istorija),
        },
        "gem": {
            "verzija": gematrija.VERZIJA, "modeli": GEM_MODELI,
            "vreme_izvlacenja": gematrija.VREME_IZVLACENJA.strftime("%H:%M"),
            "udeo_posle_zalaska": gematrija.udeo_posle_zalaska(istorija),
            "permutacija": gematrija.PERMUTACIJA,
            "broj_znacajnih": sum(1 for m in GEM_MODELI if rez[m]["znacajno"]),
            "broj_perm_znacajnih": sum(1 for m in GEM_MODELI if rez[m]["p_perm"] <= ALFA),
        },
        "predlog": predlog(istorija, kolo_sledeceg, datum_sledeceg, raspored),
    }


# ---------------------------------------------------------------------------
# Predlog za sledeće kolo i raspored budućih kola
# ---------------------------------------------------------------------------

DANI_IZVLACENJA = (1, 4)      # utorak i petak (datetime.weekday: pon = 0)


def procena_sledeceg(istorija, danas=None):
    """Kolo posle poslednjeg unetog i prvi utorak ili petak posle njegovog datuma."""
    poslednji = parsiraj_datum(istorija[-1][1]) if istorija else None
    d = (poslednji or (danas or datetime.date.today()) - datetime.timedelta(days=1)) + datetime.timedelta(days=1)
    while d.weekday() not in DANI_IZVLACENJA:
        d += datetime.timedelta(days=1)
    kolo = istorija[-1][0] + 1 if istorija else 1
    if kolo >= 1_000_000 and d.year > kolo // 1000:
        kolo = d.year * 1000 + 1          # prvo kolo nove godine (GGGG001)
    return kolo, d


def predlog(istorija, kolo=None, datum=None, raspored=None):
    """Šta bi svaki model izabrao za zadato (ili sledeće) kolo.

    Datum: izričito zadat, ili iz rasporeda budućih kola, ili procena (sledeći
    utorak/petak). Bez zadatog kola uzima se prvo kolo iz rasporeda posle
    poslednjeg izvučenog, a ako ga nema, procena.
    """
    raspored = sorted(raspored or [])
    poslednje_kolo = istorija[-1][0] if istorija else 0
    buduca = [(int(k), d) for k, d in raspored if int(k) > poslednje_kolo and parsiraj_datum(d)]
    p_kolo, p_datum = procena_sledeceg(istorija)
    izvor = "uneto"
    d = parsiraj_datum(datum)
    if kolo is None:
        if buduca:
            kolo, rd = buduca[0]
            if not d:
                d, izvor = parsiraj_datum(rd), "raspored"
        else:
            kolo = p_kolo
    if not d:
        iz_rasporeda = dict(buduca).get(int(kolo))
        if iz_rasporeda:
            d, izvor = parsiraj_datum(iz_rasporeda), "raspored"
        else:
            d, izvor = p_datum, "procena"
    n = len(istorija)
    M = _matrica(istorija)
    kum = np.vstack([np.zeros((1, N_BROJEVA), dtype=np.int64), np.cumsum(M, axis=0)])
    poslednje = np.full(N_BROJEVA, -1)
    for i in range(n):
        poslednje[M[i] == 1] = i
    izbori, sk = izbori_za_kolo(n, int(kolo), d.isoformat(), kum, poslednje)
    num = num_lotto.predlog(istorija, int(kolo), d, n + _kola_napred(istorija, int(kolo), raspored))
    izbori.update(num["izbori"])
    gem = gematrija.predlog(d)
    izbori.update(gem["izbori"])
    return {
        "num": num,
        "gem": gem,
        "kontekst": {**kontekst(int(kolo), d.isoformat()),
                     "koren_godine": koren(zbir_cifara(d.year))},
        "izvor_datuma": izvor,
        "buduca_kola": [{"kolo": k, "datum": parsiraj_datum(dd).isoformat()} for k, dd in buduca],
        "izbori": izbori,
        "skorovi": [{**karakteristike_broja(b), "statistika": _r(sk["A"][b - 1], 3),
                     "numerologija": _r(sk["B"][b - 1], 1), "hibrid": _r(sk["C"][b - 1], 3),
                     "ciklusi": _r(sk["D"][b - 1], 3)}
                    for b in BROJEVI],
    }


def _kola_napred(istorija, kolo, raspored):
    """Koliko je kolo `kolo` posle poslednjeg u bazi (1 = sledeće): za redni broj
    izvlačenja u NUM-LOTTO ciklusu. U istoj godini iz numeracije GGGGnnn, preko
    granice godine iz rasporeda budućih kola."""
    if not istorija:
        return 1
    poslednje = istorija[-1][0]
    if kolo >= 1_000_000 and poslednje >= 1_000_000 and kolo // 1000 == poslednje // 1000:
        return max(1, kolo - poslednje)
    if kolo < 1_000_000 and poslednje < 1_000_000:
        return max(1, kolo - poslednje)
    return max(1, sum(1 for k, _d in (raspored or []) if poslednje < int(k) <= kolo))


def _tabela_rasporeda(conn):
    conn.execute("CREATE TABLE IF NOT EXISTS raspored_kola (kolo INTEGER PRIMARY KEY, datum TEXT NOT NULL)")


def raspored_iz_conn(conn):
    _tabela_rasporeda(conn)
    return [(int(r[0]), r[1]) for r in conn.execute("SELECT kolo, datum FROM raspored_kola ORDER BY kolo")]


def citaj_raspored(tekst):
    """Redovi „kolo datum" (razmak, zarez, tab ili ;). Vraća (lista, greške)."""
    out, greske = [], []
    for br, red in enumerate(str(tekst).splitlines(), 1):
        red = red.strip()
        if not red:
            continue
        delovi = [x for x in re.split(r"[\s,;]+", red) if x]
        if len(delovi) < 2 or not delovi[0].isdigit() or not parsiraj_datum(delovi[1]):
            greske.append(f"red {br}: „{red}\" (očekuje se: kolo datum, npr. 2026101 2026-12-16)")
            continue
        out.append((int(delovi[0]), parsiraj_datum(delovi[1]).isoformat()))
    return out, greske


def upisi_raspored(conn, stavke):
    _tabela_rasporeda(conn)
    conn.executemany("INSERT OR REPLACE INTO raspored_kola (kolo, datum) VALUES (?, ?)", stavke)
    conn.commit()
    return len(stavke)


def obrisi_raspored(conn, kolo=None):
    _tabela_rasporeda(conn)
    if kolo is None:
        conn.execute("DELETE FROM raspored_kola")
    else:
        conn.execute("DELETE FROM raspored_kola WHERE kolo = ?", (int(kolo),))
    conn.commit()
