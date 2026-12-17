"""NUM-LOTTO 7/39, verzija pravila v0.1: numerološko rangiranje brojeva 1–39.

Implementacija specifikacije „NUM-LOTTO 7/39 — specifikacija algoritma i struktura
programa" (v0.1). Pravila i težine su ovde zaključani unapred; svaka izmena pravila
mora da poveća VERZIJA, da bi se znalo koji skup pravila je dao koji rezultat.
Ništa se ne podešava prema rezultatu testa.

Režimi:
  NUM-PYTH     match_pythagorean
  NUM-CHAL     match_chaldean
  NUM-DIGITAL  digitalni i ciklički indikatori: date_root, draw_cycle, day_cycle, month_root
  NUM-CYCLE    ciklusi 1–9: draw_cycle, day_cycle, month_root
  NUM-MASTER   match_master
  NUM-RULE     svih sedam indikatora, jednake težine: S = 100/7 · Σ match_j
  NUM-HISTORY  istorijske stope uključenja unutar numeroloških kategorija, Beta
               zaglađivanje (alfa = 20, p0 = 7/39), prosek po porodicama
               (digital/ciklus, Pitagorejska, Kaldejska, master)
  NUM-ENSEMBLE prosek percentilskih rangova NUM-RULE i NUM-HISTORY

Podmodeli daju udeo aktiviranih indikatora svoje grupe (0–100), kao NUM-RULE.

Redni broj izvlačenja (sequence_index) je položaj kola u bazi (1 = prvo uneto kolo),
jer zvaničan stalni redni broj nije dostupan: kolo GGGGnnn počinje od 1 svake godine.
Faza draw_cycle zato zavisi od prvog kola u bazi; ono se prikazuje u izveštaju.

Izjednačenja: sedam brojeva sa najvišim skorom; ko je unutar izjednačene grupe na
granici sedmog mesta bira generator sa semenom izvedenim iz datuma predikcije,
verzije algoritma, režima i verzije skupa podataka (otisak svih kola pre ciljnog).
Zato isti eksperiment uvek daje isti tiket, a izmena budućeg kola ne menja raniju
predikciju.

Provera (u laboratorija.analiza): isti walk-forward i ista tačna hipergeometrijska
p-vrednost kao za modele A–D, Holm preko svih testiranih modela, plus:
  - permutacioni test: izvlačenja se nasumično preraspodele po kolima (sastav
    svakog izvlačenja ostaje isti, a datumi i redni brojevi ostaju na mestu) i ceo
    walk-forward se ponovi. Čuva učestalost svakog broja, pa proverava baš vezu
    datum ↔ izvučeni brojevi, a ne samo „vruće" brojeve;
  - bootstrap 95 % interval za prosek pogodaka po kolu.

Numerologija nije potvrđena metoda predviđanja; skor nije verovatnoća dobitka.
"""

import datetime
import hashlib
import string

import numpy as np
from scipy.stats import rankdata

VERZIJA = "NUM-LOTTO-739 v0.1"
N_BROJEVA = 39
IZBOR = 7
ALFA_ZAGLADJIVANJA = 20.0
P0 = IZBOR / N_BROJEVA
GLAVNI = (11, 22, 33)
PERMUTACIJA = 199          # najmanja moguća p = 1/200
BOOTSTRAP = 2000
SEED = 739001

BROJEVI = np.arange(1, N_BROJEVA + 1)

REZIMI = {
    "NUM-PYTH": "NUM-PYTH — Pitagorejski",
    "NUM-CHAL": "NUM-CHAL — Kaldejski",
    "NUM-DIGITAL": "NUM-DIGITAL — digitalni koren",
    "NUM-CYCLE": "NUM-CYCLE — ciklusi 1–9",
    "NUM-MASTER": "NUM-MASTER — 11, 22, 33",
    "NUM-RULE": "NUM-RULE — sedam pravila",
    "NUM-HISTORY": "NUM-HISTORY — istorijska kalibracija",
    "NUM-ENSEMBLE": "NUM-ENSEMBLE — RULE + HISTORY",
}

INDIKATORI = ("date_root", "draw_cycle", "day_cycle", "month_root", "pythagorean", "chaldean", "master")
GRUPE = {
    "NUM-PYTH": ("pythagorean",),
    "NUM-CHAL": ("chaldean",),
    "NUM-DIGITAL": ("date_root", "draw_cycle", "day_cycle", "month_root"),
    "NUM-CYCLE": ("draw_cycle", "day_cycle", "month_root"),
    "NUM-MASTER": ("master",),
    "NUM-RULE": INDIKATORI,
}

# NUM-HISTORY: (kategorija, porodica). Master kategorija postoji samo kad je koren
# datuma glavni broj; inače porodica master dobija neutralno p0.
KATEGORIJE = (
    ("date_root", "digital_cycle"), ("draw_cycle", "digital_cycle"), ("day_cycle", "digital_cycle"),
    ("p_dan", "pyth"), ("p_mesec", "pyth"), ("c_dan", "chal"), ("c_mesec", "chal"),
    ("date_master", "master"),
)
PORODICE = ("digital_cycle", "pyth", "chal", "master")


# ---------------------------------------------------------------------------
# Numerološke funkcije (čiste: isti ulaz → isti izlaz)
# ---------------------------------------------------------------------------

def zbir_cifara(n):
    return sum(int(c) for c in str(abs(int(n))))


def dr(n):
    """Digitalni koren: 1 + (n − 1) mod 9, za 0 vraća 0."""
    n = abs(int(n))
    return 0 if n == 0 else 1 + (n - 1) % 9


def master_root(n):
    """Redukcija cifara koja se zaustavlja na 11, 22 ili 33."""
    x = abs(int(n))
    while x > 9:
        if x in GLAVNI:
            return x
        x = zbir_cifara(x)
    return x


NAZIVI = {
    1: "jedan", 2: "dva", 3: "tri", 4: "četiri", 5: "pet", 6: "šest", 7: "sedam", 8: "osam",
    9: "devet", 10: "deset", 11: "jedanaest", 12: "dvanaest", 13: "trinaest", 14: "četrnaest",
    15: "petnaest", 16: "šesnaest", 17: "sedamnaest", 18: "osamnaest", 19: "devetnaest",
}
for _d, _ime in ((20, "dvadeset"), (30, "trideset")):
    NAZIVI[_d] = _ime
    for _j in range(1, 10):
        if _d + _j <= N_BROJEVA:
            NAZIVI[_d + _j] = f"{_ime} {NAZIVI[_j]}"

DANI = ("ponedeljak", "utorak", "sreda", "četvrtak", "petak", "subota", "nedelja")   # weekday 0..6
MESECI = ("januar", "februar", "mart", "april", "maj", "jun", "jul", "avgust",
          "septembar", "oktobar", "novembar", "decembar")

_TRANSLIT = {"č": "c", "ć": "c", "š": "s", "ž": "z", "đ": "dj"}


def normalizuj(tekst):
    """č/ć→c, š→s, ž→z, đ→dj; ostaju samo slova a–z (lj, nj, dž su obična slova)."""
    t = "".join(_TRANSLIT.get(c, c) for c in str(tekst).lower())
    return "".join(c for c in t if c in string.ascii_lowercase)


PITAGOREJSKA = {c: i % 9 + 1 for i, c in enumerate(string.ascii_lowercase)}
KALDEJSKA = {c: v for v, slova in {1: "aijqy", 2: "bkr", 3: "cgls", 4: "dmt", 5: "ehnx",
                                   6: "uvw", 7: "oz", 8: "fp"}.items() for c in slova}


def slovni_zbir(tekst, tabela):
    return sum(tabela.get(c, 0) for c in normalizuj(tekst))


def p_sum(tekst):
    return slovni_zbir(tekst, PITAGOREJSKA)


def c_sum(tekst):
    return slovni_zbir(tekst, KALDEJSKA)


# ---------------------------------------------------------------------------
# Karakteristike kandidata i datuma
# ---------------------------------------------------------------------------

def karakteristike_broja(n):
    ps, cs, mr = p_sum(NAZIVI[n]), c_sum(NAZIVI[n]), master_root(n)
    return {"broj": int(n), "naziv": NAZIVI[n], "digital_root": dr(n), "master_root": mr,
            "is_master_direct": n in GLAVNI, "is_master_reached": mr in GLAVNI,
            "pythagorean_sum": ps, "pythagorean_root": dr(ps),
            "chaldean_sum": cs, "chaldean_root": dr(cs)}


KANDIDATI = [karakteristike_broja(n) for n in BROJEVI]
_DR = np.array([k["digital_root"] for k in KANDIDATI])
_MR = np.array([k["master_root"] for k in KANDIDATI])
_PR = np.array([k["pythagorean_root"] for k in KANDIDATI])
_CR = np.array([k["chaldean_root"] for k in KANDIDATI])


def karakteristike_datuma(d, redni):
    """d = datetime.date ili None; redni = sequence_index (1 = prvo kolo u bazi)."""
    f = {"sequence_index": int(redni), "draw_cycle": (int(redni) - 1) % 9 + 1, "datum": None}
    if d is None:
        return f
    zbir = zbir_cifara(d.strftime("%Y%m%d"))
    dan, mesec = DANI[d.weekday()], MESECI[d.month - 1]
    f.update({
        "datum": d.isoformat(), "date_digit_sum": zbir, "date_root": dr(zbir), "date_master": master_root(zbir),
        "day_cycle": (d.day - 1) % 9 + 1, "month_root": dr(d.month),
        "naziv_dana": dan, "naziv_meseca": mesec,
        "p_dan": dr(p_sum(dan)), "p_mesec": dr(p_sum(mesec)),
        "c_dan": dr(c_sum(dan)), "c_mesec": dr(c_sum(mesec)),
    })
    return f


def indikatori(f):
    """7 binarnih indikatora za n = 1..39 (rečnik naziv → niz 0/1)."""
    z = np.zeros(N_BROJEVA)
    out = {"draw_cycle": 1.0 * (_DR == f["draw_cycle"])}
    if f.get("datum") is None:
        for k in INDIKATORI:
            out.setdefault(k, z.copy())
        return out
    out["date_root"] = 1.0 * (_DR == f["date_root"])
    out["day_cycle"] = 1.0 * (_DR == f["day_cycle"])
    out["month_root"] = 1.0 * (_DR == f["month_root"])
    out["pythagorean"] = 1.0 * ((_PR == f["p_dan"]) | (_PR == f["p_mesec"]))
    out["chaldean"] = 1.0 * ((_CR == f["c_dan"]) | (_CR == f["c_mesec"]))
    out["master"] = 1.0 * ((f["date_master"] in GLAVNI) & (_MR == f["date_master"]))
    return out


def skorovi_pravila(f):
    """Skor 0–100 za svaki režim pravila (udeo aktiviranih indikatora grupe)."""
    ind = indikatori(f)
    return {m: 100.0 * np.mean([ind[k] for k in g], axis=0) for m, g in GRUPE.items()}


def vrednosti_kategorija(f):
    """Vrednost svake NUM-HISTORY kategorije za datum (0 = nema podatka)."""
    v = []
    for kat, _p in KATEGORIJE:
        x = f.get(kat)
        if kat == "date_master":
            x = GLAVNI.index(x) + 1 if x in GLAVNI else None
        v.append(int(x) if x else 0)
    return v


# ---------------------------------------------------------------------------
# NUM-HISTORY i NUM-ENSEMBLE
# ---------------------------------------------------------------------------

def brojanja_walk_forward(V, D):
    """Za svako kolo t i kategoriju j: N[t, j] = broj kola s < t sa istom vrednošću
    kategorije, C[t, j, n] = koliko puta je broj n izvučen u tim kolima."""
    n = len(D)
    N = np.zeros((n, len(KATEGORIJE)))
    C = np.zeros((n, len(KATEGORIJE), N_BROJEVA))
    for j in range(len(KATEGORIJE)):
        for v in np.unique(V[:, j]):
            if v == 0:
                continue                       # nedostajuća vrednost se ne broji
            idx = np.flatnonzero(V[:, j] == v)
            cs = np.cumsum(D[idx], axis=0)
            C[idx[1:], j] = cs[:-1]
            N[idx, j] = np.arange(len(idx))
    return N, C


def brojanja_cilja(V, D, v):
    """N i C za jedno buduće kolo sa vrednostima kategorija v (vidi sva kola iz D)."""
    N = np.zeros((1, len(KATEGORIJE)))
    C = np.zeros((1, len(KATEGORIJE), N_BROJEVA))
    for j in range(len(KATEGORIJE)):
        if v[j]:
            maska = V[:, j] == v[j]
            N[0, j] = maska.sum()
            C[0, j] = D[maska].sum(axis=0)
    return N, C


def stope(N, C, v):
    """R(n, j, v) = (C + alfa·p0) / (N + alfa), prosek po porodici, pa prosek porodica.
    Vraća (S_history m×39, porodice {ime: m×39})."""
    v = np.atleast_2d(v)
    m = len(v)
    zbir = {p: np.zeros((m, N_BROJEVA)) for p in PORODICE}
    broj = {p: np.zeros((m, 1)) for p in PORODICE}
    for j, (_kat, por) in enumerate(KATEGORIJE):
        ima = (v[:, j] > 0)[:, None]
        R = (C[:, j, :] + ALFA_ZAGLADJIVANJA * P0) / (N[:, j][:, None] + ALFA_ZAGLADJIVANJA)
        zbir[por] += np.where(ima, R, 0.0)
        broj[por] += ima
    porodice = {p: np.where(broj[p] > 0, zbir[p] / np.maximum(broj[p], 1), P0) for p in PORODICE}
    return np.mean([porodice[p] for p in PORODICE], axis=0), porodice


def rang_percentil(s):
    """Rang 0..1 (1 = najviši skor), prosečan rang za izjednačenja; radi po redovima."""
    s = np.atleast_2d(s)
    return (rankdata(s, method="average", axis=1) - 1) / (N_BROJEVA - 1)


def ensemble(s_rule, s_history):
    return (rang_percentil(s_rule) + rang_percentil(s_history)) / 2


# ---------------------------------------------------------------------------
# Seme, otisak skupa podataka i izbor tiketa
# ---------------------------------------------------------------------------

def otisci(istorija):
    """Otisak skupa podataka posle svakog kola: h[0] prazna baza, h[i] = prvih i kola."""
    h = [hashlib.sha256(VERZIJA.encode()).hexdigest()]
    for kolo, datum, b in istorija:
        h.append(hashlib.sha256(f"{h[-1]}|{kolo}|{datum}|{sorted(int(x) for x in b)}".encode()).hexdigest())
    return [x[:12] for x in h]


def seme(datum, kolo, rezim, verzija_podataka):
    kljuc = f"{datum or 'kolo' + str(kolo)}|{VERZIJA}|{rezim}|{verzija_podataka}"
    return int(hashlib.sha256(kljuc.encode()).hexdigest()[:16], 16)


def sum_izjednacenja(datum, kolo, rezim, verzija_podataka):
    return np.random.default_rng(seme(datum, kolo, rezim, verzija_podataka)).random(N_BROJEVA)


def izaberi(skor, kljuc):
    """Indeksi (0..38) sedam brojeva sa najvišim skorom; izjednačenja po šumu. Radi po redovima."""
    skor, kljuc = np.atleast_2d(skor), np.atleast_2d(kljuc)
    red = np.lexsort((kljuc, -np.round(skor, 12)), axis=-1)
    return red[:, :IZBOR]


# ---------------------------------------------------------------------------
# Walk-forward (vektorski, da bi permutacioni test bio izvodljiv)
# ---------------------------------------------------------------------------

def _datum(d):
    from webapp.core.laboratorija import parsiraj_datum
    return parsiraj_datum(d)


def priprema(istorija):
    """Sve što zavisi samo od kola i datuma (ne od izvučenih brojeva)."""
    n = len(istorija)
    oti = otisci(istorija)
    F = [karakteristike_datuma(_datum(d), i + 1) for i, (_k, d, _b) in enumerate(istorija)]
    V = np.array([vrednosti_kategorija(f) for f in F], dtype=int).reshape(n, len(KATEGORIJE))
    pravila = {m: np.zeros((n, N_BROJEVA)) for m in GRUPE}
    for i, f in enumerate(F):
        for m, s in skorovi_pravila(f).items():
            pravila[m][i] = s
    sumovi = {m: np.array([sum_izjednacenja(f["datum"], istorija[i][0], m, oti[i]) for i, f in enumerate(F)])
           .reshape(n, N_BROJEVA) for m in REZIMI}
    # Tiketi režima pravila ne zavise od izvučenih brojeva, pa se računaju jednom.
    izbori = {m: izaberi(pravila[m], sumovi[m]) for m in GRUPE}
    return {"V": V, "pravila": pravila, "sum": sumovi, "izbori": izbori}


def _matrica(istorija):
    D = np.zeros((len(istorija), N_BROJEVA))
    for i, (_k, _d, b) in enumerate(istorija):
        D[i, np.asarray(b, dtype=int) - 1] = 1.0
    return D


def izbori(D, prip, start):
    """Tiket (indeksi 0..38) svakog režima za kola start..n−1; za kolo i koristi se samo D[:i]."""
    n = len(D)
    t = np.arange(start, n)
    if not len(t):
        return {m: np.zeros((0, IZBOR), dtype=int) for m in REZIMI}
    N, C = brojanja_walk_forward(prip["V"], D)
    s_hist, _p = stope(N[t], C[t], prip["V"][t])
    sk = {"NUM-HISTORY": s_hist, "NUM-ENSEMBLE": ensemble(prip["pravila"]["NUM-RULE"][t], s_hist)}
    return {m: prip["izbori"][m][t] if m in GRUPE else izaberi(sk[m], prip["sum"][m][t]) for m in REZIMI}


def pogoci(D, prip, start):
    """Pogoci svakog režima za kola start..n−1; za kolo i koristi se samo D[:i]."""
    t = np.arange(start, len(D))
    return {m: D[t[:, None], izb].sum(axis=1).astype(int) for m, izb in izbori(D, prip, start).items()}


def walk_forward(istorija, start):
    return pogoci(_matrica(istorija), priprema(istorija), start)


def permutacioni_test(istorija, start, uoceno=None, broj=PERMUTACIJA, seed=SEED):
    """p = (1 + #{permutacija sa ≥ pogodaka}) / (broj + 1), za svaki režim."""
    D, prip = _matrica(istorija), priprema(istorija)
    if uoceno is None:
        uoceno = pogoci(D, prip, start)
    obs = {m: int(h.sum()) for m, h in uoceno.items()}
    vece = {m: 0 for m in REZIMI}
    rng = np.random.default_rng([seed, len(istorija)])
    for _ in range(broj):
        h = pogoci(D[rng.permutation(len(D))], prip, start)
        for m in REZIMI:
            vece[m] += int(h[m].sum() >= obs[m])
    return {m: (1 + vece[m]) / (broj + 1) for m in REZIMI}


def bootstrap(h, broj=BOOTSTRAP, seed=SEED):
    """95 % interval za prosek pogodaka po kolu (kola se izvlače sa vraćanjem)."""
    h = np.asarray(h, dtype=float)
    if not len(h):
        return None, None
    rng = np.random.default_rng([seed, len(h)])
    sred = h[rng.integers(0, len(h), size=(broj, len(h)))].mean(axis=1)
    return float(np.quantile(sred, 0.025)), float(np.quantile(sred, 0.975))


# ---------------------------------------------------------------------------
# Provera baze
# ---------------------------------------------------------------------------

def proveri_istoriju(istorija):
    """Označava kola koja ne zadovoljavaju pravila uvoza iz specifikacije (3.3)."""
    problemi, po_kolu, prethodni = [], {}, None
    for kolo, datum, b in istorija:
        b = list(b)
        if len(b) != IZBOR:
            problemi.append((kolo, f"{len(b)} brojeva umesto 7"))
        if any((not isinstance(x, (int, np.integer))) or not 1 <= x <= N_BROJEVA for x in b):
            problemi.append((kolo, "broj van opsega 1–39"))
        if len(set(b)) != len(b):
            problemi.append((kolo, "isti broj dva puta"))
        d = _datum(datum)
        if d is None:
            problemi.append((kolo, "datum nije ispravan"))
        elif prethodni and d < prethodni:
            problemi.append((kolo, "datum raniji od prethodnog kola"))
        if d:
            prethodni = d
        if kolo in po_kolu and po_kolu[kolo] != sorted(b):
            problemi.append((kolo, "isto kolo sa različitim brojevima"))
        po_kolu.setdefault(kolo, sorted(b))
    return {"broj": len(problemi), "primeri": [{"kolo": int(k), "problem": p} for k, p in problemi[:10]]}


# ---------------------------------------------------------------------------
# Predikcija za jedno buduće kolo
# ---------------------------------------------------------------------------

def predlog(istorija, kolo, d, redni):
    """Tiket svakog režima za kolo `kolo` sa datumom d (datetime.date), koje je
    `redni`-to kolo od početka baze. Koristi samo kola iz `istorija`."""
    n = len(istorija)
    oti = otisci(istorija)
    f = karakteristike_datuma(d, redni)
    sk = skorovi_pravila(f)
    D = _matrica(istorija)
    V = np.array([vrednosti_kategorija(karakteristike_datuma(_datum(dd), i + 1))
                  for i, (_k, dd, _b) in enumerate(istorija)], dtype=int).reshape(n, len(KATEGORIJE))
    v = vrednosti_kategorija(f)
    N_kat, C = brojanja_cilja(V, D, v)
    s_hist, porodice = stope(N_kat, C, v)
    sk["NUM-HISTORY"] = s_hist[0]
    sk["NUM-ENSEMBLE"] = ensemble(sk["NUM-RULE"], s_hist)[0]
    izbori, semena = {}, {}
    for m in REZIMI:
        semena[m] = str(seme(f["datum"], kolo, m, oti[n]))
        izb = izaberi(sk[m], sum_izjednacenja(f["datum"], kolo, m, oti[n]))[0]
        izbori[m] = sorted(int(BROJEVI[i]) for i in izb)
    ind = indikatori(f)
    tabela = [{**KANDIDATI[i],
               "pravila": [k for k in INDIKATORI if ind[k][i]],
               **{m: round(float(sk[m][i]), 4) for m in REZIMI},
               **{"porodica_" + p: round(float(porodice[p][0, i]), 4) for p in PORODICE}}
              for i in range(N_BROJEVA)]
    return {
        "verzija": VERZIJA, "verzija_podataka": oti[n],
        "poslednje_kolo": int(istorija[-1][0]) if istorija else None,
        "prvo_kolo": int(istorija[0][0]) if istorija else None,
        "datum": f, "izbori": izbori, "semena": semena,
        "kategorije": [{"kategorija": kat, "vrednost": (f.get(kat) if v[j] else None), "kola": int(N_kat[0, j])}
                       for j, (kat, _p) in enumerate(KATEGORIJE)],
        "tabela": tabela,
    }
