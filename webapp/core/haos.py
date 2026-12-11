"""Test haosa: da li se niz izvlačenja ponaša kao deterministički haos ili kao šum.

Tri klasična testa iz teorije haosa, svaki poređen sa surogat podacima:

1. **Najveći Ljapunovljev eksponent** (Rosenstein i sar., 1993). Za svaku tačku
   rekonstruisanog prostora traži se najbliži sused (koji nije vremenski blizu) i
   prati kako se rastojanje para menja korak po korak. Kod haosa ln(rastojanja)
   raste linearno, nagib je eksponent. Kod šuma rastojanje „skoči" na prosečno već
   u prvom koraku, pa i šum daje pozitivan nagib. Zato sam broj ne govori ništa:
   gleda se da li je veći nego kod surogata.

2. **Takensova rekonstrukcija i korelaciona dimenzija** (Grassberger–Procaccia).
   Iz jednog niza x(t) prave se vektori (x(t), x(t+τ), …, x(t+(m−1)τ)). Ako sistem
   ima atraktor dimenzije D, procena dimenzije prestaje da raste kada m pređe ~2D
   (zasićenje). Za slučajan niz procena raste zajedno sa m.

3. **Kratkoročno predviđanje metodom najbližih suseda** (Lorenzov „analog").
   Iz prvih 70 % kola uče se putanje; za svako kasnije kolo traže se najsličnija
   stanja u prošlosti i kao prognoza uzima prosek onoga što je posle njih usledilo.
   Kod haosa greška je mala za 1 korak i raste sa horizontom; kod šuma je ista kao
   da se uvek pogađa prosek.

Surogati su isti niz nasumično izmešan: raspodela vrednosti ostaje ista, a
redosled (jedino u čemu bi haos mogao da živi) se briše. Ako se stvarni niz ne
razlikuje od svojih surogata, nema traga determinističke dinamike.

Za poređenje se isti testovi rade i na Henonovoj mapi, poznatom haotičnom
sistemu iste dužine, da se vidi kako bi izgledao pozitivan nalaz.
"""

import functools
import warnings

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform

from webapp.core import mapa

# Koja skalarna veličina iz kola se posmatra kao vremenska serija.
SERIJE = {
    "zbir": "Zbir 7 brojeva",
    "prvi": "Prvi izvučeni broj",
    "najmanji": "Najmanji broj u kolu",
    "najveci": "Najveći broj u kolu",
    "rang": "Rang kombinacije (mesto na Mapi)",
}

DIMENZIJE = (2, 3, 4, 5, 6)      # izbor dimenzije ugrađivanja za Ljapunova i predviđanje
PODRAZUMEVANO_M = 3
M_MAX = 8                        # najveća dimenzija za krivu korelacione dimenzije
KORAKA = 10                      # koliko koraka se prati divergencija suseda
FIT_KORACI = 5                   # nagib se računa na koracima 1..FIT_KORACI
HORIZONTI = (1, 2, 3, 4, 5)
SUSEDA = 5
UDEO_UCENJA = 0.7
BROJ_SUROGATA = 39               # 39 surogata: najmanji mogući p je 1/40 = 0,025
SEED = 20261211
MIN_KOLA = 150
ALFA = 0.05


# ---------------------------------------------------------------------------
# Serije
# ---------------------------------------------------------------------------

def serija(istorija, vrsta):
    """Niz jedne veličine po kolima, hronološki. istorija = [(kolo, brojevi)]."""
    if vrsta not in SERIJE:
        raise ValueError(f"Nepoznata serija: {vrsta}")
    if vrsta == "zbir":
        v = [sum(b) for _k, b in istorija]
    elif vrsta == "prvi":
        v = [b[0] for _k, b in istorija]
    elif vrsta == "najmanji":
        v = [min(b) for _k, b in istorija]
    elif vrsta == "najveci":
        v = [max(b) for _k, b in istorija]
    else:
        v = [mapa.rang(sorted(b)) for _k, b in istorija]
    return np.asarray(v, dtype=float)


def henon(n, a=1.4, b=0.3, prelaz=1000):
    """x-koordinata Henonove mape (klasičan haos, λ ≈ 0,42 po koraku, D2 ≈ 1,2)."""
    x, y = 0.1, 0.1
    out = np.empty(n)
    for i in range(prelaz + n):
        x, y = 1.0 - a * x * x + y, b * x
        if i >= prelaz:
            out[i - prelaz] = x
    return out


def _standardizuj(x):
    s = x.std()
    return (x - x.mean()) / s if s > 0 else x - x.mean()


def ugradi(x, m, tau=1):
    """Takensovi vektori kašnjenja: red i je (x[i], x[i+τ], …, x[i+(m−1)τ])."""
    duzina = len(x) - (m - 1) * tau
    if duzina <= 0:
        return np.empty((0, m))
    return np.stack([x[j * tau: j * tau + duzina] for j in range(m)], axis=1)


# ---------------------------------------------------------------------------
# 1. Ljapunovljev eksponent (Rosenstein)
# ---------------------------------------------------------------------------

def rosenstein(x, m, tau=1, koraka=KORAKA, theiler=None, fit=FIT_KORACI):
    """Prosečan ln rastojanja najbližih suseda posle k koraka i nagib (λ po kolu).

    Sused se ne sme birati iz vremenske okoline (Theilerov prozor), jer bi to
    bila ista putanja, i mora biti na rastojanju > 0 (diskretne vrednosti daju
    identične vektore, a ln 0 nije definisan).
    """
    X = ugradi(_standardizuj(x), m, tau)
    M = len(X) - koraka
    if M < 20:
        return None
    w = theiler if theiler is not None else m * tau
    D = squareform(pdist(X[:M]))
    idx = np.arange(M)
    D[np.abs(idx[:, None] - idx[None, :]) <= w] = np.inf
    D[D == 0] = np.inf
    sused = np.argmin(D, axis=1)
    ima = np.isfinite(D[idx, sused])
    i, j = idx[ima], sused[ima]
    kriva = []
    for k in range(koraka + 1):
        d = np.linalg.norm(X[i + k] - X[j + k], axis=1)
        d = d[d > 0]
        kriva.append(float(np.mean(np.log(d))) if len(d) else float("nan"))
    kriva = np.asarray(kriva)
    # Korak 0 se preskače: tu je rastojanje veštački malo jer je sused izabran kao
    # najbliži, pa bi i šum dao veliki „skok" 0 -> 1. Haos raste i posle toga.
    ks = np.arange(1, fit + 1)
    nagib = float(np.polyfit(ks, kriva[1: fit + 1], 1)[0])
    return {"kriva": kriva, "lambda": nagib, "parova": int(len(i))}


# ---------------------------------------------------------------------------
# 2. Korelaciona dimenzija (Grassberger–Procaccia)
# ---------------------------------------------------------------------------

def korelaciona_dimenzija(x, m_max=M_MAX, tau=1, theiler=None, q_lo=0.005, q_hi=0.05, tacaka=8):
    """Procena D2 za m = 1..m_max: nagib ln C(r) prema ln r.

    C(r) je udeo parova tačaka bližih od r. Opseg r se bira po kvantilima
    rastojanja (0,5 % do 5 % najbližih parova), pa je za svako m uporediv.
    """
    z = _standardizuj(x)
    dim = []
    for m in range(1, m_max + 1):
        X = ugradi(z, m, tau)
        w = theiler if theiler is not None else m_max * tau
        d = pdist(X)
        # Parovi iz vremenske okoline (Theilerov prozor) se ne broje: to je ista putanja.
        blizu = np.sort(np.concatenate([np.linalg.norm(X[l:] - X[:-l], axis=1) for l in range(1, w + 1)]))
        ukupno = len(d) - len(blizu)
        poz = d[d > 0]
        if ukupno < 100 or len(poz) < 100:
            dim.append(float("nan"))
            continue
        r_lo, r_hi = np.quantile(poz, [q_lo, q_hi])
        d = np.sort(d[d <= r_hi])            # sortira se samo donji rep, ne milion parova
        r = np.unique(np.geomspace(r_lo, r_hi, tacaka))
        C = (np.searchsorted(d, r, side="right") - np.searchsorted(blizu, r, side="right")) / ukupno
        r, C = r[C > 0], C[C > 0]
        if len(np.unique(C)) < 3:
            dim.append(float("nan"))
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")      # diskretne vrednosti daju malo različitih r
            dim.append(float(np.polyfit(np.log(r), np.log(C), 1)[0]))
    return np.asarray(dim)


# ---------------------------------------------------------------------------
# 3. Predviđanje najbližim susedima
# ---------------------------------------------------------------------------

def predvidjanje(x, m, tau=1, horizonti=HORIZONTI, suseda=SUSEDA, udeo=UDEO_UCENJA):
    """Normalizovana greška (NRMSE) prognoze za svaki horizont.

    NRMSE = koren srednje kvadratne greške / std niza u delu za učenje.
    1,0 je greška kad se uvek pogađa prosek; ≈1,41 kad se pogađa nasumično
    izvučena vrednost iz istorije. Ispod 1 znači da prošlost nešto govori o budućnosti.
    """
    n = len(x)
    n_uc = int(n * udeo)
    uc = x[:n_uc]
    mu, s = uc.mean(), uc.std() or 1.0
    z = (x - mu) / s
    X = ugradi(z, m, tau)
    kraj = (m - 1) * tau                       # vektor t „završava" u trenutku t + kraj
    h_max = max(horizonti)
    uc_idx = np.arange(len(X))[np.arange(len(X)) + kraj + h_max < n_uc]
    test_idx = np.arange(len(X))[(np.arange(len(X)) + kraj >= n_uc - 1)
                                 & (np.arange(len(X)) + kraj + h_max < n)]
    if len(uc_idx) <= suseda or len(test_idx) < 10:
        return None
    stablo = cKDTree(X[uc_idx])
    _d, susedi = stablo.query(X[test_idx], k=suseda)
    susedi = uc_idx[susedi]
    greske = []
    for h in horizonti:
        prognoza = z[susedi + kraj + h].mean(axis=1)
        stvarno = z[test_idx + kraj + h]
        greske.append(float(np.sqrt(np.mean((prognoza - stvarno) ** 2))))
    return {"nrmse": np.asarray(greske), "test_kola": int(len(test_idx))}


# ---------------------------------------------------------------------------
# Ceo test: stvarni niz naspram surogata
# ---------------------------------------------------------------------------

def _pojas(niz):
    """Srednja vrednost i opseg 5–95 % po kolonama (surogati u redovima)."""
    a = np.asarray(niz, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # kolona bez ijedne procene ostaje null
        return {
            "prosek": np.nanmean(a, axis=0).tolist(),
            "od": np.nanquantile(a, 0.05, axis=0).tolist(),
            "do": np.nanquantile(a, 0.95, axis=0).tolist(),
        }


def _p_vece(stvarno, surogati):
    """Rang-test: koliki je udeo surogata bar ovako velikih (stvarni se broji kao jedan)."""
    s = np.asarray(surogati)
    return float((1 + np.sum(s >= stvarno)) / (len(s) + 1))


def _p_manje(stvarno, surogati):
    s = np.asarray(surogati)
    return float((1 + np.sum(s <= stvarno)) / (len(s) + 1))


def _broj(v, dec=4):
    """JSON ne trpi NaN: nedefinisana procena ide kao null."""
    return round(float(v), dec) if np.isfinite(v) else None


def _lista(a):
    return [_broj(v) for v in a]


def ceo_test(x, m=PODRAZUMEVANO_M, broj_surogata=BROJ_SUROGATA, seed=SEED):
    """Sva tri testa nad nizom x i nad `broj_surogata` izmešanih kopija."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    surogati = [rng.permutation(x) for _ in range(broj_surogata)]

    # 1. Ljapunov
    ro = rosenstein(x, m)
    ro_s = [rosenstein(s, m) for s in surogati]
    lam_s = [r["lambda"] for r in ro_s]
    ljapunov = {
        "m": m,
        "koraci": list(range(KORAKA + 1)),
        "fit_koraci": FIT_KORACI,
        "kriva": _lista(ro["kriva"]),
        "surogati": {k: _lista(v) for k, v in _pojas([r["kriva"] for r in ro_s]).items()},
        "lambda": _broj(ro["lambda"]),
        "lambda_surogati": {"prosek": _broj(np.nanmean(lam_s)),
                            "od": _broj(np.nanquantile(lam_s, 0.05)),
                            "do": _broj(np.nanquantile(lam_s, 0.95))},
        "p": _p_vece(ro["lambda"], lam_s),
    }
    ljapunov["znacajno"] = ljapunov["p"] <= ALFA

    # 2. Korelaciona dimenzija
    d2 = korelaciona_dimenzija(x)
    d2_s = [korelaciona_dimenzija(s) for s in surogati]
    poslednja_s = [d[-1] for d in d2_s]
    # Zasićenje: na poslednje tri dimenzije kriva gotovo ne raste i ostaje daleko ispod m.
    rast = float(d2[-1] - d2[-3]) if np.all(np.isfinite(d2[-3:])) else float("nan")
    zasicena = bool(np.isfinite(rast) and rast < 0.5 and d2[-1] < 0.6 * M_MAX)
    dimenzija = {
        "m": list(range(1, M_MAX + 1)),
        "d2": _lista(d2),
        "surogati": {k: _lista(v) for k, v in _pojas(d2_s).items()},
        "d2_max_m": _broj(d2[-1], 3),
        "rast_poslednje": _broj(rast, 3),
        "zasicena": zasicena,
        "p": _p_manje(d2[-1], poslednja_s),
    }
    dimenzija["znacajno"] = dimenzija["p"] <= ALFA

    # 3. Predviđanje
    pr = predvidjanje(x, m)
    pr_s = [predvidjanje(s, m) for s in surogati]
    nr_s = [p["nrmse"] for p in pr_s]
    prvi_s = [p[0] for p in nr_s]
    predv = {
        "m": m,
        "horizonti": list(HORIZONTI),
        "suseda": SUSEDA,
        "test_kola": pr["test_kola"],
        "nrmse": _lista(pr["nrmse"]),
        "surogati": {k: _lista(v) for k, v in _pojas(nr_s).items()},
        "prosek_pogadjanje": 1.0,
        "nasumicno_pogadjanje": round(float(np.sqrt(2)), 4),
        "p": _p_manje(pr["nrmse"][0], prvi_s),
    }
    predv["znacajno"] = predv["p"] <= ALFA

    broj_znacajnih = int(ljapunov["znacajno"]) + int(dimenzija["znacajno"]) + int(predv["znacajno"])
    return {
        "n": int(len(x)),
        "broj_surogata": broj_surogata,
        "alfa": ALFA,
        "ljapunov": ljapunov,
        "dimenzija": dimenzija,
        "predvidjanje": predv,
        "broj_znacajnih": broj_znacajnih,
        "haos": broj_znacajnih == 3 and zasicena,
    }


@functools.lru_cache(maxsize=16)
def _henon_test(n, m, broj_surogata, seed):
    """Henonova mapa zavisi samo od dužine, pa se računa jednom."""
    return ceo_test(henon(n), m, broj_surogata, seed)


def analiza(istorija, vrsta="zbir", m=PODRAZUMEVANO_M, broj_surogata=BROJ_SUROGATA, seed=SEED):
    """Test haosa za izvučena kola i, radi poređenja, za Henonovu mapu iste dužine."""
    if m not in DIMENZIJE:
        raise ValueError(f"Dimenzija mora biti jedna od {list(DIMENZIJE)}.")
    x = serija(istorija, vrsta)
    osnova = {
        "serija": vrsta,
        "naziv": SERIJE[vrsta],
        "serije": SERIJE,
        "dimenzije": list(DIMENZIJE),
        "broj_kola": int(len(x)),
        "min_kola": MIN_KOLA,
    }
    if len(x) < MIN_KOLA:
        return {**osnova, "ok": False,
                "poruka": f"Za test haosa treba bar {MIN_KOLA} kola, u bazi ih je {len(x)}."}
    return {
        **osnova,
        "ok": True,
        # Ceo niz, za fazni portret x(t) prema x(t+1) (2-D Takensova rekonstrukcija).
        "niz": [round(float(v), 2) for v in x],
        "henon_niz": [round(float(v), 4) for v in henon(len(x))],
        "loto": ceo_test(x, m, broj_surogata, seed),
        "henon": _henon_test(len(x), m, broj_surogata, seed),
    }
