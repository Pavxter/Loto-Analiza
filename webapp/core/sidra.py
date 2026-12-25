"""SIDRA 7/39 v1.0: od jedne kombinacije sedam novih, po jedna za svaki njen broj.

Ideja (Goran, 2026-12-20): predložena kombinacija često ima 1–2 pogotka. Svaki od
njenih 7 brojeva posmatramo kao „sidro": ako sidro bude izvučeno, koji brojevi iz
istorije najčešće izlaze ZAJEDNO sa njim u istom kolu? Sidro + 6 takvih pratilaca
čine novu kombinaciju, pa od jedne kombinacije dobijamo 7.

PRAVILA (zapisana pre prvog pokretanja na pravoj bazi i na arhivi; ne štele se):

  1. Pratilac. Za sidro a i broj j ≠ a: c(a, j) = broj ranijih kola u kojima su
     izvučeni i a i j. Uslovna verovatnoća P(j | a) = c(a, j) / n(a), gde je n(a) broj
     ranijih kola sa sidrom. Kod ispravnog bubnja P(j | a) = 6/38 ≈ 0,158 za svako j,
     pa se uz nju prikazuje i odstupanje z = (c − n·6/38) / √(n·(6/38)·(32/38)).
     Uzima se CELA prošlost (sva kola pre kola za koje se bira), bez prozora i težina,
     jer je razlika mala i treba joj što više kola.
  2. Kombinacija sidra = sidro + 6 brojeva sa najvećim c(a, j). Jednaki se razbijaju
     nasumično, fiksnim semenom po kolu i sidru (SEED, indeks kola, sidro).
  3. Osnova u retro testu i u praćenju unapred: tiket modela A (statistika) za to kolo,
     isti kao u Laboratoriji. Na strani se osnova može izabrati (bilo koji model ili
     sopstvenih 7 brojeva), ali test važi samo za osnovu A. SID-k je kombinacija k-tog
     najmanjeg broja osnove.
  4. Retro (walk-forward) od kola MIN_START = 50: za kolo i i osnova i pratioci vide
     samo kola < i.
  5. GLAVNI TEST (jedan, unapred izabran): kad je sidro izvučeno, koliko njegovih 6
     pratilaca bude izvučeno u istom kolu. Slučaj daje 6·6/38 ≈ 0,947 po izvučenom
     sidru, kako god da su pratioci izabrani. Jednostrana p: Monte Karlo sa istim
     tiketima i 1999 simuliranih ispravnih izvlačenja svakog kola.
     SPOREDNO (opisno, ista simulacija): pogoci po tiketu (slučaj 49/39 ≈ 1,256),
     najbolji od 7 tiketa u kolu i udeo kola sa bar jednim tiketom od 3+ i 4+ pogotka.
  6. NALAZ samo ako je glavni test p ≤ 0,05 na kolima od 2012. I ponovljen (isti smer,
     p ≤ 0,05) na neviđenoj arhivi 1985–2011, gde osnova i pratioci uče samo iz arhive.
  7. Praćenje unapred: SID-1 … SID-7 se zapisuju pre svakog kola kao modeli verzije
     VERZIJA (webapp/core/pracenje.py).

Matematička napomena: koji god broj da je sidro, svaki tiket ima u proseku 49/39
pogodaka, jer bubanj ne zna šta smo izabrali. Glavni test zato ne pita „ima li tiket
više pogodaka", nego jedino što ideja tvrdi: da pratioci češće prate sidro.
"""

import csv
import functools
import os

import numpy as np

from webapp.core import laboratorija as L

VERZIJA = "SIDRA 7/39 v1.0"
OSNOVA = "A"
PRATILACA = 6
SIMULACIJA = 1999
SEED = 20261220
ALFA = 0.05
P0 = PRATILACA / (L.N_BROJEVA - 1)                 # 6/38: P(j | a) kod ispravnog bubnja
OCEKIVANO_PRATILACA = PRATILACA * P0             # 36/38 ≈ 0,947
MODELI = {f"SID-{k}": f"Sidro {k} (pratioci {k}. broja osnove)" for k in range(1, L.IZBOR + 1)}

ARHIVA = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                      "podaci", "arhiva_1985_2011.csv")


# ---------------------------------------------------------------------------
# Pratioci
# ---------------------------------------------------------------------------

def zajednicka(M):
    """C[a, j] = broj kola (redovi M) u kojima su izvučeni i a+1 i j+1; dijagonala = n(a)."""
    M = np.asarray(M, dtype=np.int64)
    return M.T @ M


def _rng(i, sidro):
    return np.random.default_rng([SEED, int(i), int(sidro)])


def kombinacija_sidra(C, sidro, i):
    """Sidro + 6 brojeva koji su najčešće izvučeni zajedno s njim (pravila 1–2)."""
    a = int(sidro) - 1
    skor = C[a].astype(float)
    skor[a] = -np.inf
    red = np.lexsort((_rng(i, sidro).random(L.N_BROJEVA), -skor))
    return sorted([int(sidro), *(int(j) + 1 for j in red[:PRATILACA])])


def kombinacije(osnova, C, i):
    """Sedam kombinacija, redom po sidru (SID-1 = najmanji broj osnove)."""
    return [kombinacija_sidra(C, a, i) for a in sorted(int(b) for b in osnova)]


def _z(c, n):
    s = np.sqrt(n * P0 * (1 - P0))
    return (c - n * P0) / s if s > 0 else 0.0


def detalji(osnova, C, i):
    """Za stranu: za svako sidro pratioci i ceo red uslovnih verovatnoća."""
    rez = []
    for k, a in enumerate(sorted(int(b) for b in osnova), 1):
        n = int(C[a - 1, a - 1])
        komb = kombinacija_sidra(C, a, i)
        red = []
        for j in range(1, L.N_BROJEVA + 1):
            if j == a:
                continue
            c = int(C[a - 1, j - 1])
            red.append({"broj": j, "zajedno": c, "p": L._r(c / n if n else 0.0),
                        "z": L._r(_z(c, n), 2), "izabran": j in komb})
        red.sort(key=lambda x: (-x["zajedno"], not x["izabran"], x["broj"]))
        pratioci = [r for r in red if r["izabran"]]
        rez.append({"model": f"SID-{k}", "sidro": a, "kola_sa_sidrom": n,
                    "kombinacija": komb, "pratioci": pratioci,
                    "prosek_p": L._r(np.mean([r["p"] for r in pratioci])),
                    "svi": red})
    return rez


# ---------------------------------------------------------------------------
# Retro (walk-forward) i Monte Karlo
# ---------------------------------------------------------------------------

def tiketi_walk_forward(istorija, start=L.MIN_START):
    """(osnova k×7, tiketi k×7×7) za kola start..n−1; brojevi 1..39."""
    n = len(istorija)
    M = L._matrica(istorija)
    osnova = L.izbori_walk_forward(istorija, start)[OSNOVA]
    C = zajednicka(M[:start])
    T = np.zeros((max(0, n - start), L.IZBOR, L.IZBOR), dtype=int)
    for i in range(start, n):
        T[i - start] = kombinacije(osnova[i - start], C, i)
        C += np.outer(M[i], M[i])
    return osnova, T


def _mere(X, T, sidra):
    """X: k×39 (0/1) izvučeno, T: k×7×7 brojevi, sidra: k×7 sidro svakog tiketa.
    Mere iz pravila 5."""
    r = np.arange(len(X))[:, None, None]
    H = X[r, T - 1].sum(axis=2)                       # k×7 pogoci po tiketu
    S = X[np.arange(len(X))[:, None], sidra - 1]      # k×7 da li je sidro izvučeno
    pratioci = (H - S)[S == 1]
    najbolji = H.max(axis=1)
    return {
        "pratioci": float(pratioci.mean()) if len(pratioci) else 0.0,
        "dogadjaja": int(S.sum()),
        "po_tiketu": float(H.mean()),
        "najbolji": float(najbolji.mean()),
        "bar3": float(np.mean(najbolji >= 3)),
        "bar4": float(np.mean(najbolji >= 4)),
        "_H": H, "_S": S, "_najbolji": najbolji,
    }


def _simulirana_izvlacenja(k, rng):
    X = np.zeros((k, L.N_BROJEVA), dtype=np.int8)
    izbor = np.argsort(rng.random((k, L.N_BROJEVA)), axis=1)[:, :L.IZBOR]
    X[np.arange(k)[:, None], izbor] = 1
    return X


def retro(istorija, start=L.MIN_START, simulacija=SIMULACIJA):
    """Walk-forward + Monte Karlo (pravila 4–5)."""
    n = len(istorija)
    if n < start + 50:
        return {"ok": False, "poruka": f"Za retro proveru treba bar {start + 50} kola."}
    osnova, T = tiketi_walk_forward(istorija, start)
    sidra = np.sort(osnova, axis=1)
    X = L._matrica(istorija)[start:]
    stv = _mere(X, T, sidra)
    rng = np.random.default_rng([SEED, n, 1])
    kljucevi = ("pratioci", "po_tiketu", "najbolji", "bar3", "bar4")
    sim = {kk: np.empty(simulacija) for kk in kljucevi}
    for s in range(simulacija):
        m = _mere(_simulirana_izvlacenja(len(X), rng), T, sidra)
        for kk in kljucevi:
            sim[kk][s] = m[kk]

    def red(kk, ocekivano):
        v = sim[kk]
        return {"stvarno": L._r(stv[kk]), "ocekivano": L._r(ocekivano if ocekivano is not None else v.mean()),
                "sim_od": L._r(np.quantile(v, 0.025)), "sim_do": L._r(np.quantile(v, 0.975)),
                "p": L._r((1 + np.sum(v >= stv[kk] - 1e-12)) / (1 + simulacija), 4)}

    h_osnove = X[np.arange(len(X))[:, None], osnova - 1].sum(axis=1)
    H = stv["_H"]
    po_kolu = []
    for t in range(max(0, len(X) - 30), len(X)):
        kolo, datum, izv = istorija[start + t]
        po_kolu.append({"kolo": kolo, "datum": str(datum) if datum else None, "izvuceno": sorted(izv),
                        "osnova": osnova[t].tolist(), "pogoci_osnove": int(h_osnove[t]),
                        "tiketi": [{"sidro": int(sidra[t, s]), "brojevi": T[t, s].tolist(),
                                    "pogoci": int(H[t, s])} for s in range(L.IZBOR)]})
    glavni = red("pratioci", OCEKIVANO_PRATILACA)
    return {
        "ok": True, "kola": int(len(X)), "od": istorija[start][0], "do": istorija[-1][0],
        "simulacija": simulacija, "dogadjaja": stv["dogadjaja"],
        "glavni": {**glavni, "znacajno": glavni["p"] <= ALFA},
        "po_tiketu": red("po_tiketu", L.MU),
        "najbolji": red("najbolji", None),
        "bar3": red("bar3", None),
        "bar4": red("bar4", None),
        "osnova_prosek": L._r(h_osnove.mean()),
        "raspodela_najboljeg": np.bincount(stv["_najbolji"], minlength=L.IZBOR + 1).tolist(),
        "po_kolu": po_kolu[::-1],
    }


def ucitaj_arhivu(putanja=ARHIVA):
    ist = []
    if not os.path.exists(putanja):
        return ist
    with open(putanja, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            ist.append((int(r["kolo"]), r["datum"], tuple(int(r[f"b{i}"]) for i in range(1, 8))))
    return ist


@functools.lru_cache(maxsize=2)
def retro_arhive(putanja=ARHIVA):
    ist = ucitaj_arhivu(putanja)
    if not ist:
        return {"ok": False, "poruka": "Arhiva 1985–2011 nije pronađena."}
    return {**retro(ist), "izvor": "arhiva 1985–2011"}


def nalaz(glavna, arhiva):
    """Pravilo 6: nalaz samo uz ponavljanje na arhivi."""
    if not glavna.get("ok"):
        return None
    g = glavna["glavni"]
    a = arhiva.get("glavni") if arhiva.get("ok") else None
    return bool(g["znacajno"] and a and a["znacajno"] and a["stvarno"] > a["ocekivano"])


# ---------------------------------------------------------------------------
# Predlog za sledeće kolo
# ---------------------------------------------------------------------------

def predlog(istorija, osnova):
    """Sedam kombinacija za sledeće kolo iz zadate osnove; pratioci iz cele istorije."""
    osnova = sorted(int(b) for b in osnova)
    C = zajednicka(L._matrica(istorija)) if istorija else np.zeros((L.N_BROJEVA, L.N_BROJEVA), dtype=np.int64)
    return {"osnova": osnova, "kola": len(istorija), "sidra": detalji(osnova, C, len(istorija))}


# ---------------------------------------------------------------------------
# Više sidara zajedno (samo predlog; nije model, ne ulazi u test ni u praćenje)
# ---------------------------------------------------------------------------

MAX_SIDARA = L.IZBOR - 1


def vise_sidara(istorija, sidra, broj_predloga=5):
    """Kombinacije koje sve sadrže svih m zadatih sidara (2–6), sa 7 − m pratilaca.

    Pratioci se rangiraju po proseku P(j | a) preko svih sidara a. Ne rangiraju se po
    broju kola u kojima su SVA sidra i j izašli zajedno, jer je takvih kola premalo
    (za dva sidra ~40 od 1.450, pa ~5 po pratiocu); taj broj se samo prikazuje.
    Predlog 1 uzima prvih 7 − m sa liste, predlog 2 sledećih 7 − m, i tako redom, pa
    predlozi osim sidara nemaju zajedničkih brojeva. Jednaki se razbijaju nasumično,
    fiksnim semenom (SEED, broj kola, sidra).
    """
    sidra = [int(b) for b in sidra]
    if not 2 <= len(sidra) <= MAX_SIDARA:
        raise ValueError(f"treba od 2 do {MAX_SIDARA} sidara")
    if len(set(sidra)) != len(sidra):
        raise ValueError("sidra moraju biti različita")
    if not all(1 <= b <= L.N_BROJEVA for b in sidra):
        raise ValueError(f"sidra moraju biti od 1 do {L.N_BROJEVA}")
    sidra = sorted(sidra)
    ind = np.array(sidra) - 1
    m, po = len(sidra), L.IZBOR - len(sidra)
    M = np.asarray(L._matrica(istorija), dtype=np.int64).reshape(-1, L.N_BROJEVA)
    C = zajednicka(M)
    n = C[ind, ind]
    P = C[ind] / np.maximum(n, 1)[:, None]                 # m×39: P(j | a)
    skor = P.mean(axis=0)
    zajedno = M[:, ind].all(axis=1)                        # kola sa svim sidrima
    sa_svima = M[zajedno].sum(axis=0)
    skor[ind] = -np.inf
    slucaj = np.random.default_rng([SEED, len(M), *sidra]).random(L.N_BROJEVA)
    red = np.lexsort((slucaj, -np.round(skor, 12)))[:L.N_BROJEVA - m]
    broj = max(1, min(int(broj_predloga), len(red) // po))
    predlozi = []
    for k in range(broj):
        izbor = red[k * po:(k + 1) * po]
        predlozi.append({
            "rb": k + 1,
            "kombinacija": sorted(sidra + [int(j) + 1 for j in izbor]),
            "pratioci": [{"broj": int(j) + 1, "p": L._r(skor[j]), "sa_svima": int(sa_svima[j]),
                          "po_sidru": [L._r(x) for x in P[:, j]]} for j in izbor],
        })
    ocekivano = len(M)
    for t in range(m):
        ocekivano *= (L.IZBOR - t) / (L.N_BROJEVA - t)
    return {"sidra": sidra, "kola": len(M), "kola_sa_sidrom": [int(x) for x in n],
            "kola_sa_svima": int(zajedno.sum()), "ocekivano_sa_svima": L._r(ocekivano, 1),
            "predlozi": predlozi}


def izbori_za_pracenje(istorija, izbori_osnove):
    """{SID-k: kombinacija} za praćenje unapred (osnova = tiket modela A)."""
    C = zajednicka(L._matrica(istorija))
    return {f"SID-{k}": t for k, t in enumerate(kombinacije(izbori_osnove, C, len(istorija)), 1)}
