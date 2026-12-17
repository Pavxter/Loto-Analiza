"""Popularnost kombinacija: koje kombinacije ljudi retko igraju.

Šanse za dobitak se ne mogu promeniti. Ali za 5, 6 i 7 pogodaka fond se DELI
među dobitnicima, pa kombinacija koju igra malo ljudi u proseku isplaćuje više.
Trojka i četvorka imaju fiksne iznose i tu popularnost ne menja ništa.

Izvor su službeni izveštaji Državne lutrije Srbije (podaci/loto_dobitnici.csv):
za svako kolo broj dobitaka po kategoriji i ukupna uplata.

Postupak (POPULARNOST v1.0, pravila zaključana pre pokretanja na pravoj bazi;
promena pravila = nova verzija):

1. **Indeks popularnosti kola.** Ako bi svi igrali nasumično, broj dobitaka sa k
   pogodaka bio bi N·P(k), gde je N broj odigranih kombinacija. Cena kombinacije
   se kroz godine menjala, pa se N ne računa iz uplate nego se uplata koristi
   kao izloženost, a nivo se normalizuje klizećom medijanom stope dob_k/uplata
   kroz ±50 susednih kola (bez samog kola). Indeks = ln(posmatrano/očekivano).
   Indeks 0 = tipična kombinacija, +0,7 ≈ dvostruko više dobitnika, −0,7 ≈ upola.
   Koristi se 4 (35 četvorki iz dobitne kombinacije, mnogo dobitnika, mala buka)
   i 5 pogodaka (to je kategorija gde se fond deli).

2. **Model.** Poasonova regresija broja dobitaka na brojeve koji su izvučeni
   (39 težina) i nekoliko šablona (uzastopni brojevi, aritmetički niz, isti
   završetak), sa ridge kaznom LAMBDA i izloženošću iz koraka 1. Težina broja
   pokazuje koliko taj broj podiže ili spušta broj dobitnika.

3. **Provera na budućnosti.** Model se uči na prvih 70 % kola, a ocenjuje na
   poslednjih 30 %: Spirmanova korelacija predviđenog i posmatranog indeksa za
   5 pogodaka. Tek ako je značajna (p < 0,05) ocena kombinacija ima smisla.
   Uz to: test kola podeljena na petine po predviđanju i za svaku petinu stvaran
   broj dobitnika sa 5 u odnosu na tipično (dodato posle prvog pokretanja, kao
   prikaz iste provere; model i pravila nisu menjani).

4. **Ocena kombinacije.** exp(predviđeni log-efekat) normalizovan tako da je
   prosek nasumičnih kombinacija 1. Vrednost 0,6 znači „ovu kombinaciju igra oko
   40 % manje ljudi od tipične". Za 5 pogodaka efekat je jači, pa se ocena za
   peticu dobija kao ocena^nagib5, gde je nagib5 regresija indeksa za 5 na
   predviđanje (opisno, na svim kolima).
"""

import csv
import functools
import math
import os
from itertools import combinations

import numpy as np
from scipy import stats

VERZIJA = "POPULARNOST v1.0"
MAX_BROJ = 39
K = 7
KATEGORIJE = (3, 4, 5, 6, 7)
POLUPROZOR = 50            # klizeća medijana: ±50 kola
LAMBDA = 2.0               # ridge kazna na težine (u jedinicama log-stope)
UDEO_UCENJA = 0.7
MIN_KOLA = 200
BROJ_SLUCAJNIH = 20000     # za normalizaciju ocene (prosek nasumičnih = 1)
SEED = 20261217
ALFA = 0.05

PUTANJA_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "podaci", "loto_dobitnici.csv")

KOLONE = ["kolo", "datum", "redosled", "kombinacija", "uplata_loto",
          "dob7", "iznos7", "dob6", "iznos6", "dob5", "iznos5",
          "dob4", "iznos4", "dob3", "iznos3", "fond_ukupno", "prenos_dzekpot", "pdf"]

SABLONI = {
    "uzastopni": "Parovi uzastopnih brojeva (npr. 12-13)",
    "niz": "Najduži aritmetički niz (npr. 5-10-15-20)",
    "zavrsetak": "Najviše brojeva sa istom poslednjom cifrom",
    "do31": "Brojeva do 31 (datumi)",
}


def _verovatnoca(k):
    return math.comb(K, k) * math.comb(MAX_BROJ - K, K - k) / math.comb(MAX_BROJ, K)


P = {k: _verovatnoca(k) for k in KATEGORIJE}


# ---------------------------------------------------------------------------
# Baza
# ---------------------------------------------------------------------------

def postavi_tabelu(conn):
    if conn.execute("SELECT 1 FROM sqlite_master WHERE name='dobitnici'").fetchone():
        kol = {r[1] for r in conn.execute("PRAGMA table_info(dobitnici)")}
        if "kombinacija" not in kol:
            conn.execute("ALTER TABLE dobitnici ADD COLUMN kombinacija TEXT")
    conn.execute("""CREATE TABLE IF NOT EXISTS dobitnici (
        kolo INTEGER PRIMARY KEY, datum TEXT, redosled TEXT, kombinacija TEXT, uplata REAL,
        dob7 INTEGER, iznos7 REAL, dob6 INTEGER, iznos6 REAL, dob5 INTEGER, iznos5 REAL,
        dob4 INTEGER, iznos4 REAL, dob3 INTEGER, iznos3 REAL,
        fond_ukupno REAL, prenos_dzekpot REAL, pdf TEXT)""")
    conn.commit()


def _broj(v, tip=float):
    v = (v or "").strip()
    if not v:
        return None
    return tip(float(v.replace(",", ".")))


def citaj_csv(putanja=None):
    """Redovi CSV-a kao rečnici sa brojevima; prazna polja su None."""
    redovi = []
    with open(putanja or PUTANJA_CSV, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            redovi.append({
                "kolo": int(r["kolo"]), "datum": r.get("datum") or None,
                "redosled": (r.get("redosled") or "").strip() or None,
                "kombinacija": (r.get("kombinacija") or "").strip() or None,
                "uplata": _broj(r.get("uplata_loto")),
                **{f"dob{k}": _broj(r.get(f"dob{k}"), int) for k in KATEGORIJE},
                **{f"iznos{k}": _broj(r.get(f"iznos{k}")) for k in KATEGORIJE},
                "fond_ukupno": _broj(r.get("fond_ukupno")),
                "prenos_dzekpot": _broj(r.get("prenos_dzekpot")),
                "pdf": r.get("pdf") or None,
            })
    return redovi


def uvezi(conn, redovi):
    """Upisuje (ili zamenjuje) redove u tabelu dobitnici. Vraća broj upisanih."""
    postavi_tabelu(conn)
    kol = ["kolo", "datum", "redosled", "kombinacija", "uplata"] + \
        [x for k in (7, 6, 5, 4, 3) for x in (f"dob{k}", f"iznos{k}")] + \
        ["fond_ukupno", "prenos_dzekpot", "pdf"]
    conn.executemany(
        f"INSERT OR REPLACE INTO dobitnici ({', '.join(kol)}) VALUES ({', '.join('?' * len(kol))})",
        [tuple(r.get(c) for c in kol) for r in redovi])
    conn.commit()
    return len(redovi)


def uvezi_ako_treba(conn, putanja=None):
    """Ako CSV iz repoa ima kola kojih nema u bazi, uvezi ih. Vraća broj novih."""
    putanja = putanja or PUTANJA_CSV
    postavi_tabelu(conn)
    if not os.path.exists(putanja):
        return 0
    redovi = citaj_csv(putanja)
    ima = {r[0] for r in conn.execute("SELECT kolo FROM dobitnici")}
    novi = [r for r in redovi if r["kolo"] not in ima]
    return uvezi(conn, novi) if novi else 0


def podaci_iz_conn(conn):
    """Redovi sa dobitnicima i izvučenim brojevima, hronološki. Brojevi se uzimaju iz
    službenog izveštaja (kolona kombinacija/redosled); baza je rezerva za stare CSV-ove."""
    postavi_tabelu(conn)
    izv = {int(r[0]): tuple(int(x) for x in r[1:8]) for r in conn.execute(
        "SELECT kolo, b1, b2, b3, b4, b5, b6, b7 FROM istorijski_rezultati")}
    out = []
    for r in conn.execute("SELECT * FROM dobitnici ORDER BY kolo"):
        d = dict(zip([c[0] for c in conn.execute("SELECT * FROM dobitnici LIMIT 0").description], r))
        tekst = d.get("kombinacija") or d.get("redosled")
        br = tuple(int(x) for x in tekst.replace(",", " ").split()) if tekst else izv.get(d["kolo"])
        if not br or len(set(br)) != K or d.get("uplata") in (None, 0):
            continue
        d["brojevi"] = tuple(sorted(br))
        out.append(d)
    return out


# ---------------------------------------------------------------------------
# Šabloni
# ---------------------------------------------------------------------------

def sabloni(komb):
    s = sorted(komb)
    skup = set(s)
    uzastopni = sum(1 for a, b in zip(s, s[1:]) if b - a == 1)
    niz = 2
    for i, j in combinations(range(K), 2):
        d = s[j] - s[i]
        duz, x = 2, s[j] + d
        while x in skup:
            duz, x = duz + 1, x + d
        niz = max(niz, duz)
    zav = np.bincount([b % 10 for b in s], minlength=10).max()
    do31 = sum(1 for b in s if b <= 31)
    return {"uzastopni": uzastopni, "niz": niz, "zavrsetak": int(zav), "do31": do31}


def _x(komb):
    """Vektor osobina: 39 indikatora brojeva + šabloni bez 'do31' (on je već u brojevima)."""
    v = np.zeros(MAX_BROJ + 3)
    for b in komb:
        v[b - 1] = 1.0
    s = sabloni(komb)
    v[MAX_BROJ] = s["uzastopni"]
    v[MAX_BROJ + 1] = s["niz"] - 2
    v[MAX_BROJ + 2] = s["zavrsetak"] - 1
    return v


# ---------------------------------------------------------------------------
# Indeks popularnosti
# ---------------------------------------------------------------------------

def _klizeca_medijana(stopa):
    n = len(stopa)
    out = np.empty(n)
    for i in range(n):
        a, b = max(0, i - POLUPROZOR), min(n, i + POLUPROZOR + 1)
        okolina = np.concatenate([stopa[a:i], stopa[i + 1:b]])
        okolina = okolina[np.isfinite(okolina)]
        out[i] = np.median(okolina) if len(okolina) else np.nan
    return out


def izlozenost(redovi, k):
    """Očekivan broj dobitaka sa k pogodaka za tipičnu kombinaciju, po kolu."""
    upl = np.array([r["uplata"] for r in redovi], float)
    dob = np.array([np.nan if r.get(f"dob{k}") is None else r[f"dob{k}"] for r in redovi], float)
    return upl * _klizeca_medijana(dob / upl), dob


def indeks(redovi, k):
    ocek, dob = izlozenost(redovi, k)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log((dob + 0.5) / ocek)


# ---------------------------------------------------------------------------
# Poasonova regresija sa ridge kaznom (IRLS)
# ---------------------------------------------------------------------------

def poason_ridge(X, y, offset, lam=LAMBDA, iteracija=50):
    """Poasonov GLM sa log-linkom: log μ = offset + a + X·β, ridge na β (ne na a)."""
    n, p = X.shape
    Xa = np.hstack([np.ones((n, 1)), X])
    beta = np.zeros(p + 1)
    beta[0] = np.log(max(y.mean(), 1e-9)) - offset.mean()
    kazna = np.full(p + 1, lam)
    kazna[0] = 0.0
    for _ in range(iteracija):
        eta = offset + Xa @ beta
        mu = np.exp(np.clip(eta, -30, 30))
        z = eta - offset + (y - mu) / mu
        H = (Xa * mu[:, None]).T @ Xa + np.diag(kazna)
        novi = np.linalg.solve(H, (Xa * mu[:, None]).T @ z)
        if np.max(np.abs(novi - beta)) < 1e-8:
            beta = novi
            break
        beta = novi
    return beta[0], beta[1:]


def _fit(redovi, k):
    ocek, dob = izlozenost(redovi, k)
    ok = np.isfinite(ocek) & np.isfinite(dob) & (ocek > 0)
    X = np.array([_x(r["brojevi"]) for r in redovi])
    a, b = poason_ridge(X[ok], dob[ok], np.log(ocek[ok]))
    return a, b


@functools.lru_cache(maxsize=1)
def _slucajne():
    rng = np.random.default_rng(SEED)
    return np.array([_x(tuple(int(v) for v in rng.choice(np.arange(1, MAX_BROJ + 1), K, replace=False)))
                     for _ in range(BROJ_SLUCAJNIH)])


def _normalizator(b):
    return float(np.log(np.mean(np.exp(_slucajne() @ b))))


# ---------------------------------------------------------------------------
# Analiza
# ---------------------------------------------------------------------------

def _f(x, d=4):
    return None if x is None or not np.isfinite(x) else round(float(x), d)


def analiza(redovi):
    n = len(redovi)
    if n < MIN_KOLA:
        return {"verzija": VERZIJA, "dovoljno": False, "kola": n,
                "poruka": f"Potrebno je bar {MIN_KOLA} kola sa podacima o dobitnicima (ima {n})."}

    idx = {k: indeks(redovi, k) for k in (3, 4, 5, 6)}

    # Provera na budućnosti: uči na prvih 70 %, oceni poslednjih 30 %.
    granica = int(n * UDEO_UCENJA)
    provera = {}
    for k in (4, 5):
        _, b = _fit(redovi[:granica], k)
        pred = np.array([_x(r["brojevi"]) @ b for r in redovi[granica:]])
        obs = idx[5][granica:]
        ok = np.isfinite(obs)
        rho, p2 = stats.spearmanr(pred[ok], obs[ok])
        p1 = p2 / 2 if rho > 0 else 1 - p2 / 2   # jednostrano: očekujemo pozitivnu vezu
        provera[f"model{k}"] = {"rho": _f(rho), "p": _f(p1, 6), "kola": int(ok.sum())}
    # Isto, u jeziku isplate: kola sa test dela podeljena na petine po predviđenoj
    # popularnosti i za svaku petinu koliko je dobitnika sa 5 bilo u odnosu na tipično.
    _, b70 = _fit(redovi[:granica], 4)
    pred = np.array([_x(r["brojevi"]) @ b70 for r in redovi[granica:]])
    i5 = idx[5][granica:]
    granice = np.quantile(pred, [0.2, 0.4, 0.6, 0.8])
    grupa = np.digitize(pred, granice)
    petine = [{"petina": j + 1, "kola": int((grupa == j).sum()),
               "dobitnika5": _f(math.exp(np.nanmean(i5[grupa == j])))} for j in range(5)]

    # Glavni model (unapred izabran): uči se na 4 pogotka, ocenjuje na 5.
    glavna = provera["model4"]
    radi = glavna["p"] is not None and glavna["p"] < ALFA and glavna["rho"] > 0

    # Konačni model na svim kolima (4 pogotka: najviše podataka, najmanje buke).
    _, b = _fit(redovi, 4)
    norm = _normalizator(b)
    # Model se uči na 4 pogotka; za 5 pogodaka efekat je jači (više zajedničkih brojeva).
    # Nagib: koliko se log-indeks za 5 menja po jedinici predviđenog log-efekta.
    pred_sve = np.array([_x(r["brojevi"]) @ b for r in redovi])
    ok = np.isfinite(idx[5])
    nagib5 = float(np.polyfit(pred_sve[ok] - pred_sve[ok].mean(), idx[5][ok], 1)[0])
    tezine = [{"broj": i + 1, "efekat": _f(math.exp(b[i]) - 1)} for i in range(MAX_BROJ)]
    sab = {"uzastopni": _f(math.exp(b[MAX_BROJ]) - 1), "niz": _f(math.exp(b[MAX_BROJ + 1]) - 1),
           "zavrsetak": _f(math.exp(b[MAX_BROJ + 2]) - 1)}

    # Veza indeksa i datuma: koliko brojeva do 31 → prosečan indeks (opisno, bez modela).
    po_do31 = {}
    for r, v in zip(redovi, idx[5]):
        if np.isfinite(v):
            po_do31.setdefault(sabloni(r["brojevi"])["do31"], []).append(v)
    do31 = [{"do31": d, "kola": len(v), "indeks5": _f(np.mean(v)), "puta": _f(math.exp(np.mean(v)))}
            for d, v in sorted(po_do31.items())]

    kola = []
    for i, r in enumerate(redovi):
        kola.append({"kolo": r["kolo"], "datum": r["datum"], "brojevi": list(r["brojevi"]),
                     "uplata": r["uplata"], **{f"dob{k}": r.get(f"dob{k}") for k in KATEGORIJE},
                     "iznos5": r.get("iznos5"), "iznos6": r.get("iznos6"),
                     **{f"indeks{k}": _f(idx[k][i]) for k in (3, 4, 5, 6)},
                     "ocena": _f(math.exp(_x(r["brojevi"]) @ b - norm)),
                     "ocena5": _f(math.exp(nagib5 * (_x(r["brojevi"]) @ b - norm)))})

    return {"verzija": VERZIJA, "dovoljno": True, "kola": n,
            "period": [redovi[0]["datum"], redovi[-1]["datum"]],
            "provera": provera, "radi": bool(radi), "alfa": ALFA, "petine": petine,
            "nagib5": _f(nagib5),
            "tezine": tezine, "sabloni": sab, "sabloni_opis": SABLONI, "do31": do31,
            "kolo_lista": kola, "_beta": b.tolist(), "_norm": norm, "_nagib5": nagib5}


def oceni(komb, beta, norm, nagib5=1.0):
    """Relativna popularnost kombinacije (1 = tipična nasumična kombinacija):
    (ocena za 4 pogotka, ocena za 5 pogodaka)."""
    v = float(_x(tuple(komb)) @ np.asarray(beta) - norm)
    return math.exp(v), math.exp(nagib5 * v)


def najredje(beta, norm, koliko=5, kandidata=20000, seed=None, nagib5=1.0):
    """Iz nasumičnih kandidata vrati `koliko` kombinacija sa najmanjom ocenom."""
    rng = np.random.default_rng(seed)
    b = np.asarray(beta)
    kand = [tuple(sorted(int(v) for v in rng.choice(np.arange(1, MAX_BROJ + 1), K, replace=False)))
            for _ in range(kandidata)]
    oc = np.array([_x(c) @ b for c in kand]) - norm
    red = np.argsort(oc)
    out, vidjeno = [], set()
    for i in red:
        if kand[i] in vidjeno:
            continue
        vidjeno.add(kand[i])
        out.append({"brojevi": list(kand[i]), "ocena": _f(math.exp(oc[i])),
                    "ocena5": _f(math.exp(nagib5 * oc[i]))})
        if len(out) == koliko:
            break
    return out
