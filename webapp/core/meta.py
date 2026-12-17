"""META 7/39, verzija pravila v1.0: meta-model koji uči na greškama ostalih modela.

Ideja (Goran, 2026-12-17): posle svakog kola izmeriti koliko je izvučena kombinacija
odstupila od onoga što su modeli predvideli i tu grešku koristiti za korekciju
sledećeg tiketa. Prethodna kola kod ispravnog bubnja ne nose informaciju o sledećem,
pa je očekivanje da i meta-model ostane na μ = 49/39 ≈ 1,256 pogodaka po kolu. Zato je
ovo test: ako neki model hvata ikakvu slabu pravilnost, meta-model bi trebalo da je
pojača; ako ni on ne nadmaši slučajan izbor, to je jak dokaz da je ni nema.

Sva pravila ispod su zapisana PRE prvog pokretanja na stvarnoj istoriji i ne
podešavaju se prema rezultatu; svaka izmena mora da poveća VERZIJA.

Ulaz: tiketi 18 testiranih modela Laboratorije (A–D, osam NUM-LOTTO režima, šest
GEM modela; slučajna kontrola K nije ulaz). Za kolo i svi ti tiketi su već napravljeni
walk-forward (vide samo kola < i), a meta-model za kolo i vidi samo greške iz kola < i.
Prvo testirano kolo je isto kao kod ostalih (MIN_START); dok nema PROZOR kola grešaka,
koristi se onoliko koliko ih ima (u prvom kolu nijedna, pa su sve težine jednake).
GEM modeli nemaju tiket za kolo bez datuma: tada ne glasaju, a njihova greška za to
kolo je 0.

META-T — težine modela (eksponencijalne težine, „Hedge"):
  višak_m = Σ (pogoci_m − μ) u poslednjih PROZOR = 50 kola
  w_m     ∝ exp(ETA · višak_m),  ETA = 0,25   (svaki pogodak iznad očekivanog množi
            težinu sa e^0,25 ≈ 1,28; model sa +4 pogotka u prozoru ima ~2,7× veću težinu)
  skor(n) = Σ_m w_m · [n je u tiketu modela m];  tiket = 7 brojeva sa najvišim skorom.

META-K — korekcija po brojevima (greška predviđanja po broju):
  p_n(s)  = 7 · (glasovi za n u kolu s) / (svi glasovi u kolu s)
            „predviđena verovatnoća" da n bude izvučen, zbir po n je 7
  r_n(s)  = [n izvučen u kolu s] − p_n(s)          greška (ostatak) za broj n
  skor(n) = p_n(i) + prosek r_n(s) u poslednjih PROZOR = 50 kola
            broj koji modeli stalno precenjuju (r < 0) dobija manju ocenu, broj koji
            potcenjuju veću. Faktor korekcije je 1, bez skaliranja.

Izjednačenja razbija šum sa fiksnim semenom (SEED, indeks kola, model), pa je tiket
za isto kolo uvek isti, i u walk-forward testu i u predlogu za sledeće kolo.

Oba meta-modela ulaze u istu Holmovu korekciju kao ostali testirani modeli.
"""

import numpy as np

VERZIJA = "META-739 v1.0"
N_BROJEVA = 39
IZBOR = 7
PROZOR = 50
ETA = 0.25
SEED = 739739
MU = IZBOR * IZBOR / N_BROJEVA      # 49/39

MODELI = {
    "META-T": "META-T — težine modela po skorašnjim greškama",
    "META-K": "META-K — korekcija brojeva po skorašnjim greškama",
}


def _rng(i, model):
    return np.random.default_rng([SEED, int(i), list(MODELI).index(model)])


def _izaberi(skor, i, model):
    """Indeksi (0..38) sedam brojeva sa najvišim skorom; izjednačenja nasumično, fiksno seme."""
    red = np.lexsort((_rng(i, model).random(N_BROJEVA), -np.round(np.asarray(skor, dtype=float), 12)))
    return np.sort(red[:IZBOR])


def glasovi(tiketi):
    """tiketi: matrica (modeli × 7) indeksa 0..38, red −1 = model ne glasa. Vraća
    matricu (modeli × 39) 0/1."""
    tiketi = np.atleast_2d(tiketi)
    G = np.zeros((len(tiketi), N_BROJEVA))
    ima = tiketi[:, 0] >= 0
    G[np.repeat(np.flatnonzero(ima), IZBOR), tiketi[ima].ravel()] = 1.0
    return G


def predvidjeno(G):
    """p_n = 7 · glasovi_n / svi glasovi (vektor 39, zbir 7); bez glasova ravnomerno."""
    v = G.sum(axis=0)
    s = v.sum()
    return IZBOR * v / s if s > 0 else np.full(N_BROJEVA, IZBOR / N_BROJEVA)


def tezine(visak):
    """Hedge težine iz viška pogodaka po modelu u prozoru (zbir 1)."""
    a = ETA * np.asarray(visak, dtype=float)
    w = np.exp(a - a.max())
    return w / w.sum()


def korak(i, G_sad, visak, ostatak):
    """Tiketi META-T i META-K za kolo sa indeksom i.

    G_sad   — glasovi modela za kolo i (modeli × 39)
    visak   — Σ (pogoci − μ) po modelu u prozoru pre kola i
    ostatak — prosek r_n u prozoru pre kola i (vektor 39; nule ako prozor prazan)
    """
    w = tezine(visak)
    skor_t = w @ G_sad
    skor_k = predvidjeno(G_sad) + ostatak
    return ({"META-T": _izaberi(skor_t, i, "META-T"), "META-K": _izaberi(skor_k, i, "META-K")},
            {"META-T": skor_t, "META-K": skor_k, "tezine": w})


def pokreni(tiketi, X, indeksi):
    """Walk-forward meta-modela.

    tiketi  — {model: matrica (kola × 7) indeksa 0..38, −1 = nema tiketa} za testirana kola
    X       — matrica (testirana kola × 39) izvučenih brojeva 0/1
    indeksi — indeks svakog testiranog kola u istoriji (za seme izjednačenja)

    Vraća tikete meta-modela, pogotke, i istoriju težina META-T.
    """
    modeli = list(tiketi)
    T = np.stack([tiketi[m] for m in modeli], axis=1)          # kola × modeli × 7
    n = len(X)
    pog = np.zeros((n, len(modeli)))                            # greška modela: pogoci − μ
    res = np.zeros((n, N_BROJEVA))                              # r_n po kolu
    izlaz = {m: np.zeros((n, IZBOR), dtype=int) for m in MODELI}
    W = np.zeros((n, len(modeli)))
    for j in range(n):
        G = glasovi(T[j])
        od = max(0, j - PROZOR)
        visak = pog[od:j].sum(axis=0)
        ostatak = res[od:j].mean(axis=0) if j > od else np.zeros(N_BROJEVA)
        izb, sk = korak(indeksi[j], G, visak, ostatak)
        for m in MODELI:
            izlaz[m][j] = izb[m]
        W[j] = sk["tezine"]
        ima = T[j][:, 0] >= 0
        pog[j] = np.where(ima, (G * X[j]).sum(axis=1) - MU, 0.0)
        res[j] = X[j] - predvidjeno(G)
    pogoci = {m: X[np.arange(n)[:, None], izlaz[m]].sum(axis=1).astype(int) for m in MODELI}
    return {"modeli": modeli, "tiketi": izlaz, "pogoci": pogoci, "tezine": W}


def sazetak_tezina(modeli, W):
    """Koliko se META-T kolebao: ko je vodio, koliko puta se lider promenio,
    efektivan broj modela (1 / Σ w²; 18 = sve jednako, 1 = samo jedan model)."""
    if not len(W):
        return {"promena_lidera": 0, "lideri": [], "efektivno": None}
    lider = W.argmax(axis=1)
    promene = int(np.sum(lider[1:] != lider[:-1]))
    ucesce = np.bincount(lider, minlength=len(modeli)) / len(lider)
    red = np.argsort(-ucesce)
    efektivno = 1.0 / np.sum(W ** 2, axis=1)
    return {
        "promena_lidera": promene,
        "lideri": [{"model": modeli[k], "udeo": round(float(ucesce[k]), 4)} for k in red if ucesce[k] > 0][:6],
        "efektivno": round(float(efektivno.mean()), 2),
        "efektivno_min": round(float(efektivno.min()), 2),
        # Težina najjačeg modela kroz vreme, za grafikon (svako kolo).
        "najveca": [round(float(v), 4) for v in W.max(axis=1)],
    }


def predlog(tiketi_prozor, X_prozor, tiketi_sad, i):
    """Tiketi meta-modela za kolo sa indeksom i, iz poslednjih ≤ PROZOR testiranih kola.

    tiketi_prozor — {model: (kola × 7)} indeksi, isti redosled modela kao tiketi_sad
    tiketi_sad    — {model: niz 7 indeksa ili None}
    """
    modeli = list(tiketi_sad)
    k = len(X_prozor)
    pog = np.zeros((k, len(modeli)))
    res = np.zeros((k, N_BROJEVA))
    for j in range(k):
        Tj = np.stack([tiketi_prozor[m][j] for m in modeli])
        G = glasovi(Tj)
        pog[j] = np.where(Tj[:, 0] >= 0, (G * X_prozor[j]).sum(axis=1) - MU, 0.0)
        res[j] = X_prozor[j] - predvidjeno(G)
    T_sad = np.stack([np.asarray(tiketi_sad[m]) if tiketi_sad[m] is not None else np.full(IZBOR, -1)
                      for m in modeli])
    izb, sk = korak(i, glasovi(T_sad), pog.sum(axis=0),
                    res.mean(axis=0) if k else np.zeros(N_BROJEVA))
    w = sk["tezine"]
    red = np.argsort(-w)
    return {
        "verzija": VERZIJA,
        "izbori": {m: [int(b) + 1 for b in izb[m]] for m in MODELI},
        "tezine": [{"model": modeli[r], "tezina": round(float(w[r]), 4),
                    "visak": round(float(pog[:, r].sum()), 2)} for r in red],
        "kola_u_prozoru": k,
        "tabela": [{"broj": n + 1, "META-T": round(float(sk["META-T"][n]), 4),
                    "predvidjeno": round(float(predvidjeno(glasovi(T_sad))[n]), 4),
                    "korekcija": round(float(sk["META-K"][n] - predvidjeno(glasovi(T_sad))[n]), 4),
                    "META-K": round(float(sk["META-K"][n]), 4)} for n in range(N_BROJEVA)],
    }
