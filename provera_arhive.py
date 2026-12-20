#!/usr/bin/env python3
"""Nezavisna provera modela na kolima 1985–2011 (PROVERA-ARHIVE v1.0).

Svi modeli su napravljeni i gledani samo na kolima od 2012. Arhiva
podaci/arhiva_1985_2011.csv (1512 kola) zato je nov, neviđen uzorak. Skripta ne
dira loto_baza.db: pravi privremenu bazu samo od arhive i briše je na kraju.

PRAVILA (zapisana pre prvog pokretanja na arhivi; posle toga se ne menjaju):

  1. Modeli, parametri, semena i prvih 50 kola za zagrevanje su isti kao u aplikaciji.
     Ništa se ne podešava. Svaki model vidi samo ranija kola iz arhive.
  2. GLAVNI TEST: svi modeli koji biraju brojeve, u jednoj Holmovoj korekciji:
     20 modela Laboratorije (jednostrano: bar ovoliko pogodaka), metode Prognoze za
     jedan broj i za kombinaciju (dvostrano, kao u aplikaciji) i sekvencijalni
     model (dvostrano). Nasumične kontrole se ne broje. Nalaz je p_holm ≤ 0,05.
  3. SPOREDNI TESTOVI (bubanj): pozicija i koren (14 testova, samo kola sa poznatim
     redosledom), entropija (6), haos na zbiru (3; prag p ≤ 0,05 za svaki, a „haos" samo
     ako su sva tri i zasićenje) i poklapanje učestalosti brojeva u dva perioda
     (korelacija odstupanja 1985–2011 i 2012–2026, 9999 simulacija). Holm unutar grupe.
     Nalaz ovde znači samo „vredi ponoviti", jer grupa ima više.
  4. PONAVLJANJE: nalaz se računa kao potvrđen samo ako isti model i na kolima od 2012.
     ima odstupanje istog znaka i p ≤ 0,05 bez korekcije.
  5. OSETLJIVOST (opisno): modeli Laboratorije bez kola čiji datum odstupa od ritma
     (datum_u_ritmu=0), i zbir pogodaka iz oba perioda.
  6. Popularnost kombinacija se ne radi: za kola pre 2012. nema broja dobitnika.

Poznato pre pokretanja: učestalosti brojeva u arhivi su pri njenom čitanju već
proverene i izgledaju ravnomerno (hi-kvadrat p = 0,635). Nijedan model nije pušten.
Ograničenja: arhiva nema službenu potvrdu; sat izvlačenja pre 2012. nije poznat, pa
GEM modeli i ovde uzimaju 20:00.

  python provera_arhive.py --proba     # izmišljena kola: ispravan i namešten bubanj
  python provera_arhive.py             # arhiva; upisuje podaci/provera_arhive.json
"""

import argparse
import csv
import datetime
import json
import os
import sqlite3
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

KOREN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KOREN)

from webapp.core import baza, haos, konfig, prognoza, sekvencijalni  # noqa: E402
from webapp.core import laboratorija as L                            # noqa: E402

VERZIJA = "PROVERA-ARHIVE v1.0"
ARHIVA = os.path.join(KOREN, "podaci", "arhiva_1985_2011.csv")
IZLAZ = os.path.join(KOREN, "podaci", "provera_arhive.json")
ALFA = 0.05
SIMULACIJA = 9999


def ucitaj_arhivu():
    ist, redosled, ritam = [], [], []
    with open(ARHIVA, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            ist.append((int(r["kolo"]), r["datum"], tuple(int(r[f"b{i}"]) for i in range(1, 8))))
            redosled.append(r["redosled_poznat"] == "1")
            ritam.append(r["datum_u_ritmu"] == "1")
    return ist, np.array(redosled), np.array(ritam)


def ucitaj_noviju():
    conn = sqlite3.connect(f"file:{konfig.PUTANJA_BAZE}?mode=ro", uri=True)
    try:
        ist = L.istorija_iz_conn(conn)
    finally:
        conn.close()
    assert ist[0][0] >= 2012001, "u bazi su i kola iz arhive: periodi nisu razdvojeni"
    return ist


def izmisljena(kao, seme, tezine=None):
    """Ista kola i datumi kao `kao`, ali izmišljeni brojevi (tezine = namešten bubanj)."""
    rng = np.random.default_rng(seme)
    w = np.ones(39) if tezine is None else np.asarray(tezine, dtype=float)
    kljuc = rng.exponential(size=(len(kao), 39)) / w       # izvlačenje bez vraćanja
    red = np.argsort(kljuc, axis=1)[:, :7] + 1
    return [(k, d, tuple(int(x) for x in b)) for (k, d, _), b in zip(kao, red)]


# --- poslovi (svaki u svom procesu) ----------------------------------------

def posao_laboratorija(ist):
    r = L.analiza(ist)
    _t, _x, pogoci = L.tiketi_baze(ist)
    return {"rezultati": r["rezultati"], "entropija": r["entropija"],
            "pogoci": {m: h.tolist() for m, h in pogoci.items()}}


def posao_prognoza(ist):
    with tempfile.TemporaryDirectory() as d:
        put = os.path.join(d, "arhiva.db")
        baza.postavi_bazu(put)
        c = baza.konekcija(put)
        try:
            c.executemany("INSERT INTO istorijski_rezultati (kolo, datum, b1, b2, b3, b4, b5, b6, b7) "
                          "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", [(k, dd, *b) for k, dd, b in ist])
            c.commit()
            assert L.istorija_iz_conn(c) == ist
            sekvencijalni.rekonstruisi(c)
            s = sekvencijalni.rezime(c)
            prognoza.retro_bektest(c)
            return {"sekv": {k: s[k] for k in ("n", "k", "ocekivano", "sigma", "z", "p", "zakljucak")},
                    "broj": prognoza.statistika(c, "retro")["metode"],
                    "komb": prognoza.statistika_komb(c, "retro")["metode"]}
        finally:
            c.close()


def posao_haos(ist):
    r = haos.analiza([(k, b) for k, _d, b in ist])["loto"]
    return {"ljapunov_p": r["ljapunov"]["p"], "dimenzija_p": r["dimenzija"]["p"],
            "predvidjanje_p": r["predvidjanje"]["p"], "broj_znacajnih": r["broj_znacajnih"], "haos": r["haos"]}


def ucestalost(ist):
    return np.bincount(np.array([b for *_x, b in ist]).ravel(), minlength=40)[1:]


def poklapanje_ucestalosti(a, b):
    def kor(x, y):
        return float(np.corrcoef(x, y)[0, 1])
    stvarno = kor(ucestalost(a), ucestalost(b))
    # Permutacija brojeva 1..39 u jednom periodu: pod H0 brojevi su ravnopravni.
    rng = np.random.default_rng(L.SEED)
    fa, fb = ucestalost(a), ucestalost(b)
    sim = np.array([kor(rng.permutation(fa), fb) for _ in range(SIMULACIJA)])
    return {"korelacija": round(stvarno, 4), "p": round((1 + int(np.sum(sim >= stvarno))) / (SIMULACIJA + 1), 4)}


# --- sklapanje --------------------------------------------------------------

def glavni(lab, prog):
    """[(grupa, model, n, posmatrano, očekivano, z, p)] za sve modele koji biraju brojeve."""
    t = []
    for m in L.TESTIRANI:
        r = lab["rezultati"][m]
        t.append(("laboratorija", m, r["kola"], r["prosek"], L.MU, r["z"], r["p"]))
    for r in prog["broj"]:
        if not r["metod"].startswith("random"):
            t.append(("jedan broj", r["metod"], r["n"], r["uspesnost"], r["ocekivano"], r["z"], r["p_tacno"]))
    for r in prog["komb"]:
        if "random" not in r["metod"]:
            t.append(("kombinacija", r["metod"], r["n"], r["prosek"], r["ocekivano"], r["z"], r["p_tacno"]))
    s = prog["sekv"]
    t.append(("sekvencijalni", "K", s["n"], s["k"], s["ocekivano"], s["z"], s["p"]))
    out = [dict(zip(("grupa", "model", "n", "posmatrano", "ocekivano", "z", "p"), x)) for x in t]
    for r, ph in zip(out, L.holm([r["p"] for r in out])):
        r["p_holm"] = round(ph, 6)
        r["nalaz"] = ph <= ALFA
    return out


def proveri(ist, redosled, ritam, novija):
    with ProcessPoolExecutor(5) as ex:
        poslovi = {"lab": ex.submit(posao_laboratorija, ist), "prog": ex.submit(posao_prognoza, ist),
                   "haos": ex.submit(posao_haos, ist), "lab2": ex.submit(posao_laboratorija, novija),
                   "prog2": ex.submit(posao_prognoza, novija)}
        r = {k: v.result() for k, v in poslovi.items()}
    a, b = glavni(r["lab"], r["prog"]), glavni(r["lab2"], r["prog2"])
    osetljivost = {}
    dobra = ritam[L.MIN_START:]
    for x, y in zip(a, b):
        assert x["model"] == y["model"]
        x["z_od_2012"], x["p_od_2012"] = y["z"], y["p"]
        x["potvrdjen"] = bool(x["nalaz"] and x["z"] * y["z"] > 0 and y["p"] <= ALFA)
    for m in L.TESTIRANI:
        u, v = r["lab"]["rezultati"][m], r["lab2"]["rezultati"][m]
        o = {"oba_perioda_kola": u["kola"] + v["kola"],
             "oba_perioda_p": round(L.p_bar_ovoliko(u["pogodaka"] + v["pogodaka"], u["kola"] + v["kola"]), 6)}
        if m in r["lab"]["pogoci"]:
            h = np.array(r["lab"]["pogoci"][m])[dobra]
            h = h[h >= 0]
            o.update({"bez_spornih_datuma_kola": len(h),
                      "bez_spornih_datuma_p": round(L.p_bar_ovoliko(int(h.sum()), len(h)), 6)})
        osetljivost[m] = o
    poz = L.pozicioni_testovi([x for x, ok in zip(ist, redosled) if ok])
    ent = r["lab"]["entropija"]
    kontrola = {m: r["lab"]["rezultati"]["K"][m] for m in ("kola", "prosek", "z", "p")}
    return {
        "verzija": VERZIJA, "kola": len(ist), "od": ist[0][1], "do": ist[-1][1],
        "broj_glavnih_testova": len(a), "broj_nalaza": sum(x["nalaz"] for x in a),
        "broj_potvrdjenih": sum(x["potvrdjen"] for x in a), "glavni": a, "kontrola": kontrola,
        "sporedni": {
            "pozicije": {"kola": len([1 for x in redosled if x]), "broj_znacajnih": poz["broj_znacajnih"],
                         "redovi": poz["redovi"]},
            "entropija": {"broj_znacajnih": ent["broj_znacajnih"],
                          "prozori": [{k: v for k, v in p.items() if k not in ("kola", "niz", "pojas")}
                                      for p in ent["prozori"]]},
            "haos": r["haos"],
            "ucestalost_dva_perioda": poklapanje_ucestalosti(ist, novija)},
        "osetljivost": osetljivost,
    }


def ispisi(r):
    print(f"{r['verzija']}: {r['kola']} kola, {r['od']} – {r['do']}")
    print(f"GLAVNI: {r['broj_glavnih_testova']} testova, nalaza {r['broj_nalaza']}, potvrđenih {r['broj_potvrdjenih']}")
    for x in sorted(r["glavni"], key=lambda x: x["p"]):
        print(f"  {x['grupa']:13s} {x['model']:14s} n={x['n']} {x['posmatrano']:.4f} (oček. {x['ocekivano']:.4f}) "
              f"z={x['z']:+.2f} p={x['p']:.4f} holm={x['p_holm']:.3f} | od 2012: z={x['z_od_2012']:+.2f} p={x['p_od_2012']:.4f}")
    print("kontrola K:", r["kontrola"])
    s = r["sporedni"]
    print("pozicije:", s["pozicije"]["broj_znacajnih"], "najmanja p", min(x["p"] for x in s["pozicije"]["redovi"]),
          "holm", min(x["p_holm"] for x in s["pozicije"]["redovi"]))
    print("entropija:", s["entropija"]["broj_znacajnih"],
          [(p["prozor"], p["p_niza"], p["p_kolebanje"], p["p_niza_holm"], p["p_kolebanje_holm"]) for p in s["entropija"]["prozori"]])
    print("haos:", s["haos"])
    print("učestalost u dva perioda:", s["ucestalost_dva_perioda"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proba", action="store_true", help="izmišljena kola umesto arhive")
    arg = ap.parse_args()
    ist, redosled, ritam = ucitaj_arhivu()
    if arg.proba:
        w = np.ones(39)
        w[[4, 17, 32]] = 1.5
        novija = ucitaj_noviju()
        for naziv, t in (("ISPRAVAN BUBANJ", None), ("NAMEŠTEN BUBANJ (5, 18 i 33 imaju težinu 1,5)", w)):
            print("\n===", naziv)
            ispisi(proveri(izmisljena(ist, 1, t), redosled, ritam, izmisljena(novija, 2, t)))
        return
    r = proveri(ist, redosled, ritam, ucitaj_noviju())
    r["pokrenuto"] = datetime.date.today().isoformat()
    with open(IZLAZ, "w", encoding="utf-8") as f:
        json.dump(r, f, ensure_ascii=False, indent=1, default=float)
        f.write("\n")
    ispisi(r)


if __name__ == "__main__":
    main()
