"""Testovi strane „Popularnost kombinacija" (webapp/core/popularnost.py).

Pokriveni kriterijumi:
  - verovatnoće kategorija su tačne hipergeometrijske,
  - šabloni (uzastopni, aritmetički niz, isti završetak, do 31) se dobro broje,
  - na sintetičkim kolima gde igrači precenjuju male brojeve i uzastopne parove
    model to pronalazi, a provera na budućnosti je značajna,
  - kada svi igraju nasumično, provera nije značajna,
  - CSV uvoz u bazu i spajanje sa izvučenim brojevima,
  - API ruta radi nad privremenom bazom.

Pokretanje:  python -X utf8 -m webapp.tests.test_popularnost
"""

import csv
import json
import math
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from webapp.core import popularnost as pop  # noqa: E402


def _sinteticka(n=900, pristrasno=True, seed=3):
    rng = np.random.default_rng(seed)
    w = np.zeros(40)
    if pristrasno:
        w[1:13] = 0.25          # 1–12 igra se više
        w[32:40] = -0.2         # 32–39 manje
    redovi = []
    for i in range(n):
        komb = tuple(sorted(int(b) for b in rng.choice(np.arange(1, 40), 7, replace=False)))
        s = pop.sabloni(komb)
        log_pop = sum(w[b] for b in komb) + (0.15 * s["uzastopni"] if pristrasno else 0)
        if pristrasno:
            log_pop -= 7 * np.mean(w[1:40])
        cena = 50 if i < n // 2 else 100   # cena se menjala: uplata nije broj kombinacija
        N = rng.uniform(4e5, 8e5)
        r = {"kolo": 2013000 + i + 1, "datum": f"2013-01-{(i % 28) + 1:02d}", "redosled": None,
             "uplata": N * cena, "brojevi": komb, "pdf": None}
        for k in pop.KATEGORIJE:
            f = math.exp(log_pop * (k / 7))   # veći preklop → jači efekat popularnosti
            r[f"dob{k}"] = int(rng.poisson(N * pop.P[k] * f))
            r[f"iznos{k}"] = None
        redovi.append(r)
    return redovi


def test_verovatnoce():
    assert abs(sum(pop._verovatnoca(k) for k in range(8)) - 1) < 1e-12
    assert abs(pop.P[7] - 1 / 15380937) < 1e-15
    print("test_verovatnoce: OK")


def test_sabloni():
    s = pop.sabloni((1, 2, 3, 10, 20, 30, 39))
    assert s["uzastopni"] == 2 and s["niz"] == 3 and s["zavrsetak"] == 3 and s["do31"] == 6
    s = pop.sabloni((5, 10, 15, 20, 25, 33, 37))
    assert s["niz"] == 5 and s["uzastopni"] == 0
    print("test_sabloni: OK")


def test_pristrasni_igraci():
    a = pop.analiza(_sinteticka())
    assert a["dovoljno"] and a["radi"], a["provera"]
    t = {x["broj"]: x["efekat"] for x in a["tezine"]}
    assert np.mean([t[b] for b in range(1, 13)]) > np.mean([t[b] for b in range(32, 40)]) + 0.1
    assert a["sabloni"]["uzastopni"] > 0.03
    naj = pop.najredje(a["_beta"], a["_norm"], koliko=3, kandidata=3000, seed=1)
    assert len(naj) == 3 and all(x["ocena"] < 1 for x in naj)
    json.dumps({k: v for k, v in a.items()})
    print(f"test_pristrasni_igraci: OK (rho={a['provera']['model4']['rho']})")


def test_nasumicni_igraci():
    a = pop.analiza(_sinteticka(pristrasno=False, seed=5))
    assert not a["radi"], a["provera"]
    print(f"test_nasumicni_igraci: OK (p={a['provera']['model4']['p']})")


def test_premalo():
    a = pop.analiza(_sinteticka(n=50))
    assert not a["dovoljno"]
    print("test_premalo: OK")


def test_csv_i_baza():
    from webapp.core import baza
    red = _sinteticka(n=250)
    with tempfile.TemporaryDirectory() as d:
        p_csv = os.path.join(d, "d.csv")
        with open(p_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(pop.KOLONE)
            for r in red:
                w.writerow([r["kolo"], r["datum"], "", " ".join(map(str, r["brojevi"])), r["uplata"]] +
                           [x for k in (7, 6, 5, 4, 3) for x in (r[f"dob{k}"], "")] + ["", "", ""])
        p_db = os.path.join(d, "t.db")
        baza.postavi_bazu(p_db)
        conn = baza.konekcija(p_db)
        try:
            for r in red[:200]:
                baza.dodaj_kolo(conn, r["kolo"], r["datum"], list(r["brojevi"]))
            assert pop.uvezi_ako_treba(conn, p_csv) == 250
            assert pop.uvezi_ako_treba(conn, p_csv) == 0
            spojeno = pop.podaci_iz_conn(conn)
            assert len(spojeno) == 250
            assert spojeno[0]["brojevi"] == red[0]["brojevi"]
        finally:
            conn.close()
    print("test_csv_i_baza: OK")


def test_pravi_csv():
    """podaci/loto_dobitnici.csv (službeni izveštaji DLS): oblik i osnovna doslednost."""
    if not os.path.exists(pop.PUTANJA_CSV):
        print("test_pravi_csv: preskočeno (nema CSV-a)")
        return
    red = pop.citaj_csv()
    assert len(red) >= 1500
    kolo = [r["kolo"] for r in red]
    assert kolo == sorted(kolo) and len(set(kolo)) == len(kolo)
    puni = [r for r in red if r["uplata"]]
    assert len(puni) >= len(red) - 5
    for r in puni:
        assert len(set(int(x) for x in r["kombinacija"].split())) == 7, r["kolo"]
        if r["fond_ukupno"]:
            assert abs(r["fond_ukupno"] / r["uplata"] - 0.5) < 0.01, r["kolo"]
    print(f"test_pravi_csv: OK ({len(red)} kola)")


def test_api():
    from webapp.core import baza, konfig
    red = _sinteticka(n=300)
    konfig.PUTANJA_BAZE = os.path.join(tempfile.mkdtemp(), "pop.db")
    pop.PUTANJA_CSV = os.path.join(tempfile.mkdtemp(), "nema.csv")   # ne uvozi pravi CSV iz repoa
    baza.postavi_bazu()
    conn = baza.konekcija()
    for r in red:
        baza.dodaj_kolo(conn, r["kolo"], r["datum"], list(r["brojevi"]))
    pop.uvezi(conn, red)
    conn.close()
    from fastapi.testclient import TestClient
    from webapp.api.app import app
    c = TestClient(app)
    r = c.get("/api/popularnost")
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["dovoljno"] and "_beta" not in j and len(j["kolo_lista"]) == 300
    r = c.get("/api/popularnost/oceni?brojevi=1,2,3,4,5,6,7")
    assert r.status_code == 200 and r.json()["ocena"] > 0, r.text
    assert c.get("/api/popularnost/oceni?brojevi=1,2,3").status_code == 400
    print("test_api: OK")


if __name__ == "__main__":
    test_verovatnoce()
    test_sabloni()
    test_pristrasni_igraci()
    test_nasumicni_igraci()
    test_premalo()
    test_csv_i_baza()
    test_pravi_csv()
    test_api()
    print("Svi testovi popularnosti prošli.")
