"""Testovi strane „Test haosa" (webapp/core/haos.py).

Pokriveni kriterijumi:
  - serije se ispravno izvode iz kola (zbir, prvi izvučeni, min, max, rang),
  - Takensovo ugrađivanje daje vektore kašnjenja u pravom redosledu,
  - na Henonovoj mapi (poznat haos) sva tri testa daju pozitivan nalaz:
    λ blizu teorijskih 0,42, korelaciona dimenzija se zasićuje oko 1,2,
    kratkoročna prognoza je mnogo bolja od pogađanja i kvari se sa horizontom,
  - na nezavisnim slučajnim kolima (kao ispravan bubanj) nijedan test ne
    tvrdi haos: dimenzija raste sa m, prognoza ≈ pogađanje proseka,
  - premalo kola daje poruku umesto računa, a odgovor nema NaN (JSON),
  - API ruta radi nad privremenom bazom sa sintetičkim kolima.

Pokretanje:  python -X utf8 -m webapp.tests.test_haos
"""

import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from webapp.core import haos, mapa  # noqa: E402


def _slucajna_kola(n, seed=7):
    r = np.random.default_rng(seed)
    return [(2000001 + i, tuple(int(b) for b in r.choice(np.arange(1, 40), 7, replace=False)))
            for i in range(n)]


def test_serije():
    ist = [(1, (5, 1, 39, 20, 7, 12, 3)), (2, (2, 4, 6, 8, 10, 12, 14))]
    assert haos.serija(ist, "zbir").tolist() == [87, 56]
    assert haos.serija(ist, "prvi").tolist() == [5, 2]
    assert haos.serija(ist, "najmanji").tolist() == [1, 2]
    assert haos.serija(ist, "najveci").tolist() == [39, 14]
    assert haos.serija(ist, "rang").tolist() == [mapa.rang((1, 3, 5, 7, 12, 20, 39)),
                                                 mapa.rang((2, 4, 6, 8, 10, 12, 14))]
    try:
        haos.serija(ist, "nepostojeca")
        raise AssertionError("nepoznata serija mora da bude odbijena")
    except ValueError:
        pass
    print("test_serije: OK")


def test_ugradjivanje():
    X = haos.ugradi(np.arange(6.0), 3, 2)
    assert X.tolist() == [[0, 2, 4], [1, 3, 5]]
    assert haos.ugradi(np.arange(3.0), 5).shape == (0, 5)
    print("test_ugradjivanje: OK")


def test_henon_je_haos():
    t = haos.ceo_test(haos.henon(1400), m=3)
    L, D, P = t["ljapunov"], t["dimenzija"], t["predvidjanje"]
    assert 0.3 < L["lambda"] < 0.55, L["lambda"]                # teorijski ≈ 0,42
    assert L["lambda"] > L["lambda_surogati"]["do"] and L["znacajno"]
    assert all(1.0 < v < 1.5 for v in D["d2"][2:]), D["d2"]     # D2 ≈ 1,2 i ne raste
    assert D["zasicena"] and D["znacajno"]
    assert P["nrmse"][0] < 0.1 and P["znacajno"]
    assert P["nrmse"][-1] > 2 * P["nrmse"][0], "greška mora da raste sa horizontom"
    assert t["haos"] and t["broj_znacajnih"] == 3
    print(f"test_henon_je_haos: OK (λ = {L['lambda']}, D2(8) = {D['d2_max_m']})")


def test_slucajna_kola_nisu_haos():
    ist = _slucajna_kola(1400)
    for vrsta in ("zbir", "prvi"):
        t = haos.ceo_test(haos.serija(ist, vrsta), m=3)
        D, P = t["dimenzija"], t["predvidjanje"]
        assert not D["zasicena"], (vrsta, D["d2"])
        assert D["d2"][-1] > 5, (vrsta, D["d2"])                 # raste uz m, kao šum
        assert all(0.85 < v < 1.3 for v in P["nrmse"]), (vrsta, P["nrmse"])
        assert not t["haos"]
    print("test_slucajna_kola_nisu_haos: OK")


def test_surogati_cuvaju_raspodelu():
    x = haos.serija(_slucajna_kola(300), "zbir")
    s = np.random.default_rng(haos.SEED).permutation(x)
    assert sorted(s.tolist()) == sorted(x.tolist()) and s.tolist() != x.tolist()
    print("test_surogati_cuvaju_raspodelu: OK")


def test_analiza_i_json():
    malo = haos.analiza(_slucajna_kola(haos.MIN_KOLA - 1))
    assert not malo["ok"] and "bar" in malo["poruka"]
    d = haos.analiza(_slucajna_kola(haos.MIN_KOLA), "prvi", 2)
    assert d["ok"] and len(d["niz"]) == haos.MIN_KOLA == len(d["henon_niz"])
    json.dumps(d, allow_nan=False)
    try:
        haos.analiza(_slucajna_kola(200), "zbir", 9)
        raise AssertionError("dimenzija van izbora mora da bude odbijena")
    except ValueError:
        pass
    print("test_analiza_i_json: OK")


def test_api():
    from webapp.core import konfig, baza
    konfig.PUTANJA_BAZE = os.path.join(tempfile.mkdtemp(), "haos.db")
    baza.postavi_bazu()
    conn = baza.konekcija()
    conn.executemany("INSERT INTO istorijski_rezultati (kolo, datum, b1, b2, b3, b4, b5, b6, b7) "
                     "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                     [(k, f"d{k}", *b) for k, b in _slucajna_kola(400)])
    conn.commit()
    conn.close()
    from fastapi.testclient import TestClient
    from webapp.api.app import app
    c = TestClient(app)
    r = c.get("/api/haos?serija=najveci&m=4")
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["ok"] and d["broj_kola"] == 400 and d["loto"]["ljapunov"]["m"] == 4
    assert c.get("/api/haos?serija=xyz").status_code == 400
    assert c.get("/api/haos?m=1").status_code == 400
    print("test_api: OK")


def main():
    test_serije()
    test_ugradjivanje()
    test_henon_je_haos()
    test_slucajna_kola_nisu_haos()
    test_surogati_cuvaju_raspodelu()
    test_analiza_i_json()
    test_api()
    print("\nSVI TESTOVI HAOSA PROSLI [OK]")


if __name__ == "__main__":
    main()
