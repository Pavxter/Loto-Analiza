"""Testovi SIDRA 7/39 (webapp/core/sidra.py).

Pokriveni kriterijumi:
  - kombinacija sidra = sidro + 6 najčešćih pratilaca, jednaki skorovi nasumično ali
    ponovljivo; SID-k pripada k-tom najmanjem broju osnove,
  - walk-forward ne vidi budućnost (tiket za kolo i ne zavisi od kola ≥ i),
  - ispravan bubanj: glavni test ne nalazi ništa, pogoci po tiketu ≈ 49/39,
  - namešten bubanj (parovi koji idu zajedno): glavni test ga nalazi,
  - predlog i API rade.

Pokretanje:  python -X utf8 -m webapp.tests.test_sidra
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from webapp.core import laboratorija as L, sidra as S  # noqa: E402
from webapp.tests.test_laboratorija import _slucajna, _kolo, _datumi  # noqa: E402


def _namestena(n, seed=3):
    """Bubanj sa parovima: posle izvučenog neparnog a, a+1 dolazi sa verovatnoćom 0,6."""
    r = np.random.default_rng(seed)
    ist = []
    for i, d in enumerate(_datumi(n)):
        b = []
        while len(b) < 7:
            x = int(r.integers(1, 40))
            if x in b:
                continue
            b.append(x)
            par = x + 1 if x % 2 and x < 39 else None
            if par and par not in b and len(b) < 7 and r.random() < 0.6:
                b.append(par)
        ist.append((_kolo(i, d), d.isoformat(), tuple(b)))
    return ist


def test_kombinacija():
    M = np.zeros((4, 39), dtype=int)
    for r, b in enumerate([(1, 2, 3, 4, 5, 6, 7), (1, 2, 3, 8, 9, 10, 11), (1, 2, 12, 13, 14, 15, 16), (2, 3, 4, 20, 21, 22, 23)]):
        M[r, np.array(b) - 1] = 1
    C = S.zajednicka(M)
    assert C[0, 0] == 3 and C[0, 1] == 3 and C[0, 2] == 2
    k = S.kombinacija_sidra(C, 1, 10)
    assert 1 in k and 2 in k and 3 in k and len(set(k)) == 7
    assert k == S.kombinacija_sidra(C, 1, 10), "ponovljivo"
    sve = S.kombinacije([30, 1, 2, 3, 4, 5, 6], C, 10)
    assert sve[0][0] == 1 and 30 in sve[-1], "SID-k = k-ti najmanji broj osnove"


def test_bez_buducnosti():
    ist = _slucajna(160)
    _o, T = S.tiketi_walk_forward(ist)
    izmenjena = ist[:120] + [(k, d, tuple(sorted(np.random.default_rng(k).choice(np.arange(1, 40), 7, replace=False).tolist())))
                             for k, d, _b in ist[120:]]
    _o2, T2 = S.tiketi_walk_forward(izmenjena)
    assert np.array_equal(T[: 120 - L.MIN_START + 1], T2[: 120 - L.MIN_START + 1])


def test_ispravan_i_namesten():
    ist = _slucajna(500)
    r = S.retro(ist, simulacija=199)
    assert r["ok"] and abs(r["po_tiketu"]["stvarno"] - L.MU) < 0.12, r["po_tiketu"]
    assert r["glavni"]["p"] > 0.01, r["glavni"]
    nam = S.retro(_namestena(500), simulacija=199)
    assert nam["glavni"]["p"] <= 0.01 and nam["glavni"]["stvarno"] > S.OCEKIVANO_PRATILACA + 0.2, nam["glavni"]
    assert S.nalaz(nam, nam) is True and S.nalaz(r, nam) is False


def test_predlog_i_pracenje():
    ist = _slucajna(200)
    p = S.predlog(ist, [5, 1, 9, 33, 12, 20, 27])
    assert p["osnova"] == [1, 5, 9, 12, 20, 27, 33] and len(p["sidra"]) == 7
    for s in p["sidra"]:
        assert s["sidro"] in s["kombinacija"] and len(s["pratioci"]) == 6 and len(s["svi"]) == 38
        assert abs(sum(r["zajedno"] for r in s["svi"]) - 6 * s["kola_sa_sidrom"]) == 0
    iz = S.izbori_za_pracenje(ist, p["osnova"])
    assert list(iz) == list(S.MODELI) and iz["SID-1"] == p["sidra"][0]["kombinacija"]


def test_vise_sidara():
    ist = _slucajna(300)
    for sidra in ([22, 15], [1, 2, 3], [4, 9, 14, 20, 31, 39]):
        r = S.vise_sidara(ist, sidra, 5)
        assert r == S.vise_sidara(ist, sidra[::-1], 5), "ponovljivo, redosled unosa nije bitan"
        assert r["kola_sa_svima"] == sum(set(sidra) <= set(b) for _k, _d, b in ist)
        dopune = []
        for p in r["predlozi"]:
            k = p["kombinacija"]
            assert len(set(k)) == 7 and set(sidra) <= set(k) and k == sorted(k)
            dopune += [x["broj"] for x in p["pratioci"]]
        assert len(r["predlozi"]) == 5 and len(set(dopune)) == len(dopune), "dopune se ne ponavljaju"
        proseci = [x["p"] for p in r["predlozi"] for x in p["pratioci"]]
        assert proseci == sorted(proseci, reverse=True)
        x = r["predlozi"][0]["pratioci"][0]
        rucno = np.mean([sum(a in b and x["broj"] in b for _k, _d, b in ist) / sum(a in b for _k, _d, b in ist) for a in sidra])
        assert abs(x["p"] - rucno) < 1e-3
    assert len(S.vise_sidara(ist, [15, 22], 99)["predlozi"]) == 7, "37 brojeva daje najviše 7 predloga po 5"
    for lose in ([15], [15, 15], [0, 5], [5, 40], [1, 2, 3, 4, 5, 6, 7]):
        try:
            S.vise_sidara(ist, lose)
        except ValueError:
            continue
        raise AssertionError(f"mora da odbije {lose}")


def test_api():
    import tempfile
    from fastapi.testclient import TestClient
    from webapp.core import baza, konfig
    d = tempfile.mkdtemp()
    konfig.PUTANJA_BAZE = os.path.join(d, "loto_baza.db")
    baza.postavi_bazu()
    conn = baza.konekcija()
    for k, dd, b in _slucajna(160):
        conn.execute("INSERT INTO istorijski_rezultati (kolo, datum, b1, b2, b3, b4, b5, b6, b7) VALUES (?,?,?,?,?,?,?,?,?)",
                     (k, dd, *b))
    conn.commit()
    conn.close()
    from webapp.api.app import app
    c = TestClient(app)
    r = c.get("/api/sidra?brojevi=1,2,3,4,5,6,7")
    assert r.status_code == 200, r.text
    j = r.json()
    assert len(j["predlog"]["sidra"]) == 7 and j["verzija"] == S.VERZIJA
    r = c.get("/api/sidra?osnova=A&retro=1")
    assert r.status_code == 200 and r.json()["retro"]["glavna"]["ok"] and r.json()["retro"]["arhiva"]["ok"], r.text
    assert c.get("/api/sidra?brojevi=1,2,3").status_code == 400
    r = c.get("/api/sidra/vise?brojevi=15,22&predloga=3")
    assert r.status_code == 200 and len(r.json()["predlozi"]) == 3 and r.json()["kontekst"]["kolo"], r.text
    for lose in ("15", "15,15", "15,40", "a,b"):
        assert c.get("/api/sidra/vise?brojevi=" + lose).status_code == 400, lose


if __name__ == "__main__":
    for ime, f in list(globals().items()):
        if ime.startswith("test_") and callable(f):
            f()
            print("ok", ime)
