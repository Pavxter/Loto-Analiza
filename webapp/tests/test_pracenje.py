"""Testovi praćenja unapred (webapp/core/pracenje.py).

Pokriveni kriterijumi:
  - tiketi se zapisuju za prvo kolo iz rasporeda kome nije prošao rok (20:00, Beograd),
    jednom: ponovni poziv ne piše ništa; posle roka se prelazi na sledeće kolo uz zaostatak,
  - zapis se ne može izmeniti ni obrisati, a ni upisati posle roka (okidači u bazi),
  - zapisani tiket je isti kao walk-forward tiket Laboratorije za to kolo,
  - ocena posle unosa rezultata: pogoci, tiket zapisan posle stvarnog izvlačenja se ne
    računa, kumulativni rezultat sa Holmom, propuštena kola,
  - heš lanac otkriva naknadnu izmenu baze,
  - nova verzija modela dobija nov zapis za isto kolo, stari ostaje i ocenjuje se odvojeno,
  - SID-1 … SID-7 su isti kao walk-forward tiketi sidara,
  - zamrzavanje: tiketi svih modela na fiksnoj istoriji su isti kao u zapisanom otisku
    (promena pravila bez nove verzije obara test),
  - API rute rade.

Pokretanje:  python -X utf8 -m webapp.tests.test_pracenje
Posle namerne promene modela (uz novu verziju):  ... test_pracenje --osvezi
"""

import datetime
import json
import os
import sqlite3
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from webapp.core import baza, laboratorija as L, pracenje as P, sidra as S  # noqa: E402
from webapp.tests.test_laboratorija import _slucajna  # noqa: E402

ZAMRZNUTO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "podaci", "pracenje_zamrznuto.json")
UTC = datetime.timezone.utc


def _baza(istorija):
    putanja = os.path.join(tempfile.mkdtemp(), "pracenje.db")
    baza.postavi_bazu(putanja)
    conn = baza.konekcija(putanja)
    conn.executemany("INSERT INTO istorijski_rezultati (kolo, datum, b1, b2, b3, b4, b5, b6, b7) "
                     "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", [(k, d, *b) for k, d, b in istorija])
    conn.commit()
    return conn


def _u(d, sat):
    """Trenutak u Beogradu, kao UTC."""
    return datetime.datetime.combine(d, datetime.time(sat), tzinfo=P.ZONA).astimezone(UTC)


def _unesi(conn, kolo, datum, brojevi):
    conn.execute("INSERT INTO istorijski_rezultati (kolo, datum, b1, b2, b3, b4, b5, b6, b7) "
                 "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", (kolo, datum, *brojevi))
    conn.commit()


def _raspored(conn):
    ist = L.istorija_iz_conn(conn)
    L.osvezi_raspored(conn, ist)
    return [(k, L.parsiraj_datum(d)) for k, d in sorted(L.raspored_iz_conn(conn), key=lambda x: x[1])
            if k > ist[-1][0]]


def test_zapis_i_nepromenljivost():
    conn = _baza(_slucajna(300))
    (k1, d1), (k2, d2) = _raspored(conn)[:2]
    z = P.zapisi(conn, _u(d1, 10))
    assert z["zapisano"] == len(P.MODELI) == 28 and z["kolo"] == k1 and z["zaostatak"] == 0, z
    assert P.zapisi(conn, _u(d1, 19))["zapisano"] == 0          # već zapisano
    for upit in ("UPDATE pracenje_tiketi SET b1 = 1", "DELETE FROM pracenje_tiketi"):
        try:
            conn.execute(upit)
            raise AssertionError(upit)
        except sqlite3.DatabaseError as e:
            assert "praćenja" in str(e)
    try:
        conn.execute("INSERT INTO pracenje_tiketi (kolo, datum, model, verzija, zapisano, rok, otisak, prethodni, hes) "
                     "VALUES (1, '2020-01-01', 'A', 'x', '2020-01-02', '2020-01-01', '', '', '')")
        raise AssertionError("upis posle roka")
    except sqlite3.DatabaseError as e:
        assert "pre izvlačenja" in str(e)
    # Posle 20:00 prvo kolo je izgubljeno: sledeće se zapisuje uz zaostatak 1.
    z = P.zapisi(conn, _u(d1, 20))
    assert z["kolo"] == k2 and z["zaostatak"] == 1 and z["zapisano"] == 28, z
    print("test_zapis_i_nepromenljivost: OK")


def test_isto_kao_walk_forward_i_ocena():
    ist = _slucajna(301, seed=11)
    conn = _baza(ist[:300])
    (k1, d1), = _raspored(conn)[:1]
    P.zapisi(conn, _u(d1, 9))
    izvuceno = ist[300][2]
    _unesi(conn, k1, d1.isoformat(), izvuceno)
    puna = L.istorija_iz_conn(conn)
    wf = L.izbori_walk_forward(puna, start=len(puna) - 1)
    o = P.oceni(conn)
    kolo = next(x for x in o["kola"] if x["kolo"] == k1)
    for m in ("A", "B", "C", "D", "K"):
        assert kolo["tiketi"][m]["brojevi"] == wf[m][0].tolist(), m
    _osn, T = S.tiketi_walk_forward(puna, start=len(puna) - 1)
    for k, t in enumerate(T[0], 1):
        assert kolo["tiketi"][f"SID-{k}"]["brojevi"] == t.tolist(), k
    for m, t in kolo["tiketi"].items():
        assert t["stanje"] == "oceneno" and t["pogoci"] == len(set(t["brojevi"]) & set(izvuceno)), m
    assert o["broj_ocenjenih_kola"] == 1 and len(o["rezultati"]) == 28 and o["lanac"]["ispravan"]
    assert all(x["kola"] == 1 and "p_holm" in x for x in o["rezultati"])
    # Sledeće kolo zapisano, a rezultat unet sa ranijim datumom (izvučeno pre zapisa): ne računa se.
    (k2, d2), = _raspored(conn)[:1]
    P.zapisi(conn, _u(d2, 9))
    _unesi(conn, k2, (d1 + datetime.timedelta(days=1)).isoformat(), (1, 2, 3, 4, 5, 6, 7))
    o = P.oceni(conn)
    assert o["broj_ocenjenih_kola"] == 1
    assert all(t["stanje"] == "posle roka" for t in next(x for x in o["kola"] if x["kolo"] == k2)["tiketi"].values())
    # Kolo bez zapisa (app nije radio) se vodi kao propušteno.
    _unesi(conn, k2 + 1, (d2 + datetime.timedelta(days=4)).isoformat(), (8, 9, 10, 11, 12, 13, 14))
    assert P.oceni(conn)["propusteno"] == [k2 + 1]
    print("test_isto_kao_walk_forward_i_ocena: OK")


def test_lanac():
    conn = _baza(_slucajna(300))
    (k1, d1), = _raspored(conn)[:1]
    P.zapisi(conn, _u(d1, 9))
    assert P.proveri_lanac(conn)[0]
    conn.execute("DROP TRIGGER pracenje_bez_izmene")           # neko ipak menja bazu ručno
    conn.execute("UPDATE pracenje_tiketi SET b7 = 39 WHERE model = 'B'")
    ok, _n, pokvaren = P.proveri_lanac(conn)
    assert not ok and pokvaren is not None and not P.oceni(conn)["lanac"]["ispravan"]
    print("test_lanac: OK")


def test_nova_verzija():
    conn = _baza(_slucajna(300))
    (k1, d1), = _raspored(conn)[:1]
    P.zapisi(conn, _u(d1, 9))
    stara = P.LAB_VERZIJA
    try:
        P.LAB_VERZIJA = "LAB-739 v1.1"
        z = P.zapisi(conn, _u(d1, 10))
        assert z["zapisano"] == 5, z                             # A–D i K u novoj verziji
    finally:
        P.LAB_VERZIJA = stara
    _unesi(conn, k1, d1.isoformat(), (1, 2, 3, 4, 5, 6, 7))
    o = P.oceni(conn)
    a = [x for x in o["rezultati"] if x["model"] == "A"]
    assert {x["verzija"] for x in a} == {"LAB-739 v1.0", "LAB-739 v1.1"} and len(o["rezultati"]) == 33
    assert len(o["lanac"]) and o["lanac"]["ispravan"]
    print("test_nova_verzija: OK")


def test_vise_kola_unapred():
    """Dvadeset kola zaredom: zapis pre, rezultat posle. Na slučajnim kolima ništa nije značajno."""
    ist = _slucajna(330, seed=5)
    conn = _baza(ist[:300])
    for j in range(300, 330):
        (k, d), = _raspored(conn)[:1]
        assert P.zapisi(conn, _u(d, 12))["zapisano"] == 28
        _unesi(conn, k, d.isoformat(), ist[j][2])
    o = P.oceni(conn)
    assert o["broj_ocenjenih_kola"] == 30 and not o["propusteno"] and o["lanac"]["ispravan"]
    assert o["broj_znacajnih"] == 0 and all(len(x["visak"]) == 30 for x in o["rezultati"])
    json.dumps(o, allow_nan=False)
    print("test_vise_kola_unapred: OK")


def _otisak_modela():
    """Tiketi svih modela za šest kola na fiksnoj slučajnoj istoriji (razne dužine i datumi)."""
    ist = _slucajna(420, seed=739)
    predlozi = []
    for n, d in ((300, "2026-12-18"), (320, "2027-01-05"), (350, "2027-02-27"),
                 (380, "2027-06-11"), (400, "2028-02-29"), (420, "2029-12-25")):
        p = L.predlog(ist[:n], None, d)
        p["izbori"].update(S.izbori_za_pracenje(ist[:n], p["izbori"][S.OSNOVA]))
        predlozi.append(p)
    # Za A–D i skorovi svih 39 brojeva, da se vidi i promena koja ne pomeri tiket.
    skor = {"A": "statistika", "B": "numerologija", "C": "hibrid", "D": "ciklusi"}
    return {m: {"verzija": P.verzija_modela(m),
                "brojevi": [sorted(int(b) for b in p["izbori"][m]) for p in predlozi],
                **({"skorovi": [[s[skor[m]] for s in p["skorovi"]] for p in predlozi]} if m in skor else {})}
            for m in P.MODELI}


def test_zamrznuto(osvezi=False):
    sad = _otisak_modela()
    if osvezi or not os.path.exists(ZAMRZNUTO):
        with open(ZAMRZNUTO, "w", encoding="utf-8") as f:
            json.dump(sad, f, ensure_ascii=False, indent=1)
        print("test_zamrznuto: otisak zapisan")
        return
    with open(ZAMRZNUTO, encoding="utf-8") as f:
        staro = json.load(f)
    for m, s in sad.items():
        assert m in staro, f"{m}: nov model — osveži otisak (--osvezi)"
        if s["verzija"] == staro[m]["verzija"]:
            assert s["brojevi"] == staro[m]["brojevi"] and s.get("skorovi") == staro[m].get("skorovi"), \
                f"{m}: tiketi su se promenili, a verzija ({s['verzija']}) nije — promena modela traži novu verziju"
        else:
            raise AssertionError(f"{m}: nova verzija {s['verzija']} — osveži otisak (--osvezi)")
    print("test_zamrznuto: OK")


def test_api():
    from webapp.core import konfig
    konfig.PUTANJA_BAZE = os.path.join(tempfile.mkdtemp(), "lab.db")
    baza.postavi_bazu()
    # Istorija koja se završava pre nekoliko dana, pa raspored ima buduća kola.
    pocetak = datetime.date.today() - datetime.timedelta(days=int(300 * 3.5) + 3)
    from webapp.tests.test_laboratorija import _datumi, _kolo
    import numpy as np
    r = np.random.default_rng(3)
    conn = baza.konekcija()
    conn.executemany("INSERT INTO istorijski_rezultati (kolo, datum, b1, b2, b3, b4, b5, b6, b7) "
                     "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                     [(_kolo(i, d), d.isoformat(), *(int(b) for b in r.choice(np.arange(1, 40), 7, replace=False)))
                      for i, d in enumerate(_datumi(300, pocetak))])
    conn.commit()
    conn.close()
    from fastapi.testclient import TestClient
    from webapp.api.app import app
    c = TestClient(app)
    d = c.get("/api/pracenje")
    assert d.status_code == 200, d.text
    d = d.json()
    assert d["poslednji_zapis"]["zapisano"] in (0, 28) and d["lanac"]["zapisa"] == 28, d["poslednji_zapis"]
    assert d["broj_ocenjenih_kola"] == 0 and d["kola"][0]["tiketi"]["A"]["stanje"] == "čeka"
    assert c.get("/api/pracenje").json()["poslednji_zapis"]["zapisano"] == 0
    iz = c.get("/api/pracenje/izvoz").json()
    assert len(iz["zapisi"]) == 28 and len(iz["zapisi"][0]["brojevi"]) == 7 and "b1" not in iz["zapisi"][0]
    print("test_api: OK")


def main():
    if "--osvezi" in sys.argv:
        test_zamrznuto(osvezi=True)
        return
    test_zapis_i_nepromenljivost()
    test_isto_kao_walk_forward_i_ocena()
    test_lanac()
    test_nova_verzija()
    test_vise_kola_unapred()
    test_zamrznuto()
    test_api()
    print("\nSVI TESTOVI PRAĆENJA: OK")


if __name__ == "__main__":
    main()
