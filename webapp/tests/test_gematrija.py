"""Testovi GEMATRIJA 7/39 v2.0 (webapp/core/gematrija.py).

Pokriveno:
  - vrednosti slova: standardna, mala i proširena gematrija; primer iz dokumenta
    (100 + 200 + 30 + 17 = 347 → zbir cifara 14, koren 5, mod 39 = 35, mod 10 = 7),
  - zapis datuma: boduju se samo hebrejska slova,
  - hebrejski kalendar: poznati datumi (Roš hašana, Pesah) i pravilo zalaska sunca
    (zimi izvlačenje u 20 h pripada sledećem hebrejskom danu, krajem juna ne),
  - tiket ima 7 različitih brojeva 1–39 i uvek je isti za isti datum,
  - walk-forward se slaže sa predlogom kolo po kolo,
  - na slučajnim kolima nijedan GEM model nije značajan (ni permutacija),
  - pozitivna kontrola: kad je izvlačenje vezano za hebrejski datum, GEM-HEB i
    permutacioni test to nalaze, a GEM-GREG ne,
  - GEM modeli ulaze u Holmovu korekciju Laboratorije i u predlog,
  - v2.0: redna gematrija (Siduri) i Atbash, analiza korelacija daje tačno
    zaključane duplikate, a tiketi modela iz v1.0 se nisu promenili.

Pokretanje:  python -X utf8 -m webapp.tests.test_gematrija
"""

import datetime
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from webapp.core import gematrija as G  # noqa: E402
from webapp.core import laboratorija as L  # noqa: E402
from webapp.tests.test_laboratorija import _slucajna, _datumi, _kolo, SVI  # noqa: E402

D = datetime.date


def test_vrednosti_slova():
    assert G.standardna("קרל") + 17 == 347
    assert G.zbir_cifara(347) == 14 and G.koren(347) == 5 and G.mod39(347) == 35 and 347 % 10 == 7
    assert G.standardna("אבגדהוזחט") == 45 and G.standardna("ת") == 400
    assert G.standardna("ניסן") == 170 and G.prosirena("ניסן") == 820 and G.mala("ניסן") == 17
    assert G.mala("יקרש") == 1 + 1 + 2 + 3
    assert G.standardna("ך") == 20 and G.prosirena("ךםןףץ") == 500 + 600 + 700 + 800 + 900
    # koren male i standardne vrednosti je uvek isti
    for t in ("ז׳ טבת תשפ״ז", "י״ד ניסן תשפ״ה", "ט״ו אדר ב׳ תשפ״ד"):
        assert G.koren(G.mala(t)) == G.koren(G.standardna(t))
    assert G.slova("ט״ו אדר ב׳ תשפ״ד") == "טואדרבתשפד"
    assert G.mod39(39) == 39 and G.mod39(40) == 1 and G.sefira(10) == 10 and G.sefira(347) == 7
    print("test_vrednosti_slova: OK")


def test_kalendar_i_zalazak():
    # 1. tišri 5785 počinje uveče 2.10.2024, 1. tišri 5787 uveče 11.9.2026.
    h = G.hebrejski_datum(D(2024, 10, 2))
    assert (h.year, h.month, h.day) == (5785, 7, 1)
    h = G.hebrejski_datum(D(2026, 9, 11))
    assert (h.year, h.month, h.day) == (5787, 7, 1)
    # Pesah 5785: 15. nisan počinje uveče 12.4.2025; petak 11.4. uveče je 14. nisan.
    h = G.hebrejski_datum(D(2025, 4, 11))
    assert (h.year, h.month, h.day) == (5785, 1, 14)
    # Zimi zalazak oko 16 h: izvlačenje u 20 h je posle zalaska.
    assert G.posle_zalaska(D(2026, 12, 15)) and G.zalazak(D(2026, 12, 15)).hour == 15
    # Krajem juna zalazak u Beogradu je posle 20 h: hebrejski datum je isti dan.
    assert not G.posle_zalaska(D(2026, 6, 23))
    h = G.hebrejski_datum(D(2026, 6, 23))
    assert (h.month, h.day) == (4, 8)
    f = G.karakteristike_datuma(D(2026, 12, 15))
    assert f["zapis"] == "ו׳ טבת תשפ״ז" and f["h_dan"] == 6 and f["h_mesec"] == 10
    assert f["h_standardna"] == 6 + 9 + 2 + 400 + 400 + 300 + 80 + 7
    assert f["g_zbir"] == 1 + 5 + 1 + 2 + 2 + 0 + 2 + 6 and f["g_dan_u_godini"] == 349
    print("test_kalendar_i_zalazak: OK")


def test_tiket():
    for d in _datumi(300):
        t, sk, _f = G.tiketi_za_datum(d)
        for m in G.MODELI:
            izb = t[m]
            assert len(izb) == 7 and len(set(izb.tolist())) == 7 and izb.min() >= 0 and izb.max() <= 38
            # izabrani imaju skor ≥ svih neizabranih
            ostali = np.setdiff1d(np.arange(39), izb)
            assert sk[m][izb].min() >= sk[m][ostali].max()
    a = G.predlog(D(2026, 12, 18))["izbori"]
    b = G.predlog(D(2026, 12, 18))["izbori"]
    assert a == b
    print("test_tiket: OK")


def test_walk_forward_jednak_predlogu():
    ist = _slucajna(160, seed=21)
    h = G.walk_forward(ist, 50)
    for j, i in enumerate(range(50, len(ist))):
        izb = G.predlog(L.parsiraj_datum(ist[i][1]))["izbori"]
        for m in G.MODELI:
            assert h[m][j] == len(set(izb[m]) & set(ist[i][2]))
    print("test_walk_forward_jednak_predlogu: OK")


def test_slucajna_kola():
    a = L.analiza(_slucajna(1200, seed=33), datum_sledeceg="2026-12-18")
    assert all(m in a["testirani"] for m in G.MODELI)
    for m in G.MODELI:
        r = a["rezultati"][m]
        assert not r["znacajno"] and r["p_perm"] > 0.01, (m, r["p_holm"], r["p_perm"])
        assert r["kola"] == 1200 - L.MIN_START and abs(r["prosek"] - L.MU) < 0.1
        assert r["interval"][0] < r["prosek"] < r["interval"][1]
    assert a["gem"]["broj_znacajnih"] == 0 and 0 < a["gem"]["udeo_posle_zalaska"] < 1
    p = a["predlog"]
    assert p["gem"]["datum"]["datum"] == "2026-12-18"
    assert all(p["izbori"][m] == p["gem"]["izbori"][m] for m in G.MODELI)
    json.dumps(a, allow_nan=False)
    print("test_slucajna_kola: OK")


def test_pozitivna_kontrola():
    """Izvlačenje u kome su 3 od 7 brojeva sa korenom hebrejskog dana."""
    r = np.random.default_rng(9)
    ist = []
    for i, d in enumerate(_datumi(700)):
        k = G.koren(G.karakteristike_datuma(d)["h_dan"])
        grupa = [n for n in SVI if G.koren(n) == k]
        tri = r.choice(grupa, 3, replace=False)
        ostatak = r.choice(np.setdiff1d(SVI, tri), 4, replace=False)
        ist.append((_kolo(i, d), d.isoformat(), tuple(int(b) for b in np.concatenate([tri, ostatak]))))
    a = L.analiza(ist)
    R = a["rezultati"]
    assert R["GEM-HEB"]["znacajno"] and R["GEM-HEB"]["p_perm"] <= 0.01, (R["GEM-HEB"]["p_holm"], R["GEM-HEB"]["p_perm"])
    assert not R["GEM-GREG"]["znacajno"] and not R["K"]["znacajno"]
    print("test_pozitivna_kontrola: OK")


def test_v2_siduri_atbash():
    assert G.siduri("אבגדהוזחטיכלמנסעפצקרשת") == sum(range(1, 23))
    assert G.siduri("ן") == G.siduri("נ") == 14 and G.siduri("ת") == 22
    assert G.atbash_zapis("אבג") == "תשר" and G.atbash_zapis("ן") == "ט" and G.atbash_zapis("ט") == "נ"
    assert G.atbash("אב") == 400 + 300
    for c in "אבגדהוזחטיכלמנסעפצקרשת":
        assert G.atbash_zapis(G.atbash_zapis(c)) == c
        assert G.koren(G.siduri(c)) == G.koren(G.standardna(c))       # zato je koren redne duplikat
    f = G.karakteristike_datuma(D(2026, 12, 15))
    assert f["h_siduri"] == G.siduri("ו׳ טבת תשפ״ז") and f["h_atbash"] == G.atbash("ו׳ טבת תשפ״ז")
    print("test_v2_siduri_atbash: OK")


def test_v2_korelacije_i_v1_nepromenjen():
    k = G.korelacije()
    assert k["_duplikati"] == G.DUPLIKATI_HEB2 and k["zadrzano"] == len(G.KARAKTERISTIKE_HEB2) == 18
    json.dumps({a: b for a, b in k.items() if not a.startswith("_")}, allow_nan=False)
    # Tiketi v1.0 (zabeleženi pre uvođenja v2.0) ostaju isti.
    izb = G.predlog(D(2026, 12, 18))["izbori"]
    assert izb["GEM-GREG"] == [1, 2, 12, 18, 22, 28, 32]
    assert izb["GEM-HEB"] == [1, 9, 10, 19, 27, 28, 37]
    assert izb["GEM-OBA"] == [1, 10, 12, 19, 22, 28, 37]
    assert set(G.GRUPE["GEM-HEB2"]).isdisjoint({d for d, _z in G.DUPLIKATI_HEB2})
    print("test_v2_korelacije_i_v1_nepromenjen: OK")


def main():
    test_vrednosti_slova()
    test_kalendar_i_zalazak()
    test_tiket()
    test_walk_forward_jednak_predlogu()
    test_v2_siduri_atbash()
    test_v2_korelacije_i_v1_nepromenjen()
    test_slucajna_kola()
    test_pozitivna_kontrola()
    print("\nSVI TESTOVI GEMATRIJE: OK")


if __name__ == "__main__":
    main()
