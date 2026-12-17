"""Testovi NUM-LOTTO 7/39 v0.1 (webapp/core/num_lotto.py), poglavlje 16 specifikacije.

Pokriveno:
  - DR(1987) = 7, DR(9) = 9, DR(10) = 1, DR(0) = 0,
  - master_root(29) = 11, master_root(38) = 11, master_root(22) = 22, master_root(19) = 1,
  - svaki broj 1–39 ima tačno jedan srpski naziv; normalizacija slova,
  - slovne tabele daju očekivane vrednosti za poznate reči,
  - ciklusi su uvek 1–9,
  - tiket ima tačno 7 različitih brojeva 1–39; izjednačenja ne favorizuju male brojeve,
  - ista baza, datum, pravila i seme daju isti tiket,
  - nema curenja podataka: izmena budućeg kola ne menja raniju predikciju,
    ni u walk-forwardu ni u predikciji za buduće kolo,
  - NUM-HISTORY: Beta zaglađivanje, prazna istorija daje p0,
  - NUM-ENSEMBLE: percentilski rangovi sa prosečnim rangom za izjednačenja,
  - vektorski walk-forward se slaže sa predikcijom kolo po kolo,
  - na slučajnim kolima nijedan režim nije značajan (ni permutacija), a kad se
    izvlačenje ravna po Pitagorejskom korenu dana/meseca, NUM-PYTH i permutacioni
    test to nalaze,
  - provera baze označava neispravna kola.

Pokretanje:  python -X utf8 -m webapp.tests.test_num_lotto
"""

import datetime
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from webapp.core import num_lotto as N  # noqa: E402
from webapp.core import laboratorija as L  # noqa: E402
from webapp.tests.test_laboratorija import _slucajna, _datumi, _kolo, SVI  # noqa: E402


def test_digitalni_koren_i_master():
    assert N.dr(1987) == 7 and N.dr(9) == 9 and N.dr(10) == 1 and N.dr(0) == 0
    assert N.master_root(29) == 11 and N.master_root(38) == 11 and N.master_root(22) == 22
    assert N.master_root(11) == 11 and N.master_root(33) == 33 and N.master_root(19) == 1
    assert N.dr(29) == 2                                    # DR i master_root se ne mešaju
    k = {x["broj"]: x for x in N.KANDIDATI}
    assert k[11]["is_master_direct"] and k[29]["is_master_reached"] and not k[29]["is_master_direct"]
    assert {n for n in range(1, 40) if k[n]["is_master_reached"]} == {11, 22, 33, 29, 38}
    print("test_digitalni_koren_i_master: OK")


def test_nazivi_i_slova():
    assert sorted(N.NAZIVI) == list(range(1, 40)) and len(set(N.NAZIVI.values())) == 39
    assert N.NAZIVI[21] == "dvadeset jedan" and N.NAZIVI[39] == "trideset devet" and N.NAZIVI[14] == "četrnaest"
    assert N.normalizuj("Četrnaest šest Đak, ž-ć") == "cetrnaestsestdjakzc"
    assert N.normalizuj("dvadeset jedan") == "dvadesetjedan"
    # Pitagorejska: A=1 … I=9, J=1 …; „jedan" = 1+5+4+1+5 = 16 → 7
    assert N.PITAGOREJSKA["a"] == 1 and N.PITAGOREJSKA["i"] == 9 and N.PITAGOREJSKA["j"] == 1
    assert N.PITAGOREJSKA["r"] == 9 and N.PITAGOREJSKA["z"] == 8
    assert N.p_sum("jedan") == 16 and N.KANDIDATI[0]["pythagorean_root"] == 7
    # Kaldejska: nema 9; „sedam" = 3+5+4+1+4 = 17 → 8
    assert 9 not in N.KALDEJSKA.values() and len(N.KALDEJSKA) == 26
    assert N.c_sum("sedam") == 17 and N.KANDIDATI[6]["chaldean_root"] == 8
    assert N.p_sum("utorak") == 3 + 2 + 6 + 9 + 1 + 2 and N.c_sum("petak") == 8 + 5 + 4 + 1 + 2
    print("test_nazivi_i_slova: OK")


def test_ciklusi_i_datum():
    for i in range(1, 200):
        f = N.karakteristike_datuma(datetime.date(2025, 1, 1) + datetime.timedelta(days=i), i)
        for k in ("draw_cycle", "day_cycle", "month_root", "date_root"):
            assert 1 <= f[k] <= 9, (k, f)
    f = N.karakteristike_datuma(datetime.date(2026, 12, 15), 10)
    assert f["date_digit_sum"] == 19 and f["date_root"] == 1 and f["draw_cycle"] == 1
    assert f["day_cycle"] == 6 and f["month_root"] == 3 and f["naziv_dana"] == "utorak"
    # Master datum: 2029-09-29 → 2+0+2+9+0+9+2+9 = 33
    f = N.karakteristike_datuma(datetime.date(2029, 9, 29), 1)
    assert f["date_master"] == 33 and f["date_root"] == 6
    ind = N.indikatori(f)
    assert set(np.flatnonzero(ind["master"]) + 1) == {33}
    f = N.karakteristike_datuma(datetime.date(2026, 3, 29), 1)          # 2+0+2+6+0+3+2+9 = 24
    assert not N.indikatori(f)["master"].any()
    # NUM-RULE = 100/7 · broj aktivnih pravila
    sk = N.skorovi_pravila(N.karakteristike_datuma(datetime.date(2026, 12, 15), 2501))
    ind = N.indikatori(N.karakteristike_datuma(datetime.date(2026, 12, 15), 2501))
    assert np.allclose(sk["NUM-RULE"], 100 / 7 * sum(ind[k] for k in N.INDIKATORI))
    assert all(0 <= s.min() and s.max() <= 100 for s in sk.values())
    print("test_ciklusi_i_datum: OK")


def test_tiket_i_izjednacenja():
    ist = _slucajna(300)
    d = datetime.date(2026, 12, 15)
    a = N.predlog(ist, 2026101, d, 301)
    b = N.predlog(ist, 2026101, d, 301)
    assert a["izbori"] == b["izbori"] and a["semena"] == b["semena"]
    for t in a["izbori"].values():
        assert len(t) == 7 and len(set(t)) == 7 and all(1 <= x <= 39 for x in t)
    # Drugi skup podataka → druga verzija baze → drugo seme.
    c = N.predlog(ist[:-1], 2026101, d, 301)
    assert c["verzija_podataka"] != a["verzija_podataka"] and c["semena"] != a["semena"]
    # Sve izjednačeno: izbor ne sme da favorizuje male brojeve.
    rng = np.random.default_rng(1)
    izb = N.izaberi(np.zeros((4000, 39)), rng.random((4000, 39))) + 1
    assert abs(izb.mean() - 20) < 0.3, izb.mean()
    # Strogi poredak skora se poštuje bez obzira na šum.
    s = np.arange(39, dtype=float)
    assert sorted(N.izaberi(s, rng.random(39))[0] + 1) == list(range(33, 40))
    print("test_tiket_i_izjednacenja: OK")


def test_istorija_i_ensemble():
    ist = _slucajna(5)
    f = N.karakteristike_datuma(datetime.date(2026, 12, 15), 6)
    v = N.vrednosti_kategorija(f)
    D = N._matrica(ist)
    V = np.zeros((5, len(N.KATEGORIJE)), dtype=int)          # nijedno ranije kolo iste kategorije
    Nk, C = N.brojanja_cilja(V, D, v)
    s, _p = N.stope(Nk, C, v)
    assert np.allclose(s, N.P0)
    # Jedna kategorija, 10 kola, broj 1 izvučen u svih 10: R = (10 + 20·7/39) / 30.
    Nk = np.zeros((1, len(N.KATEGORIJE)))
    C = np.zeros((1, len(N.KATEGORIJE), 39))
    Nk[0, 0], C[0, 0, 0] = 10, 10
    vv = np.zeros(len(N.KATEGORIJE), dtype=int)
    vv[0] = 3
    s, por = N.stope(Nk, C, vv)
    assert np.isclose(por["digital_cycle"][0, 0], (10 + 20 * N.P0) / 30)
    assert np.isclose(por["digital_cycle"][0, 1], 20 * N.P0 / 30)
    assert np.allclose(por["pyth"], N.P0) and np.isclose(s[0, 0], (3 * N.P0 + (10 + 20 * N.P0) / 30) / 4)
    # Ensemble: rangovi 0..1, prosečan rang za izjednačenja.
    r = N.rang_percentil(np.r_[np.zeros(19), np.ones(20)])
    assert np.isclose(r[0, 0], 9 / 38) and np.isclose(r[0, -1], 28.5 / 38)
    e = N.ensemble(np.arange(39.0), np.arange(39.0)[::-1])
    assert np.allclose(e, 0.5)
    print("test_istorija_i_ensemble: OK")


def test_walk_forward_jednak_predlogu():
    """Vektorski walk-forward daje iste tikete kao predikcija kolo po kolo."""
    ist = _slucajna(140)
    D, prip = N._matrica(ist), N.priprema(ist)
    h = N.pogoci(D, prip, 120)
    for i in (120, 131, 139):
        k, d, b = ist[i]
        p = N.predlog(ist[:i], k, L.parsiraj_datum(d), i + 1)
        for m in N.REZIMI:
            assert len(set(p["izbori"][m]) & set(b)) == h[m][i - 120], (i, m)
    print("test_walk_forward_jednak_predlogu: OK")


def test_nema_curenja_podataka():
    ist = _slucajna(200)
    izm = list(ist)
    k, d, _b = izm[150]
    izm[150] = (k, d, (1, 2, 3, 4, 5, 6, 7))
    a, b = N.walk_forward(ist, 50), N.walk_forward(izm, 50)
    for m in N.REZIMI:
        assert (a[m][:100] == b[m][:100]).all(), m
    # Predikcija za kolo 120 vidi samo kola < 120: izmena kola 150 je ne menja.
    k, d, _b = ist[120]
    p1 = N.predlog(ist[:120], k, L.parsiraj_datum(d), 121)
    p2 = N.predlog(izm[:120], k, L.parsiraj_datum(d), 121)
    assert p1["izbori"] == p2["izbori"]
    # A sama predikcija za buduće kolo ne zavisi od toga šta će biti posle.
    p3 = N.predlog(ist, 2026999, datetime.date(2026, 12, 15), 201)
    p4 = N.predlog(ist[:200], 2026999, datetime.date(2026, 12, 15), 201)
    assert p3["izbori"] == p4["izbori"]
    print("test_nema_curenja_podataka: OK")


def test_slucajna_kola():
    ist = _slucajna(1200, seed=21)
    a = L.analiza(ist, datum_sledeceg="2026-12-15")
    R = a["rezultati"]
    for m in N.REZIMI:
        assert not R[m]["znacajno"] and R[m]["kola"] == 1150, (m, R[m]["p_holm"])
        od, do = R[m]["interval"]
        assert od < R[m]["prosek"] < do
    assert a["num"]["broj_znacajnih"] == 0 and a["num"]["broj_perm_znacajnih"] <= 1
    assert set(a["testirani"]) == {"A", "B", "C", "D", *N.REZIMI, *L.GEM_MODELI, *L.META_MODELI}
    p = a["predlog"]
    assert set(p["izbori"]) >= set(N.REZIMI) and len(p["num"]["tabela"]) == 39
    print("test_slucajna_kola: OK")


def test_pozitivna_kontrola():
    """3 od 7 brojeva imaju Pitagorejski koren jednak korenu naziva dana ili meseca."""
    r = np.random.default_rng(9)
    ist = []
    for i, d in enumerate(_datumi(700)):
        f = N.karakteristike_datuma(d, i + 1)
        grupa = np.flatnonzero(N.indikatori(f)["pythagorean"]) + 1
        tri = r.choice(grupa, min(3, len(grupa)), replace=False)
        ostatak = r.choice(np.setdiff1d(SVI, tri), 7 - len(tri), replace=False)
        ist.append((_kolo(i, d), d.isoformat(), tuple(int(x) for x in np.concatenate([tri, ostatak]))))
    pog = N.walk_forward(ist, 50)
    assert L.holm([L.p_bar_ovoliko(int(pog[m].sum()), len(pog[m])) for m in N.REZIMI])[0] <= 0.05
    p = N.permutacioni_test(ist, 50, pog, broj=49)
    assert p["NUM-PYTH"] <= 0.05, p
    assert pog["NUM-PYTH"].mean() > 1.6
    print("test_pozitivna_kontrola: OK")


def test_provera_baze():
    ist = [(1, "2026-01-02", (1, 2, 3, 4, 5, 6, 7)), (2, "2026-01-06", (1, 2, 3, 4, 5, 6, 6)),
           (3, "2026-01-01", (1, 2, 3, 4, 5, 6, 40)), (4, "xx", (1, 2, 3, 4, 5, 6)),
           (1, "2026-01-09", (8, 2, 3, 4, 5, 6, 7))]
    pr = {(p["kolo"], p["problem"]) for p in N.proveri_istoriju(ist)["primeri"]}
    assert (2, "isti broj dva puta") in pr and (3, "broj van opsega 1–39") in pr
    assert (3, "datum raniji od prethodnog kola") in pr and (4, "datum nije ispravan") in pr
    assert (4, "6 brojeva umesto 7") in pr and (1, "isto kolo sa različitim brojevima") in pr
    assert N.proveri_istoriju([(1, "2026-01-02", (1, 2, 3, 4, 5, 6, 7))])["broj"] == 0
    print("test_provera_baze: OK")


def main():
    test_digitalni_koren_i_master()
    test_nazivi_i_slova()
    test_ciklusi_i_datum()
    test_tiket_i_izjednacenja()
    test_istorija_i_ensemble()
    test_walk_forward_jednak_predlogu()
    test_nema_curenja_podataka()
    test_slucajna_kola()
    test_pozitivna_kontrola()
    test_provera_baze()
    print("\nSVI TESTOVI NUM-LOTTO: OK")


if __name__ == "__main__":
    main()
