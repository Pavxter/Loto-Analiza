"""Testovi META 7/39 (webapp/core/meta.py): meta-model koji uči na greškama.

Pokriveni kriterijumi:
  - Hedge težine: jednak višak → jednake težine, svaki pogodak više množi težinu sa e^ETA,
  - predviđena verovatnoća po broju ima zbir 7, model bez tiketa ne glasa,
  - nema gledanja u budućnost: promena kola i ne menja tikete meta-modela za kola ≤ i,
  - walk-forward i predlog za sledeće kolo daju isti tiket,
  - na nezavisnim slučajnim kolima meta-modeli nisu iznad slučajnog,
  - pozitivna kontrola: kad bubanj stvarno favorizuje neke brojeve, META-T prebaci
    težinu na statističke modele, a META-K brojeve ispravi preko greške; oba to nalaze,
  - analiza vraća meta deo bez NaN, a Moji tiketi primaju izvor lab:META-*.

Pokretanje:  python -X utf8 -m webapp.tests.test_meta
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from webapp.core import laboratorija as L, meta as ME  # noqa: E402
from webapp.tests.test_laboratorija import SVI, _datumi, _kolo, _slucajna  # noqa: E402


def test_tezine_i_glasovi():
    w = ME.tezine([0.0, 0.0, 0.0])
    assert np.allclose(w, 1 / 3)
    w = ME.tezine([1.0, 0.0])
    assert np.isclose(w[0] / w[1], np.exp(ME.ETA))
    T = np.array([[0, 1, 2, 3, 4, 5, 6], [0, 1, 2, 3, 4, 5, 7], [-1] * 7])
    G = ME.glasovi(T)
    assert G.shape == (3, 39) and G[2].sum() == 0 and G[0].sum() == 7
    p = ME.predvidjeno(G)
    assert np.isclose(p.sum(), 7) and np.isclose(p[0], 7 * 2 / 14) and np.isclose(p[7], 7 / 14)
    print("test_tezine_i_glasovi: OK")


def _meta_tiketi(ist):
    tiketi, X, _p = L.tiketi_baze(ist)
    return ME.pokreni(tiketi, X, np.arange(L.MIN_START, len(ist)))


def test_nema_gledanja_u_buducnost():
    ist = _slucajna(220, seed=21)
    izm = list(ist)
    k, d, _b = izm[170]
    izm[170] = (k, d, (1, 2, 3, 4, 5, 6, 7))
    a, b = _meta_tiketi(ist), _meta_tiketi(izm)
    j = 170 - L.MIN_START
    for m in ME.MODELI:
        assert (a["tiketi"][m][: j + 1] == b["tiketi"][m][: j + 1]).all(), m
    print("test_nema_gledanja_u_buducnost: OK")


def test_walk_forward_jednak_predlogu():
    ist = _slucajna(260, seed=4)
    wf = _meta_tiketi(ist)
    for i in (L.MIN_START, L.MIN_START + 20, 200, 259):
        p = L.predlog(ist[:i], ist[i][0], ist[i][1])
        for m in ME.MODELI:
            assert p["izbori"][m] == [int(x) + 1 for x in wf["tiketi"][m][i - L.MIN_START]], (i, m)
    print("test_walk_forward_jednak_predlogu: OK")


def test_slucajna_kola():
    a = L.analiza(_slucajna(900, seed=13), datum_sledeceg="2026-12-18")
    assert a["ok"]
    for m in ME.MODELI:
        r = a["rezultati"][m]
        assert r["kola"] == 900 - L.MIN_START and not r["znacajno"], (m, r["p_holm"])
        assert abs(r["prosek"] - L.MU) < 0.12
    assert a["meta"]["kolebanje"]["promena_lidera"] > 0
    p = a["predlog"]
    for m in ME.MODELI:
        assert len(p["izbori"][m]) == 7 and len(set(p["izbori"][m])) == 7
    assert len(p["meta"]["tezine"]) == len(L.BAZNI) and np.isclose(sum(t["tezina"] for t in p["meta"]["tezine"]), 1, atol=1e-3)
    assert len(a["testirani"]) == len(L.BAZNI) + 2
    json.dumps(a, allow_nan=False)
    print("test_slucajna_kola: OK")


def test_pozitivna_kontrola():
    """Bubanj favorizuje 30..36 (2,5× veća težina; numerologija ih retko bira jer nisu
    dan ni mesec). META-T mora da prebaci težinu na statistiku, META-K da ih nađe
    preko ostataka."""
    r = np.random.default_rng(8)
    w = np.ones(39)
    w[29:36] = 2.5
    w /= w.sum()
    ist = [(_kolo(i, d), d.isoformat(), tuple(int(b) for b in r.choice(SVI, 7, replace=False, p=w)))
           for i, d in enumerate(_datumi(700))]
    a = L.analiza(ist)
    R = a["rezultati"]
    assert R["META-T"]["znacajno"] and R["META-K"]["znacajno"], (R["META-T"]["p_holm"], R["META-K"]["p_holm"])
    assert R["META-T"]["prosek"] > 1.5 and R["META-K"]["prosek"] > 1.5
    vodeci = a["meta"]["kolebanje"]["lideri"][0]["model"]
    assert vodeci in ("A", "C", "D", "NUM-HISTORY", "NUM-ENSEMBLE"), a["meta"]["kolebanje"]["lideri"]
    print("test_pozitivna_kontrola: OK")


def test_izvor_moji_tiketi():
    from webapp.core import odigrano
    for m in (*ME.MODELI, "GEM-GREG", "GEM-HEB2"):
        assert odigrano.ispravan_izvor("lab:" + m), m
    print("test_izvor_moji_tiketi: OK")


def main():
    test_tezine_i_glasovi()
    test_nema_gledanja_u_buducnost()
    test_walk_forward_jednak_predlogu()
    test_slucajna_kola()
    test_pozitivna_kontrola()
    test_izvor_moji_tiketi()
    print("\nSVI TESTOVI META-MODELA: OK")


if __name__ == "__main__":
    main()
