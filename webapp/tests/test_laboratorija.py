"""Testovi strane „Laboratorija modela" (webapp/core/laboratorija.py).

Pokriveni kriterijumi:
  - numerološke karakteristike: digitalni koren, zbir cifara, obrnuti broj,
    koren datuma (primer iz predloga: 11.12.2026 → 6), redni broj kola, datumi
    u svim oblicima koji se javljaju u bazi,
  - nulta raspodela: hipergeometrijska (μ = 49/39), tačna raspodela zbira,
    p-vrednost i Holmova korekcija,
  - nema gledanja u budućnost: promena kola i ne menja izbor ni za jedno kolo ≤ i,
  - na nezavisnim slučajnim kolima nijedan model nije „iznad slučajnog",
  - pozitivne kontrole: kad bubanj stvarno favorizuje neke brojeve, Model A to
    nalazi; kad se izvlačenje stvarno ravna po korenu datuma, Model B i hibrid to
    nalaze (test ume da vidi efekat kad ga ima),
  - Model D (tri ciklusa) i nagrada za poklapanje ciklusa,
  - redosled izvlačenja: na slučajnim kolima nijedna pozicija ne odstupa, a kad je
    prvi izvučeni broj namerno vezan za koren datuma, test to nalazi baš na 1. poziciji;
    sortirana kola (izgubljen redosled) se prijavljuju,
  - entropija: na slučajnim kolima u granicama simulacija, na pristrasnom bubnju niža,
  - raspored budućih kola: čitanje unosa, izbor kola i datuma za predlog, procena
    sledećeg utorka/petka i prelaz godine,
  - predlog se upisuje u „Moje tikete" za izabrano kolo (izvor lab:<model>),
  - premalo kola daje poruku, odgovor nema NaN (JSON), API rute rade.

Pokretanje:  python -X utf8 -m webapp.tests.test_laboratorija
"""

import datetime
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from webapp.core import laboratorija as L  # noqa: E402

SVI = np.arange(1, 40)


def _datumi(n, pocetak=datetime.date(2016, 1, 1)):
    # Utorak i petak, kao pravo izvlačenje: razmak 3 pa 4 dana.
    d, out = pocetak, []
    for i in range(n):
        out.append(d)
        d += datetime.timedelta(days=3 if i % 2 == 0 else 4)
    return out


def _kolo(i, d):
    return d.year * 1000 + (i % 100) + 1


def _slucajna(n, seed=7):
    r = np.random.default_rng(seed)
    return [(_kolo(i, d), d.isoformat(), tuple(int(b) for b in r.choice(SVI, 7, replace=False)))
            for i, d in enumerate(_datumi(n))]


def test_numerologija():
    assert L.koren(37) == 1 and L.koren(28) == 1 and L.koren(9) == 9 and L.koren(18) == 9 and L.koren(0) == 0
    assert L.zbir_cifara(37) == 10 and L.zbir_cifara(2026) == 10
    assert L.obrnuti(23) == 32 and L.obrnuti(10) == 1 and L.obrnuti(7) == 7
    assert L.koren_datuma(datetime.date(2026, 12, 11)) == 6          # primer iz predloga
    assert L.redni_broj(2026072) == 72 and L.redni_broj(15) == 15
    for s in ("2026-12-11", "2026-12-11 00:00:00", "11.12.2026", "11.12.2026.", "11/12/2026"):
        assert L.parsiraj_datum(s) == datetime.date(2026, 12, 11), s
    assert L.parsiraj_datum("d15") is None and L.parsiraj_datum(None) is None
    assert L.parsiraj_datum("2026-02-30") is None
    k = L.kontekst(2026072, "2026-12-11")
    assert k["koren_datuma"] == 6 and k["koren_kola"] == 9 and k["koren_dana"] == 2 and k["koren_meseca"] == 3
    s = L.skor_numerologije(2026072, "2026-12-11")
    # 6, 15, 24, 33: koren datuma (+2); 9, 18, 27, 36: koren kola (+2); 11 = dan i obrnuti dan (+1)
    # i koren 2 kao koren dana (+1) → 2.
    assert s[6 - 1] == 2 and s[9 - 1] == 2 and s[11 - 1] == 2 and s[12 - 1] == 2 + 0 and s[1 - 1] == 0
    assert s[3 - 1] == 1                       # koren meseca
    # Bez datuma ostaje samo član rednog broja kola.
    s0 = L.skor_numerologije(2026072, "nepoznato")
    assert set(np.flatnonzero(s0) + 1) == {9, 18, 27, 36}
    print("test_numerologija: OK")


def test_nulta_raspodela():
    assert abs(L.PMF.sum() - 1) < 1e-12
    assert abs(L.MU - 49 / 39) < 1e-12
    r = L.raspodela_zbira(500)
    assert len(r) == 7 * 500 + 1 and abs(r.sum() - 1) < 1e-9
    assert abs(np.dot(np.arange(len(r)), r) - 500 * L.MU) < 1e-6
    p_sred = L.p_bar_ovoliko(round(500 * L.MU), 500)
    assert 0.45 < p_sred < 0.55
    assert L.p_bar_ovoliko(0, 500) > 1 - 1e-9 and L.p_bar_ovoliko(900, 500) < 1e-6
    assert L.holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    print("test_nulta_raspodela: OK")


def test_nema_gledanja_u_buducnost():
    ist = _slucajna(200)
    izmenjeno = list(ist)
    k, d, _b = izmenjeno[150]
    izmenjeno[150] = (k, d, (1, 2, 3, 4, 5, 6, 7))
    a, b = L.walk_forward(ist), L.walk_forward(izmenjeno)
    i = 150 - L.MIN_START
    for m in L.MODELI:
        assert (a[m][:i] == b[m][:i]).all(), m        # ranija kola netaknuta
    # Izbor za kolo 150 vidi samo kola < 150, pa je isti; menjaju se samo pogoci.
    M = L._matrica(ist)
    kum = np.vstack([np.zeros((1, 39), dtype=np.int64), np.cumsum(M, axis=0)])
    M2 = L._matrica(izmenjeno)
    kum2 = np.vstack([np.zeros((1, 39), dtype=np.int64), np.cumsum(M2, axis=0)])
    posl = np.full(39, -1)
    for j in range(150):
        posl[M[j] == 1] = j
    assert L.izbori_za_kolo(150, k, d, kum, posl)[0] == L.izbori_za_kolo(150, k, d, kum2, posl)[0]
    print("test_nema_gledanja_u_buducnost: OK")


def test_slucajna_kola():
    a = L.analiza(_slucajna(1500, seed=11), datum_sledeceg="2026-12-15")
    assert a["ok"] and a["broj_znacajnih"] == 0, {m: a["rezultati"][m]["p_holm"] for m in "ABC"}
    for m in L.MODELI:
        r = a["rezultati"][m]
        assert r["kola"] == 1500 - L.MIN_START
        assert abs(r["prosek"] - L.MU) < 0.1
        assert sum(r["raspodela"]) == r["kola"] and len(r["periodi"]) == L.BROJ_PERIODA
    assert a["kola_sa_datumom"] == 1500
    assert a["redosled"]["redosled_ok"] and a["redosled"]["broj_znacajnih"] == 0
    assert len(a["redosled"]["redovi"]) == 14
    assert a["entropija"]["broj_znacajnih"] == 0, [(e["p_niza_holm"], e["p_kolebanje_holm"]) for e in a["entropija"]["prozori"]]
    p = a["predlog"]
    assert p["kontekst"]["datum"] == "2026-12-15" and len(p["skorovi"]) == 39
    assert all(len(v) == 7 and len(set(v)) == 7 for v in p["izbori"].values())
    json.dumps(a, allow_nan=False)
    print("test_slucajna_kola: OK")


def test_pozitivna_kontrola_statistike():
    """Bubanj koji favorizuje 1..7 (3× veća težina): statistika mora da ga nađe.

    Numerologija ovde može da bude malo iznad slučajnog bez ikakve zasluge: njeni
    izbori češće sadrže male brojeve (dan, mesec), a ovaj bubanj baš njih favorizuje.
    Zato se od B ne traži „nije značajno", već samo da zaostaje za statistikom."""
    r = np.random.default_rng(3)
    w = np.ones(39)
    w[:7] = 3.0
    w /= w.sum()
    ist = [(_kolo(i, d), d.isoformat(), tuple(int(b) for b in r.choice(SVI, 7, replace=False, p=w)))
           for i, d in enumerate(_datumi(800))]
    a = L.analiza(ist)
    R = a["rezultati"]
    assert R["A"]["znacajno"] and R["A"]["prosek"] > 1.6, R["A"]
    assert R["A"]["prosek"] > R["B"]["prosek"] and not R["K"]["znacajno"]
    E = a["entropija"]
    assert all(e["nize"] for e in E["prozori"]), [e["p_niza_holm"] for e in E["prozori"]]
    print("test_pozitivna_kontrola_statistike: OK")


def test_pozitivna_kontrola_numerologije():
    """Izvlačenje u kome su 3 od 7 brojeva sa korenom datuma: numerologija mora da ga nađe."""
    r = np.random.default_rng(5)
    ist = []
    for i, d in enumerate(_datumi(800)):
        kd = L.koren_datuma(d)
        grupa = [n for n in SVI if L.koren(n) == kd]
        tri = r.choice(grupa, 3, replace=False)
        ostatak = r.choice(np.setdiff1d(SVI, tri), 4, replace=False)
        ist.append((_kolo(i, d), d.isoformat(), tuple(int(b) for b in np.concatenate([tri, ostatak]))))
    a = L.analiza(ist)
    R = a["rezultati"]
    assert R["B"]["znacajno"] and R["C"]["znacajno"], (R["B"]["p_holm"], R["C"]["p_holm"])
    assert not R["K"]["znacajno"]
    print("test_pozitivna_kontrola_numerologije: OK")


def test_model_ciklusa():
    f_sve = np.arange(39, dtype=float)
    f = {w: np.arange(39, dtype=float) * w / 100 for w in (10, 25, 50, 100)}
    n = np.zeros(39)
    n[38] = 5.0
    s = L.skor_ciklusa(n, f, f_sve)
    assert int(np.argmax(s)) == 38           # broj 39 je jedini favorit sva tri ciklusa
    # Godina ulazi samo u numerološki ciklus Modela D, ne u Model B.
    b = L.skor_numerologije(2026001, "2026-01-02")
    d = L.skor_numerologije(2026001, "2026-01-02", sa_godinom=True)
    assert set(np.flatnonzero(d - b) + 1) == {n for n in range(1, 40) if L.koren(n) == 1}   # 2+0+2+6 = 10 → 1
    print("test_model_ciklusa: OK")


def test_redosled():
    # Prvi izvučeni broj u polovini kola namerno ima koren datuma.
    r = np.random.default_rng(9)
    ist = []
    for i, d in enumerate(_datumi(1200)):
        b = list(r.choice(SVI, 7, replace=False))
        if i % 2 == 0:
            grupa = [n for n in SVI if L.koren(n) == L.koren_datuma(d) and n not in b[1:]]
            b[0] = int(r.choice(grupa))
        ist.append((_kolo(i, d), d.isoformat(), tuple(int(x) for x in b)))
    t = L.pozicioni_testovi(ist)
    zn = [(x["pozicija"], x["cilj"]) for x in t["redovi"] if x["znacajno"]]
    assert zn == [(1, "datum")], zn
    # Izgubljen redosled (sortirani brojevi) se prijavljuje.
    sort = [(k, d, tuple(sorted(b))) for k, d, b in ist]
    assert not L.pozicioni_testovi(sort)["redosled_ok"]
    print("test_redosled: OK")


def test_raspored():
    stavke, greske = L.citaj_raspored("2026101 2026-12-16\n2026102, 19.12.2026\n\nnesto\n")
    assert stavke == [(2026101, "2026-12-16"), (2026102, "2026-12-19")] and len(greske) == 1
    ist = [(2026099, "2026-12-09", (1, 2, 3, 4, 5, 6, 7)), (2026100, "2026-12-12", (8, 9, 10, 11, 12, 13, 14))]
    # Bez rasporeda: sledeći utorak posle poslednjeg kola (12.12.2026 je subota → 15.12).
    k, d = L.procena_sledeceg(ist)
    assert (k, d) == (2026101, datetime.date(2026, 12, 15))
    # Prelaz godine: kolo posle poslednjeg decembarskog je GGGG001.
    k, d = L.procena_sledeceg([(2026104, "2026-12-29", (1, 2, 3, 4, 5, 6, 7))])
    assert (k, d) == (2027001, datetime.date(2027, 1, 1))
    rasp = [(2026099, "2026-12-09"), (2026101, "2026-12-16"), (2026102, "2026-12-19")]
    p = L.predlog(ist, raspored=rasp)
    assert p["kontekst"]["kolo"] == 2026101 and p["kontekst"]["datum"] == "2026-12-16" and p["izvor_datuma"] == "raspored"
    assert [b["kolo"] for b in p["buduca_kola"]] == [2026101, 2026102]     # izvučeno kolo se ne nudi
    p = L.predlog(ist, kolo=2026102, raspored=rasp)
    assert p["kontekst"]["datum"] == "2026-12-19"
    p = L.predlog(ist, kolo=2026102, datum="2026-12-20", raspored=rasp)
    assert p["kontekst"]["datum"] == "2026-12-20" and p["izvor_datuma"] == "uneto"
    p = L.predlog(ist)
    assert p["izvor_datuma"] == "procena" and p["kontekst"]["datum"] == "2026-12-15"
    print("test_raspored: OK")


def test_automatski_raspored():
    import sqlite3
    c = sqlite3.connect(":memory:")
    ist = [(2026100, "2026-12-12", (1, 2, 3, 4, 5, 6, 7))]       # subota

    def kola():
        L.osvezi_raspored(c, ist, broj=8)
        r = L.raspored_detaljno(c, ist)
        return [(x["kolo"], x["datum"], x["izvor"]) for x in r["kola"]], [z["datum"] for z in r["bez_izvlacenja"]]

    k, bez = kola()
    assert [x[1] for x in k] == ["2026-12-15", "2026-12-18", "2026-12-22", "2026-12-25", "2026-12-29",
                                 "2027-01-01", "2027-01-05", "2027-01-08"] and not bez
    assert [x[0] for x in k][:6] == [2026101, 2026102, 2026103, 2026104, 2026105, 2027001]
    # Vanredno kolo u nedelju pomera brojeve kola posle njega.
    assert L.dodaj_vanredno(c, "2026-12-20") is None
    k, _ = kola()
    assert (2026103, "2026-12-20", "dodato") in k and (2026104, "2026-12-22", "auto") in k
    assert L.dodaj_vanredno(c, "2026-12-22") is not None               # dan je zauzet
    # Praznik: kolo uklonjeno → dan bez izvlačenja, sledeća kola dobijaju njegov broj.
    L.obrisi_raspored(c, 2027001)
    k, bez = kola()
    assert bez == ["2027-01-01"] and (2027001, "2027-01-05", "auto") in k
    # Pomereno kolo: petak 25.12 → subota 26.12, broj ostaje po redu.
    assert L.pomeri_kolo(c, 2026105, "2026-12-26") is None
    k, bez = kola()
    assert (2026105, "2026-12-26", "dodato") in k and "2026-12-25" in bez
    L.vrati_dan(c, "2027-01-01")
    k, bez = kola()
    assert bez == ["2026-12-25"] and (2027001, "2027-01-01", "auto") in k
    # Novo izvučeno kolo: raspored ide napred, stari izuzeci se brišu.
    ist.append((2026101, "2026-12-15", (1, 2, 3, 4, 5, 6, 8)))
    ist.extend([(2026102, "2026-12-18", (1, 2, 3, 4, 5, 6, 9)), (2026103, "2026-12-20", (1, 2, 3, 4, 5, 6, 10)),
                (2026104, "2026-12-22", (1, 2, 3, 4, 5, 6, 11)), (2026105, "2026-12-26", (1, 2, 3, 4, 5, 6, 12))])
    k, bez = kola()
    assert not bez and k[0] == (2026106, "2026-12-29", "auto") and len(k) == 8
    # Broj uneti ručno se ne menja, a neslaganje sa redosledom se označava.
    L.upisi_raspored(c, [(2026120, "2027-01-02")])
    L.osvezi_raspored(c, ist, broj=8)
    r = L.raspored_detaljno(c, ist)["kola"]
    assert [x for x in r if x["kolo"] == 2026120][0]["izvor"] == "rucno"
    assert any(x["neredosled"] for x in r)
    print("test_automatski_raspored: OK")


def test_premalo_kola():
    a = L.analiza(_slucajna(60))
    assert not a["ok"] and "100" in a["poruka"]
    json.dumps(a, allow_nan=False)
    print("test_premalo_kola: OK")


def test_api():
    from webapp.core import konfig, baza
    konfig.PUTANJA_BAZE = os.path.join(tempfile.mkdtemp(), "lab.db")
    baza.postavi_bazu()
    conn = baza.konekcija()
    conn.executemany("INSERT INTO istorijski_rezultati (kolo, datum, b1, b2, b3, b4, b5, b6, b7) "
                     "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                     [(k, d, *b) for k, d, b in _slucajna(300)])
    conn.commit()
    conn.close()
    from fastapi.testclient import TestClient
    from webapp.api.app import app
    c = TestClient(app)
    r = c.get("/api/laboratorija?datum=2026-12-15")
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["ok"] and d["broj_kola"] == 300 and d["predlog"]["kontekst"]["datum"] == "2026-12-15"
    r2 = c.get("/api/laboratorija?datum=2026-12-18").json()
    assert r2["predlog"]["kontekst"]["datum"] == "2026-12-18"
    assert r2["rezultati"] == d["rezultati"]          # test se ne računa ponovo za drugi datum
    assert c.get("/api/laboratorija?datum=juce").status_code == 400
    # Raspored: utorak i petak se postavljaju sami posle poslednjeg kola.
    poslednje = d["predlog"]["kontekst"]["kolo"] - 1
    r = c.get("/api/laboratorija/raspored").json()
    assert len(r["kola"]) == L.BROJ_AUTO_KOLA and all(x["izvor"] == "auto" for x in r["kola"])
    assert all(x["dan"] in ("utorak", "petak") for x in r["kola"])
    # Ručni upis sa brojem: predlog ga koristi.
    tekst = f"{poslednje + 1} 2030-03-05\n{poslednje + 2} 08.03.2030"
    r = c.post("/api/laboratorija/raspored", json={"tekst": tekst}).json()
    assert r["upisano"] == 2 and [x["izvor"] for x in r["kola"] if x["kolo"] in (poslednje + 1, poslednje + 2)] == ["rucno", "rucno"]
    assert c.post("/api/laboratorija/raspored", json={"tekst": "xx"}).status_code == 400
    p = c.get("/api/laboratorija").json()["predlog"]
    assert p["kontekst"]["datum"] == "2030-03-05" and p["izvor_datuma"] == "raspored"
    p = c.get(f"/api/laboratorija?kolo={poslednje + 2}").json()["predlog"]
    assert p["kontekst"]["datum"] == "2030-03-08"
    r = c.delete(f"/api/laboratorija/raspored/{poslednje + 1}").json()
    assert poslednje + 1 not in [x["kolo"] for x in r["kola"] if x["izvor"] == "rucno"]
    # Vanredno kolo, pomeranje i dan bez izvlačenja preko API-ja.
    r = c.delete(f"/api/laboratorija/raspored/{poslednje + 2}").json()
    assert len(r["bez_izvlacenja"]) == 2           # ručno uneta kola su pomerila svoje redovne dane
    prvo = c.get("/api/laboratorija/raspored").json()["kola"][0]
    r = c.put(f"/api/laboratorija/raspored/{prvo['kolo']}", json={"datum": "2099-01-01"})
    assert r.status_code == 200 and prvo["datum"] in [z["datum"] for z in r.json()["bez_izvlacenja"]]
    assert c.post("/api/laboratorija/raspored/vanredno", json={"datum": "2099-01-01"}).status_code == 400
    assert c.post("/api/laboratorija/raspored/vanredno", json={"datum": "juce"}).status_code == 400
    r = c.delete(f"/api/laboratorija/raspored/bez-izvlacenja/{prvo['datum']}").json()
    assert prvo["datum"] not in [z["datum"] for z in r["bez_izvlacenja"]] and r["kola"][0]["datum"] == prvo["datum"]
    ukupno = len(r["kola"])
    r = c.delete(f"/api/laboratorija/raspored/{r['kola'][-1]['kolo']}").json()     # dodati dan 2099
    assert len(r["kola"]) == ukupno - 1
    # Predlog → Moji tiketi: upis za kolo iz predloga sa izvorom lab:<model>.
    p = c.get(f"/api/laboratorija?kolo={poslednje + 2}").json()["predlog"]
    for m in ("B", "K"):
        r = c.post("/api/odigrano", json={"brojevi": p["izbori"][m], "kolo": p["kontekst"]["kolo"], "izvor": f"lab:{m}"})
        assert r.status_code == 200 and r.json()["dodato"] and r.json()["kolo"] == poslednje + 2, r.text
    assert c.post("/api/odigrano", json={"brojevi": p["izbori"]["B"], "kolo": poslednje + 2, "izvor": "lab:Z"}).status_code == 400
    redovi = c.get("/api/odigrano").json()["redovi"]
    assert {r["izvor"] for r in redovi} >= {"lab:B", "lab:K"}
    from webapp.core import odigrano
    assert odigrano._grupa_izvora("lab:B") == "laboratorija" and odigrano.ispravan_izvor("lab:D")
    assert odigrano.ispravan_izvor("lab:NUM-ENSEMBLE") and not odigrano.ispravan_izvor("lab:NUM-X")
    r = c.post("/api/odigrano", json={"brojevi": p["izbori"]["NUM-RULE"], "kolo": poslednje + 2, "izvor": "lab:NUM-RULE"})
    assert r.status_code == 200 and r.json()["dodato"], r.text
    print("test_api: OK")


def main():
    test_numerologija()
    test_nulta_raspodela()
    test_nema_gledanja_u_buducnost()
    test_slucajna_kola()
    test_pozitivna_kontrola_statistike()
    test_pozitivna_kontrola_numerologije()
    test_model_ciklusa()
    test_redosled()
    test_raspored()
    test_automatski_raspored()
    test_premalo_kola()
    test_api()
    print("\nSVI TESTOVI LABORATORIJE: OK")


if __name__ == "__main__":
    main()
