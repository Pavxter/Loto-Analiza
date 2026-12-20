"""Praćenje unapred: zamrznuti modeli Laboratorije zapisuju tikete PRE kola.

Walk-forward test (laboratorija.py) je pošten koliko može da bude, ali se uvek
pušta kroz istoriju koja je već poznata, pa ostaje sumnja da su pravila, čak i
nesvesno, birana prema njoj. Praćenje unapred tu sumnju uklanja: svaki model
(A–D, osam NUM-LOTTO režima, šest GEM modela, dva META modela, sedam
kombinacija iz sidara SID-1 … SID-7 i slučajna kontrola K) zapiše tiket za sledeće kolo iz rasporeda pre nego što je izvučeno,
zapis se posle više ne menja, a kad se rezultat unese, tiket se oceni.

Pravila praćenja (v1.0, zapisana pre prvog zapisa):

  1. Tiket se zapisuje za prvo kolo iz rasporeda (raspored_kola) čije izvlačenje
     (datum u VREME_IZVLACENJA, Beograd) još nije počelo. Model vidi istoriju kakva
     je u tom trenutku; ako poslednji rezultati još nisu uneti, to se beleži
     (`zaostatak` = koliko kola iz rasporeda nedostaje), ali se tiket ipak zapisuje,
     jer je i dalje napravljen pre izvlačenja.
  2. Zapis nosi vreme upisa (UTC), rok (početak izvlačenja), verziju pravila
     modela, otisak istorije koju je model video i heš lanca (svaki zapis uključuje
     heš prethodnog, pa se naknadna izmena u bazi vidi). Baza odbija UPDATE i DELETE
     nad zapisima, kao i zapis posle roka.
  3. Tiket se računa u rezultat samo ako je zapisan pre STVARNOG izvlačenja tog
     kola: datum iz istorije (ako je kolo pomereno) ili, ako ga nema, datum iz
     rasporeda. Kolo se poklapa po broju.
  4. Promena modela = nova verzija pravila (VERZIJA u modulu modela, LAB_VERZIJA
     ovde za A–D i K). Za kolo se zapisuje tiket svakog modela u tekućoj verziji, a
     stari zapisi ostaju i ocenjuju se odvojeno, kao poseban red. Test
     test_pracenje.test_zamrznuto pada ako se tiketi promene bez nove verzije.
  5. Ocena: pogoci po kolu prema hipergeometrijskoj nultoj raspodeli (μ = 49/39),
     tačna jednostrana p za zbir pogodaka, bootstrap 95 % interval proseka i Holmova
     korekcija preko svih praćenih modela osim kontrole K.
"""

import datetime
import hashlib
import json
import math
import threading

import numpy as np

from webapp.core import gematrija, laboratorija as L, meta, num_lotto, sidra

VERZIJA = "PRACENJE v1.0"
# Modeli A–D i kontrola K nemaju sopstvenu oznaku verzije u laboratorija.py:
# ovo je verzija njihovih pravila u trenutku zamrzavanja (PR 11).
LAB_VERZIJA = "LAB-739 v1.0"
# SIDRA 7/39 v1.0 (dodato 2026-12-20, posle zamrzavanja ostalih): sedam kombinacija
# iz sidara osnove A; postojeći modeli i njihovi zapisi se ne menjaju.
MODELI = (*L.TESTIRANI, *sidra.MODELI, "K")
ZONA = gematrija.ZONA
VREME_IZVLACENJA = gematrija.VREME_IZVLACENJA
# Najmanji efekat koji se može otkriti: jednostrano α = 0,05 sa snagom 80 %.
Z_ALFA, Z_SNAGA = 1.6449, 0.8416

_brava = threading.Lock()


def verzija_modela(m):
    if m in L.NUM_MODELI:
        return num_lotto.VERZIJA
    if m in L.GEM_MODELI:
        return gematrija.VERZIJA_MODELA[m]
    if m in L.META_MODELI:
        return meta.VERZIJA
    if m in sidra.MODELI:
        return sidra.VERZIJA
    return LAB_VERZIJA


def nazivi():
    return {**L.MODELI, **L.NUM_MODELI, **L.GEM_MODELI, **L.META_MODELI, **sidra.MODELI}


# ---------------------------------------------------------------------------
# Tabela
# ---------------------------------------------------------------------------

def postavi_tabelu(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS pracenje_tiketi (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        kolo INTEGER NOT NULL, datum TEXT NOT NULL, model TEXT NOT NULL, verzija TEXT NOT NULL,
        b1 INTEGER, b2 INTEGER, b3 INTEGER, b4 INTEGER, b5 INTEGER, b6 INTEGER, b7 INTEGER,
        zapisano TEXT NOT NULL, rok TEXT NOT NULL,
        istorija_do INTEGER, istorija_kola INTEGER, zaostatak INTEGER NOT NULL DEFAULT 0,
        otisak TEXT NOT NULL, prethodni TEXT NOT NULL, hes TEXT NOT NULL,
        UNIQUE(kolo, model, verzija))""")
    # Zapis je konačan: bez izmene, bez brisanja i bez upisa posle početka izvlačenja.
    conn.execute("""CREATE TRIGGER IF NOT EXISTS pracenje_bez_izmene BEFORE UPDATE ON pracenje_tiketi
        BEGIN SELECT RAISE(ABORT, 'zapisi praćenja se ne menjaju'); END""")
    conn.execute("""CREATE TRIGGER IF NOT EXISTS pracenje_bez_brisanja BEFORE DELETE ON pracenje_tiketi
        BEGIN SELECT RAISE(ABORT, 'zapisi praćenja se ne brišu'); END""")
    conn.execute("""CREATE TRIGGER IF NOT EXISTS pracenje_pre_roka BEFORE INSERT ON pracenje_tiketi
        WHEN NEW.zapisano >= NEW.rok
        BEGIN SELECT RAISE(ABORT, 'tiket se zapisuje samo pre izvlačenja'); END""")
    conn.commit()


def _utc(t):
    return t.astimezone(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def rok(d):
    """Početak izvlačenja kola na dan d (Beograd), kao UTC tekst uporediv sa `zapisano`."""
    return _utc(datetime.datetime.combine(d, VREME_IZVLACENJA, tzinfo=ZONA))


def otisak_istorije(istorija):
    h = hashlib.sha256()
    for k, d, b in istorija:
        h.update(f"{k}|{d}|{','.join(map(str, b))}\n".encode())
    return h.hexdigest()


_POLJA_HESA = ("kolo", "datum", "model", "verzija", "brojevi", "zapisano", "rok",
               "istorija_do", "istorija_kola", "zaostatak", "otisak", "prethodni")


def hes_zapisa(z):
    tekst = json.dumps({k: z[k] for k in _POLJA_HESA}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(tekst.encode()).hexdigest()


def _brojevi(r):
    return [int(r[f"b{i}"]) for i in range(1, 8)]


def _redovi(conn):
    postavi_tabelu(conn)
    kol = ["id", "kolo", "datum", "model", "verzija", *[f"b{i}" for i in range(1, 8)], "zapisano", "rok",
           "istorija_do", "istorija_kola", "zaostatak", "otisak", "prethodni", "hes"]
    return [dict(zip(kol, r)) for r in conn.execute(f"SELECT {', '.join(kol)} FROM pracenje_tiketi ORDER BY id")]


def proveri_lanac(conn):
    """(ispravno, broj zapisa, id prvog neispravnog)."""
    prethodni = ""
    redovi = _redovi(conn)
    for r in redovi:
        z = {**r, "brojevi": _brojevi(r)}
        if r["prethodni"] != prethodni or hes_zapisa(z) != r["hes"]:
            return False, len(redovi), r["id"]
        prethodni = r["hes"]
    return True, len(redovi), None


# ---------------------------------------------------------------------------
# Zapis pre kola
# ---------------------------------------------------------------------------

def sledece_kolo(istorija, raspored, sada):
    """(kolo, datum, zaostatak) za prvo kolo iz rasporeda čije izvlačenje još nije počelo."""
    poslednje = istorija[-1][0] if istorija else 0
    buduca = sorted((L.parsiraj_datum(d), int(k)) for k, d in raspored
                    if int(k) > poslednje and L.parsiraj_datum(d))
    for j, (d, k) in enumerate(buduca):
        if rok(d) > _utc(sada):
            return k, d, j
    return None


def zapisi(conn, sada=None):
    """Zapiše tikete svih modela (tekuće verzije) za sledeće kolo, ako već nisu zapisani.
    Bezbedno je zvati koliko god puta: postojeći zapisi se ne diraju."""
    with _brava:
        postavi_tabelu(conn)
        sada = sada or datetime.datetime.now(datetime.timezone.utc)
        istorija = L.istorija_iz_conn(conn)
        if len(istorija) < L.MIN_START + 50:
            return {"zapisano": 0, "poruka": f"Za praćenje treba bar {L.MIN_START + 50} kola u bazi."}
        L.osvezi_raspored(conn, istorija)
        raspored = L.raspored_iz_conn(conn)
        cilj = sledece_kolo(istorija, raspored, sada)
        if cilj is None:
            return {"zapisano": 0, "poruka": "U rasporedu nema budućeg kola."}
        kolo, d, zaostatak = cilj
        vec = {(r[0], r[1]) for r in conn.execute(
            "SELECT model, verzija FROM pracenje_tiketi WHERE kolo = ?", (kolo,))}
        fale = [m for m in MODELI if (m, verzija_modela(m)) not in vec]
        if not fale:
            return {"zapisano": 0, "kolo": kolo, "datum": d.isoformat(), "poruka": "Tiketi su već zapisani."}
        p = L.predlog(istorija, kolo, d.isoformat(), raspored)
        p["izbori"].update(sidra.izbori_za_pracenje(istorija, p["izbori"][sidra.OSNOVA]))
        osnova = {"kolo": kolo, "datum": d.isoformat(), "zapisano": _utc(sada), "rok": rok(d),
                  "istorija_do": istorija[-1][0], "istorija_kola": len(istorija),
                  "zaostatak": zaostatak, "otisak": otisak_istorije(istorija)}
        r = conn.execute("SELECT hes FROM pracenje_tiketi ORDER BY id DESC LIMIT 1").fetchone()
        prethodni = r[0] if r else ""
        try:
            for m in fale:
                z = {**osnova, "model": m, "verzija": verzija_modela(m),
                     "brojevi": sorted(int(b) for b in p["izbori"][m]), "prethodni": prethodni}
                z["hes"] = prethodni = hes_zapisa(z)
                conn.execute(
                    "INSERT INTO pracenje_tiketi (kolo, datum, model, verzija, b1, b2, b3, b4, b5, b6, b7, "
                    "zapisano, rok, istorija_do, istorija_kola, zaostatak, otisak, prethodni, hes) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (z["kolo"], z["datum"], z["model"], z["verzija"], *z["brojevi"], z["zapisano"], z["rok"],
                     z["istorija_do"], z["istorija_kola"], z["zaostatak"], z["otisak"], z["prethodni"], z["hes"]))
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        return {"zapisano": len(fale), "kolo": kolo, "datum": d.isoformat(), "zaostatak": zaostatak,
                "poruka": f"Zapisani tiketi za kolo {kolo} ({d.isoformat()})."}


# ---------------------------------------------------------------------------
# Ocena posle izvlačenja
# ---------------------------------------------------------------------------

def _r(v, dec=4):
    return None if v is None else round(float(v), dec)


def najmanji_efekat(n):
    """Najmanji višak pogodaka po kolu koji n kola otkriva sa snagom 80 % (α = 0,05)."""
    return (Z_ALFA + Z_SNAGA) * L.SIGMA / math.sqrt(n) if n else None


def kola_za_efekat(efekat):
    return math.ceil(((Z_ALFA + Z_SNAGA) * L.SIGMA / efekat) ** 2)


def oceni(conn):
    """Kumulativni rezultat praćenja: po modelu i verziji, plus spisak kola."""
    istorija = L.istorija_iz_conn(conn)
    izvuceno = {k: (L.parsiraj_datum(d), set(b)) for k, d, b in istorija}
    redovi = _redovi(conn)
    ispravno, broj_zapisa, pokvaren = proveri_lanac(conn)

    kola, grupe = {}, {}
    for r in redovi:
        kk = kola.setdefault(r["kolo"], {"kolo": r["kolo"], "datum": r["datum"], "zapisano": r["zapisano"],
                                         "zaostatak": r["zaostatak"], "istorija_do": r["istorija_do"],
                                         "tiketi": {}})
        b = _brojevi(r)
        stanje, pogoci = "čeka", None
        if r["kolo"] in izvuceno:
            d_stv, izv = izvuceno[r["kolo"]]
            pravi_rok = rok(d_stv) if d_stv else r["rok"]
            if r["zapisano"] < pravi_rok:
                stanje, pogoci = "oceneno", len(izv & set(b))
                grupe.setdefault((r["model"], r["verzija"]), []).append((r["kolo"], pogoci))
            else:
                stanje = "posle roka"
            kk["izvuceno"] = sorted(izv)
            kk["datum_izvlacenja"] = d_stv.isoformat() if d_stv else None
        kk["tiketi"][r["model"] if r["verzija"] == verzija_modela(r["model"]) else f"{r['model']} ({r['verzija']})"] = {
            "model": r["model"], "verzija": r["verzija"], "brojevi": b, "pogoci": pogoci, "stanje": stanje}

    rez = []
    for (m, v), lista in grupe.items():
        h = np.array([p for _k, p in lista], dtype=int)
        s = L.sazetak_modela(h)
        od, do = num_lotto.bootstrap(h) if len(h) >= 2 else (None, None)
        rez.append({"model": m, "verzija": v, "tekuca": v == verzija_modela(m), **s,
                    "interval": [_r(od), _r(do)], "kola_lista": [k for k, _p in lista]})
    redosled = {m: i for i, m in enumerate(MODELI)}
    rez.sort(key=lambda x: (not x["tekuca"], redosled.get(x["model"], 99), x["verzija"]))
    testirani = [x for x in rez if x["model"] != "K"]
    for x, pk in zip(testirani, L.holm([x["p"] for x in testirani]) if testirani else []):
        x["p_holm"] = _r(pk, 6)
        x["znacajno"] = pk <= L.ALFA
    for x in rez:
        if x["model"] == "K":
            x["p_holm"], x["znacajno"] = None, x["p"] <= L.ALFA

    ocenjena = sorted({k for x in rez for k in x["kola_lista"]})
    prvo = min(kola) if kola else None
    propusteno = [k for k, _d, _b in istorija if prvo is not None and k > prvo and k not in kola]
    n = len(ocenjena)
    return {
        "verzija": VERZIJA,
        "modeli": nazivi(),
        "verzije": {m: verzija_modela(m) for m in MODELI},
        "vreme_izvlacenja": VREME_IZVLACENJA.strftime("%H:%M"),
        "ocekivano": _r(L.MU), "sigma": _r(L.SIGMA), "alfa": L.ALFA,
        "lanac": {"ispravan": ispravno, "zapisa": broj_zapisa, "prvi_neispravan": pokvaren},
        "broj_ocenjenih_kola": n,
        "kola_ocenjena": ocenjena,
        "propusteno": propusteno,
        "najmanji_efekat": _r(najmanji_efekat(n), 3),
        "kola_za_efekat": {str(e): kola_za_efekat(e) for e in (0.1, 0.2, 0.3)},
        "broj_znacajnih": sum(1 for x in testirani if x["znacajno"]),
        "rezultati": rez,
        "kola": sorted(kola.values(), key=lambda x: -x["kolo"]),
    }


def izvoz(conn):
    """Svi zapisi, za rezervnu kopiju (baza se prenosi ručno)."""
    return [{**{k: v for k, v in r.items() if not k.startswith("b") or len(k) > 2}, "brojevi": _brojevi(r)}
            for r in _redovi(conn)]
