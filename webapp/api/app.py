"""FastAPI backend za Loto Analizator (web).

Servira statički frontend i izlaže REST API koji poziva core module.
Pokretanje:  python pokreni.py   (iz korena projekta)
"""

import io
import json
import os
import re
import sqlite3
import threading
import time

import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from typing import Optional
from pydantic import BaseModel

from webapp.core import (konfig, baza, analitika, rangiranje, generator, bektest,
                         prognoza, razlicitost, istorija, mapa, sinteza, sekvencijalni,
                         odigrano, graditelj, haos, laboratorija, pracenje, popularnost, sidra)

STATIC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "static")

app = FastAPI(title="Loto Analizator Web", version="1.0")

# Jednostavan keš analize po periodu (invalidira se pri promeni podataka), zaseban
# za svaku igru — ključevi su isti (period, kolo…), a podaci nisu.
_kes_po_igri = {}


def _kes():
    return _kes_po_igri.setdefault(konfig.aktivna_igra(), {})


@app.middleware("http")
async def _igra_zahteva(request, call_next):
    """Igra (Loto / Loto plus) dolazi uz svaki zahtev u zaglavlju X-Igra."""
    igra = request.headers.get("x-igra") or konfig.PODRAZUMEVANA_IGRA
    if igra not in konfig.IGRE:
        return JSONResponse({"detail": f"Nepoznata igra: {igra}"}, status_code=400)
    token = konfig.postavi_igru(igra)
    try:
        return await call_next(request)
    finally:
        konfig.vrati_igru(token)


@app.on_event("startup")
def _startup():
    """Osigurava šemu (nove kolone) i doračunava preklapanje starih bektestova (§8),
    za bazu svake igre."""
    for igra in konfig.IGRE:
        token = konfig.postavi_igru(igra)
        try:
            baza.postavi_bazu()
            conn = baza.konekcija()
            try:
                bektest.migriraj_preklapanje_bektesta(conn)
            finally:
                conn.close()
        finally:
            konfig.vrati_igru(token)
    _oceni_odigrano()       # tiketi čija su kola izvučena dok app nije radio
    threading.Thread(target=_pracenje_petlja, daemon=True, name="pracenje").start()


PRACENJE_PROVERA_S = 600    # na koliko sekundi se proverava da li treba zapisati tikete


def _zapisi_pracenje():
    """Praćenje unapred: tiketi zamrznutih modela za sledeće kolo (baza Lota)."""
    conn = _konekcija_tiketa()
    try:
        return pracenje.zapisi(conn)
    finally:
        conn.close()


def _pracenje_petlja():
    """Dok aplikacija radi, pre svakog kola sama zapiše tikete svih modela."""
    while True:
        try:
            _zapisi_pracenje()
        except Exception as e:          # greška ne sme da ugasi proveru
            print(f"Praćenje unapred: {e}")
        time.sleep(PRACENJE_PROVERA_S)


@app.get("/api/igre")
def igre():
    """Igre za prekidač u meniju, sa brojem kola u bazi svake."""
    rezultat = []
    for igra, naziv in konfig.IGRE.items():
        conn = baza.konekcija(konfig.putanja_baze(igra))
        try:
            broj = conn.execute("SELECT COUNT(*) FROM istorijski_rezultati").fetchone()[0]
        except Exception:
            broj = 0      # baza još nije napravljena
        finally:
            conn.close()
        rezultat.append({"id": igra, "naziv": naziv, "broj_kola": int(broj)})
    return rezultat


def _osvezi_df():
    conn = baza.konekcija()
    try:
        return analitika.ucitaj_df(conn)
    finally:
        conn.close()


def _analiza(period=0, granica=None):
    """Analiza za dati period; opciono samo nad kolima ≤ granica (Faza 5, vremeplov).

    granica=None → cela baza (podrazumevano, ponašanje nepromenjeno).
    """
    kljuc = ("analiza", period, granica, _kes().get("verzija", 0))
    if kljuc not in _kes():
        df = _osvezi_df()
        if granica is not None:
            df = df[df["kolo"] <= granica]
        _kes()[kljuc] = analitika.Analiza(df, period_analize=period)
    return _kes()[kljuc]


def _konekcija_tiketa():
    """Dnevnik tiketa je jedan, u bazi Lota, koja god igra da je izabrana."""
    return baza.konekcija(konfig.putanja_baze(konfig.IGRA_TIKETA))


def _izvucena_plus():
    """Loto plus izvlačenja {kolo: brojevi}, za ocenu tiketa sa uplaćenim Loto plusom."""
    conn = baza.konekcija(konfig.putanja_baze(konfig.LOTO_PLUS))
    try:
        return odigrano.izvucena_kola(conn)
    except sqlite3.OperationalError:
        return {}           # baza Loto plusa još nije napravljena
    finally:
        conn.close()


def _oceni_odigrano():
    """Ocene dnevnika tiketa iz trenutnih kola obe igre — posle svake promene istorije."""
    conn = _konekcija_tiketa()
    try:
        odigrano.oceni_sve(conn, _izvucena_plus())
    finally:
        conn.close()


def _invalidiraj():
    kes = _kes()
    kes["verzija"] = kes.get("verzija", 0) + 1
    for k in [k for k in kes if isinstance(k, tuple)]:
        del kes[k]


# ---------------------------------------------------------------------------
# Analiza / Dashboard / Statistika
# ---------------------------------------------------------------------------

@app.get("/api/dashboard")
def dashboard(period: int = 0):
    return _analiza(period).kao_dashboard()


@app.get("/api/statistika")
def statistika(period: int = 0):
    a = _analiza(period)
    podaci = a.kao_statistika()
    podaci["vremenska_serija"] = a.vremenska_serija()
    return podaci


@app.get("/api/hi-kvadrat")
def hi_kvadrat():
    return _analiza(0).hi_kvadrat_pozicija()


@app.get("/api/bazen")
def bazen(period: int = 0):
    """Liste vrućih/hladnih/svežih za kreator bazena (kao analiziraj_period_za_bazen)."""
    df = _osvezi_df()
    if period <= 0 or period > len(df):
        period = len(df)
    df_p = df.tail(period)
    if df_p.empty:
        return {"vruci": [], "hladni": [], "svezi": []}
    brojevi = df_p[konfig.KOLONE_ZA_BROJEVE].melt(value_name="broj")["broj"].dropna().astype(int)
    freq = brojevi.value_counts()
    vruci = [int(x) for x in freq.index.tolist()]
    svi = set(range(1, konfig.MAX_BROJ + 1))
    neizvuceni = sorted(svi - set(freq.index))
    najredji = freq.sort_values(ascending=True).index.tolist()
    hladni = list(dict.fromkeys([int(x) for x in (neizvuceni + najredji)]))
    posl_10 = df.tail(konfig.PERIOD_SVEZIH_KOLA)
    svezi_s = posl_10[konfig.KOLONE_ZA_BROJEVE].melt(value_name="broj")["broj"].dropna().astype(int)
    svezi = [int(x) for x in svezi_s.value_counts().index.tolist()]
    return {"vruci": vruci, "hladni": hladni, "svezi": svezi, "period": period}


# ---------------------------------------------------------------------------
# Rangiranje
# ---------------------------------------------------------------------------

@app.get("/api/rangiranje")
def api_rangiranje(metoda: str = "frekvencija"):
    df = _osvezi_df()
    return {"metoda": metoda, "rang": rangiranje.rangiraj(df, metoda)}


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

class GeneratorZahtev(BaseModel):
    period: int = 0
    bazen: list[int] | None = None
    filteri: dict = {}
    granica: int | None = None            # vremeplov: analiziraj samo do ovog kola (Faza 5)


@app.post("/api/generator")
def api_generator(z: GeneratorZahtev):
    a = _analiza(z.period, z.granica)
    izvor = z.bazen if z.bazen else None
    if izvor is not None and len(set(izvor)) < konfig.BROJEVA_U_KOMBINACIJI:
        raise HTTPException(400, f"Bazen mora imati bar {konfig.BROJEVA_U_KOMBINACIJI} brojeva.")
    rez = generator.generisi(a, bazen=izvor, filteri=z.filteri or {})
    # Ograniči prikaz da odgovor ne bude ogroman
    rez["kombinacije"] = rez["kombinacije"][:200]
    # Panel „Različitost seta" (§8) — mereno nad prikazanim setom
    rez["razlicitost"] = razlicitost.razlicitost_seta([k["brojevi"] for k in rez["kombinacije"]])
    rez["granica"] = z.granica
    rez["broj_kola"] = int(len(a.loto_df))
    return rez


# ---------------------------------------------------------------------------
# Tiketi
# ---------------------------------------------------------------------------

class TiketZahtev(BaseModel):
    kombinacija: str


@app.get("/api/tiketi")
def api_tiketi():
    conn = baza.konekcija()
    try:
        return baza.svi_tiketi(conn)
    finally:
        conn.close()


@app.post("/api/tiketi")
def api_dodaj_tiket(z: TiketZahtev):
    conn = baza.konekcija()
    try:
        nov = baza.dodaj_tiket(conn, z.kombinacija.strip())
        return {"dodato": nov}
    finally:
        conn.close()


@app.delete("/api/tiketi/{tiket_id}")
def api_obrisi_tiket(tiket_id: int):
    conn = baza.konekcija()
    try:
        baza.obrisi_tiket(conn, tiket_id)
        return {"ok": True}
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Dnevnik odigranih kombinacija (PLAN_TIKETI_GRADITELJ §3)
# ---------------------------------------------------------------------------

class OdigranoZahtev(BaseModel):
    brojevi: list[int]
    kolo: int | None = None          # None → sledeće kolo
    izvor: str = "rucno"
    napomena: str | None = None
    potvrdi: bool = False            # upis za već izvučeno kolo traži potvrdu
    loto_plus: bool = False          # uplaćen i Loto plus: isti tiket u drugom izvlačenju


def _brojevi_iz_teksta(s):
    delovi = [d for d in re.split(r"[^0-9]+", (s or "").strip()) if d]
    return [int(d) for d in delovi]


@app.get("/api/odigrano")
def api_odigrano():
    conn = _konekcija_tiketa()
    try:
        return {"redovi": odigrano.lista(conn, _izvucena_plus()),
                "sledece_kolo": odigrano.sledece_kolo(conn),
                "poslednje_kolo": odigrano.poslednje_kolo(conn)}
    finally:
        conn.close()


@app.get("/api/odigrano/slicnost")
def api_odigrano_slicnost(brojevi: str):
    """Poklapanje kombinacije sa svim izvučenim kolima — prikazuje se dok se kuca."""
    conn = _konekcija_tiketa()
    try:
        return odigrano.slicnost(razlicitost.istorija_iz_conn(conn), _brojevi_iz_teksta(brojevi))
    except ValueError as e:
        raise HTTPException(400, str(e))
    finally:
        conn.close()


@app.get("/api/odigrano/pregled")
def api_odigrano_pregled():
    """Kumulativni pregled ocenjenih tiketa (§5). Prvi poziv posle promene istorije ~3 s."""
    conn = _konekcija_tiketa()
    try:
        return odigrano.pregled(conn)
    finally:
        conn.close()


@app.post("/api/odigrano")
def api_dodaj_odigrano(z: OdigranoZahtev):
    try:
        komb = odigrano.normalizuj(z.brojevi)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if not odigrano.ispravan_izvor(z.izvor):
        raise HTTPException(400, f"Nepoznat izvor: {z.izvor}")
    conn = _konekcija_tiketa()
    try:
        kolo = z.kolo if z.kolo is not None else odigrano.sledece_kolo(conn)
        if kolo is None:
            raise HTTPException(400, "Baza nema nijedno kolo — unesi kolo ručno.")
        if not odigrano.ispravno_kolo(kolo):
            raise HTTPException(400, "Kolo mora biti u obliku godina·1000 + broj (npr. 2026081).")
        if kolo in odigrano.izvucena_kola(conn) and not z.potvrdi:
            # 409: UI pita korisnika i šalje ponovo sa potvrdi=True
            raise HTTPException(409, f"Kolo {kolo} je već izvučeno.")
        novi = baza.dodaj_odigrano(conn, kolo, odigrano.u_csv(komb), z.izvor,
                                   (z.napomena or "").strip() or None, z.loto_plus)
        if novi is not None:
            # upis za već izvučeno kolo (ili već izvučen Loto plus) → odmah ocena
            odigrano.oceni_sve(conn, _izvucena_plus())
        return {"dodato": novi is not None, "id": novi, "kolo": kolo}
    finally:
        conn.close()


@app.delete("/api/odigrano/{red_id}")
def api_obrisi_odigrano(red_id: int):
    conn = _konekcija_tiketa()
    try:
        baza.obrisi_odigrano(conn, red_id)
        return {"ok": True}
    finally:
        conn.close()


class LotoPlusZahtev(BaseModel):
    loto_plus: bool


@app.put("/api/odigrano/{red_id}/loto-plus")
def api_odigrano_loto_plus(red_id: int, z: LotoPlusZahtev):
    """Naknadno označavanje da je za tiket uplaćen Loto plus (ili ispravka)."""
    conn = _konekcija_tiketa()
    try:
        if not baza.postavi_loto_plus(conn, red_id, z.loto_plus):
            raise HTTPException(404, "Tiket ne postoji.")
        odigrano.oceni_sve(conn, _izvucena_plus())
        return {"ok": True}
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Graditelj kombinacije (PLAN_TIKETI_GRADITELJ §7)
# ---------------------------------------------------------------------------

_PRAVILA_GRADITELJA = ("dekada_max", "uzastopni_max", "istorija_max",
                       "zbir_min", "zbir_max", "parni_min", "parni_max")


class GraditeljZahtev(BaseModel):
    w: int = konfig.GRADITELJ_W            # 0 = sva kola
    bazen: int = konfig.GRADITELJ_BAZEN
    tezine: list[float] = list(konfig.GRADITELJ_TEZINE)
    pravila: dict[str, int | None] | None = None   # None → podrazumevana (konfig)


@app.post("/api/graditelj/sklopi")
def api_graditelj_sklopi(z: GraditeljZahtev):
    """Ceo tok: potencijal → signali bazena → sklapanje. Jedan poziv, ~0,1 s."""
    if z.w < 0 or len(z.tezine) != 3 or any(t < 0 for t in z.tezine):
        raise HTTPException(400, "Neispravan prozor ili težine.")
    pravila = None
    if z.pravila is not None:
        nepoznata = set(z.pravila) - set(_PRAVILA_GRADITELJA)
        if nepoznata:
            raise HTTPException(400, f"Nepoznata pravila: {', '.join(sorted(nepoznata))}")
        pravila = {k: v for k, v in z.pravila.items() if v is not None}
    conn = baza.konekcija()
    try:
        istorija_ = razlicitost.istorija_iz_conn(conn)
    finally:
        conn.close()
    if len(istorija_) < 2:
        raise HTTPException(400, "Premalo kola u bazi.")
    rez = graditelj.sklopi(istorija_, z.w, z.bazen, z.tezine, pravila)
    rez["podrazumevano"] = {"w": konfig.GRADITELJ_W, "bazen": konfig.GRADITELJ_BAZEN,
                            "tezine": list(konfig.GRADITELJ_TEZINE),
                            "pravila": konfig.GRADITELJ_PRAVILA}
    return rez


# ---------------------------------------------------------------------------
# Bektest
# ---------------------------------------------------------------------------

class BektestZahtev(BaseModel):
    kolo: int
    bazen: list[int] = []
    opis: str = ""
    tip: str = "lista"                     # 'lista' ili 'ceo_bazen'
    kombinacije: list[list[int]] | None = None


@app.get("/api/bektest")
def api_bektest():
    conn = baza.konekcija()
    try:
        return baza.svi_bektestovi(conn)
    finally:
        conn.close()


@app.post("/api/bektest")
def api_sacuvaj_bektest(z: BektestZahtev):
    conn = baza.konekcija()
    try:
        nov = baza.sacuvaj_bektest(conn, z.kolo, z.bazen, z.opis, z.tip, z.kombinacije)
        return {"sacuvano": nov}
    finally:
        conn.close()


@app.delete("/api/bektest/{bektest_id}")
def api_obrisi_bektest(bektest_id: int):
    conn = baza.konekcija()
    try:
        baza.obrisi_bektest(conn, bektest_id)
        return {"ok": True}
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Prognoza (predviđanje jednog broja — statistički eksperiment)
# ---------------------------------------------------------------------------

@app.get("/api/prognoza/predlozi")
def api_prognoza_predlozi(period: int = 0):
    """Uživo predlozi za sledeće kolo; računa i zaključava ih ako ne postoje."""
    conn = baza.konekcija()
    try:
        return prognoza.generisi_uzivo(conn, period)
    finally:
        conn.close()


@app.post("/api/prognoza/preracunaj")
def api_prognoza_preracunaj(period: int = 0):
    """Eksplicitno preračunava neocenjene uživo predloge (npr. posle promene perioda)."""
    conn = baza.konekcija()
    try:
        return prognoza.preracunaj_uzivo(conn, period)
    finally:
        conn.close()


@app.get("/api/prognoza/rezultati")
def api_prognoza_rezultati(izvor: str = "uzivo"):
    """Statistika po metodu + serije za kumulativni grafikon (jedan izvor: uzivo|retro)."""
    if izvor not in ("uzivo", "retro"):
        raise HTTPException(400, "izvor mora biti 'uzivo' ili 'retro'")
    conn = baza.konekcija()
    try:
        return {"statistika": prognoza.statistika(conn, izvor),
                "grafikon": prognoza.serije(conn, izvor), "izvor": izvor}
    finally:
        conn.close()


@app.get("/api/prognoza/istorija")
def api_prognoza_istorija(izvor: str = "", metod: str = "", limit: int = 50):
    """Poslednje prognoze (podrazumevano 50), sa izvučenim brojevima ciljnog kola."""
    conn = baza.konekcija()
    try:
        redovi = baza.prognoze_lista(conn, izvor or None, metod or None, limit, samo_ocenjene=False)
        kola = {r["kolo"] for r in redovi}
        izvuceni = {}
        for k in kola:
            red = conn.execute(
                "SELECT b1,b2,b3,b4,b5,b6,b7 FROM istorijski_rezultati WHERE kolo=?", (k,)).fetchone()
            if red:
                izvuceni[k] = list(red)
        for r in redovi:
            r["izvuceni"] = izvuceni.get(r["kolo"])
        return redovi
    finally:
        conn.close()


@app.post("/api/prognoza/retro")
def api_prognoza_retro():
    """Pokreće retroaktivni bektest (jednobrojni + kombinacijski; briše stare retro redove)."""
    conn = baza.konekcija()
    try:
        return prognoza.retro_bektest(conn)
    finally:
        conn.close()


# --- Kombinacijske prognoze (PLAN_PROGNOZA_KOMBINACIJE §7) ---

@app.get("/api/prognoza/komb/predlozi")
def api_prognoza_komb_predlozi(period: int = 0):
    conn = baza.konekcija()
    try:
        return prognoza.generisi_uzivo_komb(conn, period)
    finally:
        conn.close()


@app.post("/api/prognoza/komb/preracunaj")
def api_prognoza_komb_preracunaj(period: int = 0):
    conn = baza.konekcija()
    try:
        return prognoza.preracunaj_uzivo_komb(conn, period)
    finally:
        conn.close()


@app.get("/api/prognoza/komb/rezultati")
def api_prognoza_komb_rezultati(izvor: str = "uzivo"):
    if izvor not in ("uzivo", "retro"):
        raise HTTPException(400, "izvor mora biti 'uzivo' ili 'retro'")
    conn = baza.konekcija()
    try:
        return {"statistika": prognoza.statistika_komb(conn, izvor),
                "grafikon": prognoza.serije_komb(conn, izvor), "izvor": izvor}
    finally:
        conn.close()


@app.get("/api/prognoza/komb/histogram")
def api_prognoza_komb_histogram(izvor: str = "uzivo", metod: str = ""):
    conn = baza.konekcija()
    try:
        return prognoza.histogram_komb(conn, izvor, metod or None)
    finally:
        conn.close()


@app.get("/api/prognoza/komb/istorija")
def api_prognoza_komb_istorija(izvor: str = "", metod: str = "", limit: int = 50):
    conn = baza.konekcija()
    try:
        redovi = baza.prognoze_lista(conn, izvor or None, metod or None, limit,
                                     samo_ocenjene=False, vrsta="komb")
        kola = {r["kolo"] for r in redovi}
        izvuceni = {}
        for k in kola:
            red = conn.execute(
                "SELECT b1,b2,b3,b4,b5,b6,b7 FROM istorijski_rezultati WHERE kolo=?", (k,)).fetchone()
            if red:
                izvuceni[k] = list(red)
        for r in redovi:
            r["izvuceni"] = izvuceni.get(r["kolo"])
            r["komb_lista"] = [int(x) for x in (r["kombinacija"] or "").split(",") if x.strip()]
        return redovi
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Različitost (analiza preklapanja kombinacija)
# ---------------------------------------------------------------------------

@app.get("/api/razlicitost")
def api_razlicitost(period: int = 0):
    """Sve analize različitosti (keširano po periodu; rekordi uvek cela istorija)."""
    kljuc = ("razlicitost", period, _kes().get("verzija", 0))
    if kljuc not in _kes():
        conn = baza.konekcija()
        try:
            _kes()[kljuc] = razlicitost.sve_analize(conn, period)
        finally:
            conn.close()
    return _kes()[kljuc]


@app.get("/api/razlicitost/profil")
def api_razlicitost_profil(period: int = 0, tip: str = "sredina"):
    """Samo Analiza 4 za dati profil (brza promena dropdown-a bez preračuna ostatka)."""
    conn = baza.konekcija()
    try:
        return razlicitost.analiza_profil(razlicitost.istorija_iz_conn(conn), period, tip)
    finally:
        conn.close()


@app.get("/api/razlicitost/par")
def api_razlicitost_par(a: int, b: int, period: int = 0):
    """Detalj ćelije toplotne mape ko-okurencije (par a,b)."""
    if not (1 <= a <= konfig.MAX_BROJ and 1 <= b <= konfig.MAX_BROJ) or a == b:
        raise HTTPException(400, "Neispravan par brojeva.")
    conn = baza.konekcija()
    try:
        return razlicitost.ko_okurencija_par(razlicitost.istorija_iz_conn(conn), a, b, period)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Istraži istoriju (vremeplov) — UPUTSTVO_PROGRAMER_ISTORIJA.md, Faza 1
# granica = poslednje poznato kolo (uključivo); cilj = prvo kolo posle nje.
# Svi endpointi traže eksplicitnu `granica` (bez fallbacka na celu bazu → 422).
# ---------------------------------------------------------------------------

@app.get("/api/istorija/granice")
def api_istorija_granice():
    """Meta bez analize: najstarije/najnovije kolo i ukupno (bootstrap taba)."""
    conn = baza.konekcija()
    try:
        return istorija.granice(conn)
    finally:
        conn.close()


@app.get("/api/istorija/kontekst")
def api_istorija_kontekst(granica: int, prozor: int = 0):
    """Sve za početni ekran u jednom pozivu: prozor kola, cilj, granica, navigacija."""
    conn = baza.konekcija()
    try:
        return istorija.kontekst(conn, granica, prozor)
    finally:
        conn.close()


@app.get("/api/istorija/kola")
def api_istorija_kola(granica: int, prozor: int = 0):
    """Samo lista kola ≤ granica (poslednjih prozor) — za osvežavanje tabele."""
    conn = baza.konekcija()
    try:
        return istorija.kola_do(conn, granica, prozor)
    finally:
        conn.close()


@app.get("/api/istorija/kolo/{kolo}")
def api_istorija_kolo(kolo: int):
    """Detalj jednog kola + prethodno/sledeće (za klik u tabeli)."""
    conn = baza.konekcija()
    try:
        d = istorija.detalj_kola(conn, kolo)
        if d is None:
            raise HTTPException(404, f"Kolo {kolo} ne postoji u bazi.")
        return d
    finally:
        conn.close()


@app.get("/api/istorija/broj/{broj}")
def api_istorija_broj(broj: int, granica: int, prozor: int = 0):
    """Istorija jednog broja na granici (pojavljivanja, razmaci, pozicije, timeline)."""
    if not (1 <= broj <= konfig.MAX_BROJ):
        raise HTTPException(400, f"Broj {broj} nije u opsegu 1-{konfig.MAX_BROJ}.")
    conn = baza.konekcija()
    try:
        return istorija.detalj_broja(conn, broj, granica, prozor)
    finally:
        conn.close()


@app.get("/api/istorija/razlicitost")
def api_istorija_razlicitost(cilj: int, prozor: int = 0):
    """Preklapanje izvučenog kola `cilj` sa istorijom pre njega (Faza 3)."""
    conn = baza.konekcija()
    try:
        d = istorija.razlicitost_cilja(conn, cilj, prozor)
        if d is None:
            raise HTTPException(404, f"Kolo {cilj} ne postoji u bazi.")
        return d
    finally:
        conn.close()


@app.get("/api/istorija/rangiranje")
def api_istorija_rangiranje(granica: int, prozor: int = 0):
    """Rangiranje brojeva (frekvencija/Bajes/hibrid) kakvo bi bilo na granici (Faza 3)."""
    conn = baza.konekcija()
    try:
        return istorija.rangiranje(conn, granica, prozor)
    finally:
        conn.close()


@app.get("/api/istorija/prognoza")
def api_istorija_prognoza(granica: int):
    """Vremeplov: šta bi sistem predvideo na granici, za cilj (Faza 4)."""
    conn = baza.konekcija()
    try:
        p = istorija.prognoza_u_tacki(conn, granica)
        if p is None:
            raise HTTPException(404, f"Nema kola ≤ {granica} u bazi.")
        return p
    finally:
        conn.close()


@app.get("/api/istorija/prognoza/ishod")
def api_istorija_prognoza_ishod(granica: int):
    """Vremeplov: prognoza na granici + stvarni ishod cilja + evaluacija (Faza 4)."""
    conn = baza.konekcija()
    try:
        p = istorija.prognoza_ishod(conn, granica)
        if p is None:
            raise HTTPException(404, f"Nema kola ≤ {granica} u bazi.")
        return p
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Istorija / unos kola / uvoz
# ---------------------------------------------------------------------------

class KoloZahtev(BaseModel):
    kolo: int
    datum: str
    brojevi: list[int]


def _validiraj_brojeve(brojevi):
    if len(brojevi) != konfig.BROJEVA_U_KOMBINACIJI:
        raise HTTPException(400, f"Potrebno je tačno {konfig.BROJEVA_U_KOMBINACIJI} brojeva.")
    if len(set(brojevi)) != len(brojevi):
        raise HTTPException(400, "Svi brojevi moraju biti jedinstveni.")
    for b in brojevi:
        if not (1 <= b <= konfig.MAX_BROJ):
            raise HTTPException(400, f"Broj {b} nije u opsegu 1-{konfig.MAX_BROJ}.")


@app.get("/api/istorija")
def api_istorija(limit: int = 50):
    conn = baza.konekcija()
    try:
        redovi = conn.execute(
            "SELECT * FROM istorijski_rezultati ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in redovi]
    finally:
        conn.close()


@app.post("/api/istorija")
def api_dodaj_kolo(z: KoloZahtev):
    _validiraj_brojeve(z.brojevi)
    conn = baza.konekcija()
    try:
        rezime = bektest.dodaj_kolo_i_proveri(conn, z.kolo, z.datum, z.brojevi)
    finally:
        conn.close()
    # Dnevnik je zajednički (baza Lota) i ocenjuje se protiv oba izvlačenja; bektest
    # gleda samo bazu izabrane igre, pa broj ocenjenih tiketa daje ovaj prolaz.
    _oceni_odigrano()
    conn = _konekcija_tiketa()
    try:
        rezime["ocenjeno_odigranih"] = odigrano.broj_za_kolo(
            conn, z.kolo, samo_plus=konfig.aktivna_igra() == konfig.LOTO_PLUS)
    finally:
        conn.close()
    _invalidiraj()
    _posle_promene_istorije()
    return rezime


@app.put("/api/istorija/{unos_id}")
def api_izmeni_kolo(unos_id: int, z: KoloZahtev):
    _validiraj_brojeve(z.brojevi)
    conn = baza.konekcija()
    try:
        baza.izmeni_kolo(conn, unos_id, z.kolo, z.datum, z.brojevi)
    finally:
        conn.close()
    _oceni_odigrano()
    _invalidiraj()
    return {"ok": True}


@app.delete("/api/istorija/{unos_id}")
def api_obrisi_kolo(unos_id: int):
    conn = baza.konekcija()
    try:
        baza.obrisi_kolo(conn, unos_id)
    finally:
        conn.close()
    _oceni_odigrano()
    _invalidiraj()
    return {"ok": True}


@app.post("/api/uvoz")
async def api_uvoz(fajl: UploadFile = File(...), zameni: bool = False):
    """Uvoz CSV/Excel: kolone kolo, datum, b1..b7.

    zameni=False -> dodaje kola postojećoj istoriji (duplikati se preskaču).
    zameni=True  -> prvo pravi backup, obriše SVU istoriju, pa uveze iz fajla (čist uvoz).
    """
    sadrzaj = await fajl.read()
    try:
        if fajl.filename.lower().endswith((".xlsx", ".xls")):
            df = pd.read_excel(io.BytesIO(sadrzaj))
        else:
            df = pd.read_csv(io.BytesIO(sadrzaj))
    except Exception as e:
        raise HTTPException(400, f"Ne mogu da pročitam fajl: {e}")

    obavezne = ["kolo", "datum"] + konfig.KOLONE_ZA_BROJEVE
    if not all(c in df.columns for c in obavezne):
        raise HTTPException(400, f"Fajl mora imati kolone: {', '.join(obavezne)}")

    # Validacija sadržaja PRE brisanja (da ne obrišemo istoriju zbog lošeg fajla)
    try:
        redovi = []
        for i, (_, red) in enumerate(df.iterrows(), start=2):  # 2 = prvi red posle zaglavlja
            brojevi = [int(red[c]) for c in konfig.KOLONE_ZA_BROJEVE]
            for b in brojevi:
                if not (1 <= b <= konfig.MAX_BROJ):
                    raise ValueError(f"red {i}: broj {b} van opsega 1-{konfig.MAX_BROJ}")
            if len(set(brojevi)) != konfig.BROJEVA_U_KOMBINACIJI:
                raise ValueError(f"red {i}: ponovljeni brojevi {brojevi}")
            redovi.append((int(red["kolo"]), str(red["datum"]), brojevi))
    except Exception as e:
        raise HTTPException(400, f"Neispravan sadržaj fajla: {e}")

    backup_putanja = None
    conn = baza.konekcija()
    obrisano = 0
    uvezeno = 0
    try:
        if zameni:
            backup_putanja = baza.napravi_backup()
            obrisano = baza.obrisi_svu_istoriju(conn)
            # retro prognoze postaju nevažeće nad novom istorijom; uživo se zadržavaju
            baza.obrisi_retro_prognoze(conn)
        for kolo, datum, brojevi in redovi:
            if baza.dodaj_kolo(conn, kolo, datum, brojevi):
                uvezeno += 1
    finally:
        conn.close()
    _oceni_odigrano()
    _invalidiraj()
    _posle_promene_istorije()
    return {
        "uvezeno": uvezeno,
        "ukupno_u_fajlu": len(df),
        "zamenjeno": zameni,
        "obrisano": obrisano,
        "backup": os.path.basename(backup_putanja) if backup_putanja else None,
    }


# ---------------------------------------------------------------------------
# Sinteza (PLAN_SINTEZA.md) — svi metodi i testovi u istoj tabeli, ista korekcija.
# Ne računa nijednu novu evaluaciju: čita rezultate retro-bektesta i testove.
# ---------------------------------------------------------------------------

@app.get("/api/sinteza")
def api_sinteza(izvor: str = "retro", period: int = 0):
    """Svi redovi Sinteze + globalna rečenica. `izvor`: 'retro' ili 'uzivo'.

    Keširano po izvoru; keš pada na svaku promenu podataka (isti `_invalidiraj`
    kao ostale strane), pa i pri unosu kola i pri ponovnom retro-bektestu.
    """
    if izvor not in ("retro", "uzivo"):
        raise HTTPException(400, "Izvor mora biti 'retro' ili 'uzivo'.")
    kljuc = ("sinteza", izvor, period, _kes().get("verzija", 0))
    if kljuc not in _kes():
        conn = baza.konekcija()
        try:
            _kes()[kljuc] = sinteza.sakupi(conn, izvor, period)
        finally:
            conn.close()
    return _kes()[kljuc]


@app.get("/api/sinteza/metod/{metod}")
def api_sinteza_metod(metod: str, izvor: str = "retro"):
    """Detalj jednog reda: krivulja kroz vreme ili histogram testa."""
    if izvor not in ("retro", "uzivo"):
        raise HTTPException(400, "Izvor mora biti 'retro' ili 'uzivo'.")
    kljuc = ("sinteza_metod", metod, izvor, _kes().get("verzija", 0))
    if kljuc not in _kes():
        conn = baza.konekcija()
        try:
            rezultat = sinteza.detalj_metoda(conn, metod, izvor)
        finally:
            conn.close()
        if rezultat is None:
            raise HTTPException(404, f"Nepoznat red Sinteze: {metod}")
        _kes()[kljuc] = rezultat
    return _kes()[kljuc]


@app.get("/api/sinteza/rang")
def api_sinteza_rang():
    """Četiri testa nad rangom kombinacije + frekvencija brojeva, sa histogramima."""
    conn = baza.konekcija()
    try:
        istorija = razlicitost.istorija_iz_conn(conn)
        if len(istorija) < 2:
            raise HTTPException(400, "Premalo kola za testove ranga.")
        return razlicitost.analize_ranga(istorija)
    finally:
        conn.close()


@app.post("/api/sinteza/osvezi")
def api_sinteza_osvezi():
    """Ponovo pokreće retro-bektest (eksplicitno — traje nekoliko sekundi)."""
    conn = baza.konekcija()
    try:
        rezultat = prognoza.retro_bektest(conn)
    finally:
        conn.close()
    _invalidiraj()
    return rezultat


# ---------------------------------------------------------------------------
# Sekvencijalni prediktor (PLAN_SEKVENCIJALNI_PREDIKTOR §4)
# ---------------------------------------------------------------------------

@app.get("/api/sekv/stanje")
def api_sekv_stanje():
    """Težine, K, pojas, broj kola i OBA izlaza za sledeće kolo (PLAN_KORAK_IZBORA §2.1).

    Tiket se ovde računa sa podrazumevanim filterima Generatora, pa odgovor ostaje
    keširan. Kad korisnik promeni filtere na tabu Generator, UI traži tiket ponovo
    preko /api/sekv/tiket — ista funkcija, drugi filteri.
    """
    kljuc = ("sekv_stanje", _kes().get("verzija", 0))
    if kljuc not in _kes():
        conn = baza.konekcija()
        try:
            _kes()[kljuc] = sekvencijalni.stanje_api(conn, analiza=_analiza(0))
        finally:
            conn.close()
    return _kes()[kljuc]


class SekvTiketZahtev(BaseModel):
    filteri: dict = {}
    period: int = 0
    granica: int | None = None            # vremeplov: tiket za stari korak


@app.post("/api/sekv/tiket")
def api_sekv_tiket(z: SekvTiketZahtev):
    """Tiket Generatora iz bazena sekvencijalnog modela, sa filterima korisnika.

    Bez `granica` je bazen onaj za sledeće kolo; sa njom je bazen zapisan uz prvi
    korak posle granice, a analitika vidi samo kola ≤ granica — isto pravilo protiv
    curenja kao svuda na strani „Istraži istoriju".
    """
    conn = baza.konekcija()
    try:
        a = _analiza(z.period, z.granica)
        if z.granica is None:
            st = sekvencijalni.stanje_api(conn, analiza=a, filteri=z.filteri)
            return {"granica": None, "ciljno_kolo": st["ciljno_kolo"],
                    "bazen": st["bazen"], "tiket": st["tiket"]}
        korak = sekvencijalni.korak_api(conn, z.granica, analiza=a, filteri=z.filteri)
        if korak is None:
            raise HTTPException(404, "Sekvencijalno stanje nije rekonstruisano.")
        return {"granica": z.granica, "ciljno_kolo": korak.get("cilj"),
                "bazen": korak.get("bazen"), "tiket": korak.get("tiket")}
    finally:
        conn.close()


@app.get("/api/sekv/istorija")
def api_sekv_istorija():
    """K_t kroz vreme sa pojasom, plus K po ekspertu i težine kroz vreme."""
    kljuc = ("sekv_istorija", _kes().get("verzija", 0))
    if kljuc not in _kes():
        conn = baza.konekcija()
        try:
            _kes()[kljuc] = sekvencijalni.istorija_api(conn)
        finally:
            conn.close()
    return _kes()[kljuc]


@app.get("/api/sekv/korak")
def api_sekv_korak(granica: int):
    """Vremeplov: šta je model predložio za prvo kolo posle granice i šta se desilo."""
    conn = baza.konekcija()
    try:
        rezultat = sekvencijalni.korak_api(conn, granica, analiza=_analiza(0, granica))
    finally:
        conn.close()
    if rezultat is None:
        raise HTTPException(404, "Sekvencijalno stanje nije rekonstruisano.")
    return rezultat


@app.post("/api/sekv/rekonstruisi")
def api_sekv_rekonstruisi():
    """Ponovo prolazi celu istoriju od nule (traje nekoliko sekundi)."""
    conn = baza.konekcija()
    try:
        rezultat = sekvencijalni.rekonstruisi(conn)
    finally:
        conn.close()
    _invalidiraj()
    return rezultat


# ---------------------------------------------------------------------------
# Mapa kombinacija (plan_mapa_kombinacija.md, Faza 2)
# Pločice su statika (/mapa/{sloj}/{z}/{x}/{y}.png), ovde je samo ono što se
# računa: šta je na ćeliji i gde je uneta kombinacija.
# ---------------------------------------------------------------------------

MAPA_DIR = os.path.join(STATIC_DIR, "mapa")


def _mapa_slojevi():
    """Slojevi za koje su pločice zaista generisane i slažu se sa rasporedom."""
    slojevi = []
    for naziv, osobina in mapa.OSOBINE.items():
        put = os.path.join(MAPA_DIR, naziv, "meta.json")
        if not os.path.isfile(put):
            continue
        try:
            with open(put, encoding="utf-8") as f:
                meta = json.load(f)
        except (OSError, ValueError):
            continue
        if (meta.get("red_krive") != mapa.RED_KRIVE
                or meta.get("dimenzija") != mapa.DIMENZIJA):
            continue    # stare pločice za drugi raspored — ne nudi ih
        if osobina.get("iz_baze") and konfig.aktivna_igra() != konfig.PODRAZUMEVANA_IGRA:
            continue    # pločice su pečene iz baze glavnog Lota (generisi_mapu.py)
        sloj = {"sloj": naziv, "opis": osobina["opis"], "tip": osobina["tip"],
                "min": meta["min"], "max": meta["max"],
                "iz_baze": bool(osobina.get("iz_baze")),
                "generisano": meta.get("generisano")}
        if sloj["iz_baze"]:
            # `ocena` je pečena za jedno stanje baze; aplikacija to mora da kaže,
            # jer se pločice ne osvežavaju pri unosu novog kola
            sloj.update({"granica": meta.get("granica"),
                         "broj_kola": meta.get("broj_kola"),
                         "strategija_svezine": meta.get("strategija_svezine")})
        slojevi.append(sloj)
    return slojevi


def _mapa_detalj(conn, brojevi):
    """Detalj jedne kombinacije: mesto na mapi, osobine i odnos prema izvučenim."""
    d = mapa.detalj_kombinacije(brojevi)
    sve_izvuceno = razlicitost.istorija_iz_conn(conn)
    trazena = tuple(d["brojevi"])
    d["izvucena"] = [kolo for kolo, br in sve_izvuceno if tuple(sorted(br)) == trazena]
    d["preklapanje"] = (razlicitost.preklapanje_sa_istorijom(sve_izvuceno, d["brojevi"])
                        if sve_izvuceno else None)
    return d


@app.get("/api/mapa/info")
def api_mapa_info():
    """Raspored, dostupni slojevi i skala boja — bootstrap taba."""
    conn = baza.konekcija()
    try:
        broj_kola = conn.execute("SELECT COUNT(*) FROM istorijski_rezultati").fetchone()[0]
    finally:
        conn.close()
    return {
        "dimenzija": mapa.DIMENZIJA,
        "velicina_plocice": mapa.VELICINA_PLOCICE,
        "max_zoom": mapa.MAX_ZOOM,
        "ukupno_kombinacija": mapa.UKUPNO_KOMBINACIJA,
        "praznih_celija": mapa.DIMENZIJA * mapa.DIMENZIJA - mapa.UKUPNO_KOMBINACIJA,
        "broj_kola": int(broj_kola),
        "slojevi": _mapa_slojevi(),
        "skala_boja": ["#%02x%02x%02x" % boja for boja in mapa.SKALA_BOJA],
    }


def _tacke(rangovi, oznake):
    """Rangovi -> tačke sa ćelijom i preklapanjem sa prethodnom tačkom u nizu.

    Preklapanje (boja segmenta putanje) računa `mapa.preklapanja_uzastopnih`, koja
    ide na isti pojam kao strana „Različitost" — stvarne i kontrolne tačke se ne
    mere na dva načina.
    """
    x, y = mapa.hilbert_xy(rangovi) if rangovi else ([], [])
    kombinacije = [mapa.unrang(r) for r in rangovi]
    preklapanja = mapa.preklapanja_uzastopnih(kombinacije)
    return [{
        "kolo": oznake[i],
        "rang": int(r),
        "x": int(x[i]),
        "y": int(y[i]),
        "preklapanje_sa_prethodnim": preklapanja[i],
    } for i, r in enumerate(rangovi)]


@app.get("/api/mapa/tacke")
def api_mapa_tacke(granica: int | None = None):
    """Izvučene kombinacije kao tačke na mapi, hronološki (granica=None → sve)."""
    conn = baza.konekcija()
    try:
        izvucena = razlicitost.istorija_iz_conn(conn)
    finally:
        conn.close()
    if granica is not None:
        izvucena = [(kolo, br) for kolo, br in izvucena if kolo <= granica]
    rangovi = [mapa.rang(br) for _kolo, br in izvucena]
    return {"granica": granica, "broj": len(rangovi),
            "tacke": _tacke(rangovi, [kolo for kolo, _br in izvucena])}


@app.get("/api/mapa/slucajno")
def api_mapa_slucajno(n: int | None = None, seed: int = mapa.SEED_KONTROLE):
    """Kontrolni sloj: isto toliko slučajnih kombinacija, isti oblik odgovora.

    Bez `n` uzima onoliko tačaka koliko ima izvučenih kola, da bi dve slike bile
    uporedive po broju tačaka, a ne samo po rasporedu.
    """
    if n is None:
        conn = baza.konekcija()
        try:
            n = conn.execute("SELECT COUNT(*) FROM istorijski_rezultati").fetchone()[0]
        finally:
            conn.close()
    if not (0 <= n <= 20000):
        raise HTTPException(400, "Broj tačaka mora biti između 0 i 20000.")
    rangovi = [int(r) for r in mapa.slucajni_rangovi(n, seed)]
    return {"seed": int(seed), "broj": len(rangovi),
            "tacke": _tacke(rangovi, [None] * len(rangovi))}


@app.get("/api/mapa/komb")
def api_mapa_komb(x: int, y: int):
    """Šta je na ćeliji (x, y): kombinacija, osobine i preklapanje sa izvučenim."""
    try:
        d = mapa.detalj_celije(x, y)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if d["brojevi"] is None:
        return d            # prazan deo krive: nema kombinacije na toj ćeliji
    conn = baza.konekcija()
    try:
        return _mapa_detalj(conn, d["brojevi"])
    finally:
        conn.close()


@app.get("/api/mapa/skokovi")
def api_mapa_skokovi(granica: int | None = None, seed: int = mapa.SEED_KONTROLE):
    """Sekcija „Test": raspodela dužina skokova po mapi, stvarno vs. kontrolno.

    Skok je udaljenost dve uzastopne tačke na mreži. Ovo nije nova statistika nego
    isti test različitosti u drugom obliku: ako izvlačenja nisu slučajna, skokovi
    stvarnih kola moraju izgledati drugačije od kontrolnih.
    """
    conn = baza.konekcija()
    try:
        izvucena = razlicitost.istorija_iz_conn(conn)
    finally:
        conn.close()
    if granica is not None:
        izvucena = [(kolo, br) for kolo, br in izvucena if kolo <= granica]

    ivice = mapa.ivice_skokova()
    rangovi = [mapa.rang(br) for _kolo, br in izvucena]
    kontrolni = [int(r) for r in mapa.slucajni_rangovi(len(rangovi), seed)]

    def _hist(niz):
        if not niz:
            return mapa.histogram_skokova([], ivice)
        x, y = mapa.hilbert_xy(niz)
        return mapa.histogram_skokova(mapa.duzine_skokova(x, y), ivice)

    return {
        "granica": granica,
        "seed": int(seed),
        "broj_kola": len(rangovi),
        "dimenzija": mapa.DIMENZIJA,
        "ivice": [round(float(v), 1) for v in ivice],
        "sredine": [round(float((ivice[i] + ivice[i + 1]) / 2), 1) for i in range(len(ivice) - 1)],
        "stvarno": _hist(rangovi),
        "slucajno": _hist(kontrolni),
    }


@app.get("/api/mapa/zone")
def api_mapa_zone(strana: int = mapa.PODRAZUMEVANA_STRANA_ZONA, granica: int | None = None,
                  seed: int = mapa.SEED_KONTROLE):
    """Test ravnomernosti: hi-kvadrat nad zonama mape, stvarno vs. kontrolno.

    Ovo je test pristrasnosti bubnja, ne predviđanje: ako je izvlačenje
    ravnomerno, kola padaju u zone srazmerno njihovoj veličini. Kontrolni set
    (isti broj slučajnih kombinacija) pokazuje kako izgleda „ispravan" ishod.
    """
    if strana not in mapa.STRANE_ZONA:
        raise HTTPException(400, f"Broj zona po strani mora biti jedan od {list(mapa.STRANE_ZONA)}.")
    conn = baza.konekcija()
    try:
        izvucena = razlicitost.istorija_iz_conn(conn)
    finally:
        conn.close()
    if granica is not None:
        izvucena = [(kolo, br) for kolo, br in izvucena if kolo <= granica]
    rangovi = [mapa.rang(br) for _kolo, br in izvucena]
    kontrolni = mapa.slucajni_rangovi(len(rangovi), seed)
    return {
        "granica": granica,
        "seed": int(seed),
        "dimenzija": mapa.DIMENZIJA,
        "ukupno_kombinacija": mapa.UKUPNO_KOMBINACIJA,
        "strane": list(mapa.STRANE_ZONA),
        "stvarno": mapa.test_ravnomernosti(rangovi, strana),
        "slucajno": mapa.test_ravnomernosti(kontrolni, strana),
    }


@app.get("/api/mapa/rang")
def api_mapa_rang(brojevi: str):
    """„Gde je moj tiket": 7 brojeva -> rang, ćelija na mapi i isti detalj."""
    b = _brojevi_iz_teksta(brojevi)
    conn = baza.konekcija()
    try:
        return _mapa_detalj(conn, b)
    except ValueError as e:
        raise HTTPException(400, str(e))
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Test haosa — Ljapunov, Takens (korelaciona dimenzija), predviđanje suseda
# ---------------------------------------------------------------------------

@app.get("/api/haos")
def api_haos(serija: str = "zbir", m: int = haos.PODRAZUMEVANO_M):
    """Sva tri testa haosa nad izvučenim kolima, uvek naspram izmešanih surogata,
    i isti testovi nad Henonovom mapom kao primer kako izgleda pravi haos.
    Računa se nekoliko sekundi, pa se pamti dok se podaci ne promene."""
    if serija not in haos.SERIJE:
        raise HTTPException(400, f"Serija mora biti jedna od {list(haos.SERIJE)}.")
    if m not in haos.DIMENZIJE:
        raise HTTPException(400, f"Dimenzija mora biti jedna od {list(haos.DIMENZIJE)}.")
    kljuc = ("haos", serija, m, _kes().get("verzija", 0))
    if kljuc not in _kes():
        conn = baza.konekcija()
        try:
            izvucena = razlicitost.istorija_iz_conn(conn)
        finally:
            conn.close()
        _kes()[kljuc] = haos.analiza(izvucena, serija, m)
    return _kes()[kljuc]


# ---------------------------------------------------------------------------
# Laboratorija modela — statistika, numerologija i hibrid naspram slučajnog izbora
# ---------------------------------------------------------------------------

@app.get("/api/laboratorija")
def api_laboratorija(kolo: Optional[int] = None, datum: str = ""):
    """Walk-forward kroz celu istoriju za modele A–D i slučajnu kontrolu, testovi
    redosleda izvlačenja i entropije, plus predlog svakog modela za kolo `kolo`
    (podrazumevano prvo iz rasporeda, inače procena). Test se pamti dok se podaci
    ne promene; predlog se računa uvek."""
    if datum and not laboratorija.parsiraj_datum(datum):
        raise HTTPException(400, "Datum mora biti u obliku GGGG-MM-DD.")
    conn = baza.konekcija()
    try:
        ist = laboratorija.istorija_iz_conn(conn)
    finally:
        conn.close()
    rasp = _raspored()
    kljuc = ("laboratorija", _kes().get("verzija", 0))
    if kljuc not in _kes():
        _kes()[kljuc] = laboratorija.analiza(ist, raspored=rasp)
    rez = dict(_kes()[kljuc])
    if rez.get("ok"):
        rez["predlog"] = laboratorija.predlog(ist, kolo, datum or None, rasp)
    return rez


# ---------------------------------------------------------------------------
# Sidra — od jedne kombinacije sedam: svaki broj + 6 pratilaca iz istog kola
# ---------------------------------------------------------------------------

@app.get("/api/sidra")
def api_sidra(osnova: str = sidra.OSNOVA, brojevi: str = "", kolo: Optional[int] = None, retro: int = 0):
    """Sedam kombinacija iz osnove: tiket modela Laboratorije `osnova` za kolo `kolo`
    (podrazumevano sledeće) ili sopstvenih 7 `brojevi`. Uz retro=1 i provera na istoriji
    i na arhivi 1985–2011 (pamti se dok se podaci ne promene)."""
    conn = baza.konekcija()
    try:
        ist = laboratorija.istorija_iz_conn(conn)
    finally:
        conn.close()
    if len(ist) < laboratorija.MIN_START + 50:
        return {"ok": False, "verzija": sidra.VERZIJA,
                "poruka": f"Za sidra treba bar {laboratorija.MIN_START + 50} kola u bazi."}
    p = laboratorija.predlog(ist, kolo, None, _raspored())
    if brojevi:
        try:
            komb = odigrano.normalizuj([int(x) for x in brojevi.replace(" ", "").split(",") if x])
        except ValueError as e:
            raise HTTPException(400, f"Osnova mora biti 7 različitih brojeva 1–39 ({e}).")
        izvor = "rucno"
    else:
        if osnova not in p["izbori"]:
            raise HTTPException(400, f"Nepoznat model: {osnova}")
        komb, izvor = p["izbori"][osnova], osnova
    rez = {"ok": True, "verzija": sidra.VERZIJA, "osnova_testa": sidra.OSNOVA, "izvor": izvor,
           "modeli": {**laboratorija.MODELI, **laboratorija.NUM_MODELI, **laboratorija.GEM_MODELI,
                      **laboratorija.META_MODELI},
           "izbori": p["izbori"], "kontekst": p["kontekst"],
           "ocekivano_pratilaca": round(sidra.OCEKIVANO_PRATILACA, 4), "p0": round(sidra.P0, 4),
           "ocekivano": round(laboratorija.MU, 4), "alfa": sidra.ALFA,
           "predlog": sidra.predlog(ist, komb)}
    if retro:
        kljuc = ("sidra_retro", _kes().get("verzija", 0))
        if kljuc not in _kes():
            glavna = sidra.retro(ist)
            arhiva = (sidra.retro_arhive() if konfig.aktivna_igra() == konfig.PODRAZUMEVANA_IGRA
                      else {"ok": False, "poruka": "Arhiva 1985–2011 postoji samo za Loto."})
            _kes()[kljuc] = {"glavna": glavna, "arhiva": arhiva, "nalaz": sidra.nalaz(glavna, arhiva)}
        rez["retro"] = _kes()[kljuc]
    return rez


@app.get("/api/sidra/vise")
def api_vise_sidara(brojevi: str, predloga: int = 5, kolo: Optional[int] = None):
    """Predlozi za sledeće (ili zadato) kolo koji svi sadrže zadatih 2–6 sidara."""
    conn = baza.konekcija()
    try:
        ist = laboratorija.istorija_iz_conn(conn)
    finally:
        conn.close()
    if len(ist) < laboratorija.MIN_START + 50:
        return {"ok": False, "poruka": f"Za sidra treba bar {laboratorija.MIN_START + 50} kola u bazi."}
    try:
        rez = sidra.vise_sidara(ist, [int(x) for x in brojevi.replace(" ", "").split(",") if x], predloga)
    except ValueError as e:
        raise HTTPException(400, f"Neispravna sidra: {e}.")
    k = laboratorija.predlog(ist, kolo, None, _raspored())["kontekst"]
    return {"ok": True, "kontekst": k, "p0": round(sidra.P0, 4), **rez}


# ---------------------------------------------------------------------------
# Popularnost kombinacija — koliko ljudi igra dobitnu kombinaciju (službeni izveštaji DLS)
# ---------------------------------------------------------------------------

def _popularnost():
    """Analiza popularnosti; pre računa uvozi nova kola iz podaci/loto_dobitnici.csv.
    Izveštaji su za Loto 7/39, pa se uvek koristi baza Lota, bez obzira na izabranu igru."""
    conn = baza.konekcija(konfig.putanja_baze(konfig.PODRAZUMEVANA_IGRA))
    try:
        if popularnost.uvezi_ako_treba(conn):
            _kes().pop(("popularnost", _kes().get("verzija", 0)), None)
        kljuc = ("popularnost", _kes().get("verzija", 0))
        if kljuc not in _kes():
            _kes()[kljuc] = popularnost.analiza(popularnost.podaci_iz_conn(conn))
        return _kes()[kljuc]
    finally:
        conn.close()


@app.get("/api/popularnost")
def api_popularnost():
    """Indeks popularnosti svakog kola, težine brojeva i šablona, provera na budućnosti
    i nekoliko kombinacija koje model smatra najređe igranim."""
    a = _popularnost()
    rez = {k: v for k, v in a.items() if not k.startswith("_")}
    if a.get("dovoljno"):
        rez["predlog"] = popularnost.najredje(a["_beta"], a["_norm"], koliko=5, nagib5=a["_nagib5"])
    return rez


@app.get("/api/popularnost/oceni")
def api_popularnost_oceni(brojevi: str):
    """Ocena jedne kombinacije: 1 = tipična, 0,6 = igra je oko 40 % manje ljudi."""
    try:
        komb = sorted({int(x) for x in brojevi.replace(" ", "").split(",") if x})
    except ValueError:
        raise HTTPException(400, "Brojevi moraju biti celi brojevi razdvojeni zarezom.")
    if len(komb) != konfig.BROJEVA_U_KOMBINACIJI or komb[0] < 1 or komb[-1] > konfig.MAX_BROJ:
        raise HTTPException(400, f"Potrebno je {konfig.BROJEVA_U_KOMBINACIJI} različitih brojeva 1-{konfig.MAX_BROJ}.")
    a = _popularnost()
    if not a.get("dovoljno"):
        raise HTTPException(400, a.get("poruka", "Nema dovoljno podataka."))
    o4, o5 = popularnost.oceni(komb, a["_beta"], a["_norm"], a["_nagib5"])
    return {"brojevi": komb, "ocena": round(o4, 4), "ocena5": round(o5, 4),
            "sabloni": popularnost.sabloni(komb), "radi": a["radi"]}


def _posle_promene_istorije():
    """Novo kolo pomera raspored: odmah zapiši tikete za sledeće (ako im nije prošao rok)."""
    try:
        _zapisi_pracenje()
    except Exception as e:
        print(f"Praćenje unapred: {e}")


@app.get("/api/pracenje")
def api_pracenje():
    """Praćenje unapred: zapiše tikete za sledeće kolo ako fale, pa vrati ocenu svih
    zapisanih tiketa (po modelu i verziji) i spisak kola."""
    conn = _konekcija_tiketa()
    try:
        zapis = pracenje.zapisi(conn)
        rez = pracenje.oceni(conn)
    finally:
        conn.close()
    rez["poslednji_zapis"] = zapis
    return rez


@app.get("/api/pracenje/izvoz")
def api_pracenje_izvoz():
    """Svi zapisi praćenja kao JSON (rezervna kopija; baza se prenosi ručno)."""
    conn = _konekcija_tiketa()
    try:
        return {"verzija": pracenje.VERZIJA, "zapisi": pracenje.izvoz(conn)}
    finally:
        conn.close()


def _raspored():
    """Raspored budućih kola je jedan za obe igre (ista numeracija), u bazi Lota.
    Redovna kola (utorak i petak) se pri svakom čitanju ponovo postavljaju posle
    poslednjeg izvučenog kola, pa raspored sam ide napred kad se unese novo kolo."""
    conn = _konekcija_tiketa()
    try:
        laboratorija.osvezi_raspored(conn, laboratorija.istorija_iz_conn(conn))
        return laboratorija.raspored_iz_conn(conn)
    finally:
        conn.close()


def _izmeni_raspored(izmena):
    """Izvrši izmenu nad bazom Lota, osveži automatska kola i vrati ceo raspored."""
    conn = _konekcija_tiketa()
    try:
        ist = laboratorija.istorija_iz_conn(conn)
        rez = izmena(conn, ist)
        laboratorija.osvezi_raspored(conn, ist)
        return rez, laboratorija.raspored_detaljno(conn, ist)
    finally:
        conn.close()


class RasporedUnos(BaseModel):
    tekst: str


class VanrednoKolo(BaseModel):
    datum: str
    kolo: Optional[int] = None


class NoviDatum(BaseModel):
    datum: str


@app.get("/api/laboratorija/raspored")
def api_raspored():
    """Buduća kola (automatska i ručna) i dani bez izvlačenja."""
    return _izmeni_raspored(lambda conn, ist: None)[1]


@app.post("/api/laboratorija/raspored")
def api_raspored_dodaj(z: RasporedUnos):
    """Ručni upis „kolo datum" po redovima: ispravka ili pomeranje kola."""
    stavke, greske = laboratorija.citaj_raspored(z.tekst)
    if greske:
        raise HTTPException(400, "Neispravni redovi: " + "; ".join(greske[:5]))
    if not stavke:
        raise HTTPException(400, "Nema nijednog reda za upis.")
    upisano, rasp = _izmeni_raspored(lambda conn, ist: laboratorija.upisi_raspored(conn, stavke))
    return {"upisano": upisano, **rasp}


@app.put("/api/laboratorija/raspored/{kolo}")
def api_raspored_pomeri(kolo: int, z: NoviDatum):
    """Novi datum za kolo (npr. pomereno zbog praznika)."""
    d = laboratorija.parsiraj_datum(z.datum)
    if not d:
        raise HTTPException(400, "Datum mora biti u obliku GGGG-MM-DD.")
    greska, rasp = _izmeni_raspored(lambda conn, ist: laboratorija.pomeri_kolo(conn, kolo, d.isoformat()))
    if greska:
        raise HTTPException(400, greska)
    return rasp


@app.post("/api/laboratorija/raspored/vanredno")
def api_raspored_vanredno(z: VanrednoKolo):
    """Dodatno kolo; redovna kola posle njega dobijaju sledeće brojeve."""
    greska, rasp = _izmeni_raspored(lambda conn, ist: laboratorija.dodaj_vanredno(conn, z.datum, z.kolo))
    if greska:
        raise HTTPException(400, greska)
    return rasp


@app.delete("/api/laboratorija/raspored/{kolo}")
def api_raspored_obrisi(kolo: int):
    """Automatsko kolo: taj dan postaje dan bez izvlačenja. Ručno kolo: briše se."""
    return _izmeni_raspored(lambda conn, ist: laboratorija.obrisi_raspored(conn, kolo))[1]


@app.delete("/api/laboratorija/raspored/bez-izvlacenja/{datum}")
def api_raspored_vrati_dan(datum: str):
    """Redovni dan ponovo ima izvlačenje."""
    return _izmeni_raspored(lambda conn, ist: laboratorija.vrati_dan(conn, datum))[1]


# ---------------------------------------------------------------------------
# Statički frontend (mora biti poslednje da ne preuzme /api rute)
# ---------------------------------------------------------------------------

class _NoCacheStatic(StaticFiles):
    """StaticFiles sa 'Cache-Control: no-cache' — browser sme da kešira ali MORA
    da revalidira (uz ETag/Last-Modified: 304 ako nije menjano, inače nova verzija).
    Rešava „stara verzija posle update-a" bez ručnog hard refresh-a."""

    def file_response(self, *args, **kwargs):
        resp = super().file_response(*args, **kwargs)
        put = str(args[0]) if args else ""
        if put.endswith(".png") and os.path.join("static", "mapa") in put:
            # Pločice mape su nepromenljive dok se ne pokrene generisi_mapu.py;
            # bez ovoga bi svako pomeranje mape slalo stotine revalidacija.
            resp.headers["Cache-Control"] = "public, max-age=604800, immutable"
        else:
            resp.headers["Cache-Control"] = "no-cache"
        return resp


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"),
                        headers={"Cache-Control": "no-cache"})


app.mount("/", _NoCacheStatic(directory=STATIC_DIR), name="static")
