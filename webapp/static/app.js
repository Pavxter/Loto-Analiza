// Loto Analizator — frontend logika (Alpine + ECharts)

const BOJE = {
  vruc: '#ff6b4a', hladan: '#4f8cff', neutralan: '#6b7686', svez: '#35d07f',
  accent: '#4f8cff', tekst: '#9aa7b5', mreza: '#262d3a', pozadina: 'transparent',
};

const grafikoni = {};   // id -> echarts instanca
let mapaL = null, mapaSlojL = null, mapaOznakaL = null, mapaGranice = null;   // Leaflet (Mapa kombinacija)
let mapaSadL = null, mapaTajmer = null;                 // prsten oko tekućeg kola i tajmer animacije
let mapaPutCrtac = null;                                // zaseban canvas: putanja uvek ide ispod tačaka
let mapaZoneL = null;                                   // sloj zona (test ravnomernosti) preko pločica
// Markeri i segmenti se prave jednom po setu; vremenski slajder samo menja koji
// je opseg na mapi. Ponovno pravljenje 1.400 slojeva na svaki korak bi seklo animaciju.
const mapaSetovi = { stvarno: null, slucajno: null };

// Boja segmenta putanje = koliko brojeva kolo deli sa prethodnim (0..7), isti pojam
// preklapanja kao na strani „Različitost". Gola linija se nikad ne crta.
const BOJE_PREKLAPANJA = ['#2f6fd0', '#3fa0d8', '#3fc4b0', '#5fd07f', '#c9d24a', '#f0a83a', '#f2662a', '#e02020'];

function bojaPreklapanja(k) {
  return BOJE_PREKLAPANJA[Math.max(0, Math.min(BOJE_PREKLAPANJA.length - 1, k || 0))];
}

// Pomera prikazani opseg sloja na [lo, hi] dodajući i sklanjajući samo razliku.
// st = { grupa, elem, lo, hi }; prazan opseg je hi < lo.
function mapaOpseg(st, lo, hi) {
  if (!st) return;
  if (hi < lo) { lo = 0; hi = -1; }
  if (st.hi < st.lo || lo > st.hi + 1 || hi < st.lo - 1) {   // nema dodira: lakše je sve skloniti
    for (let i = st.lo; i <= st.hi; i++) st.grupa.removeLayer(st.elem[i]);
    st.lo = lo; st.hi = lo - 1;
  }
  for (let i = st.lo; i < lo; i++) st.grupa.removeLayer(st.elem[i]);
  for (let i = st.hi; i > hi; i--) st.grupa.removeLayer(st.elem[i]);
  st.lo = Math.max(st.lo, lo); st.hi = Math.min(st.hi, hi);
  for (let i = st.lo - 1; i >= lo; i--) st.grupa.addLayer(st.elem[i]);
  for (let i = st.hi + 1; i <= hi; i++) st.grupa.addLayer(st.elem[i]);
  st.lo = lo; st.hi = hi;
}

function bazaOpcija() {
  return {
    backgroundColor: BOJE.pozadina,
    textStyle: { color: BOJE.tekst, fontFamily: 'Segoe UI, system-ui, sans-serif' },
    grid: { left: 44, right: 18, top: 24, bottom: 34 },
    tooltip: { trigger: 'axis', backgroundColor: '#1c2330', borderColor: '#262d3a', textStyle: { color: '#e6edf3' } },
  };
}

function crtaj(id, opcija) {
  const el = document.getElementById(id);
  if (!el) return;
  // Ako je stara instanca vezana za DOM koji je x-if u međuvremenu zamenio, oslobodi je.
  const stara = grafikoni[id];
  if (stara && !stara.isDisposed() && stara.getDom() !== el) stara.dispose();
  let g = echarts.getInstanceByDom(el) || echarts.init(el, null, { renderer: 'canvas' });
  grafikoni[id] = g;
  g.setOption(opcija, true);
  requestAnimationFrame(() => g.resize());
}

window.addEventListener('resize', () => Object.values(grafikoni).forEach(g => { if (!g.isDisposed()) g.resize(); }));

// Igra (Loto / Loto plus) ide uz svaki zahtev; server po njoj bira bazu. Izbor se pamti
// u ovom browseru, a promena ponovo učitava stranu da ne ostane stanje druge igre.
const IGRA = (() => { try { return localStorage.getItem('igra') || 'loto'; } catch (e) { return 'loto'; } })();
const ZAGLAVLJE_IGRE = { 'X-Igra': IGRA };

async function jget(url) { const r = await fetch(url, { headers: ZAGLAVLJE_IGRE }); if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText); return r.json(); }
async function jsend(url, method, body) {
  const r = await fetch(url, { method, headers: { 'Content-Type': 'application/json', ...ZAGLAVLJE_IGRE }, body: body ? JSON.stringify(body) : undefined });
  if (!r.ok) {
    const e = new Error((await r.json().catch(() => ({}))).detail || r.statusText);
    e.status = r.status;   // npr. 409 = traži potvrdu korisnika
    throw e;
  }
  return r.json();
}

function app() {
  return {
    // Meni u grupama (PLAN_TIKETI_GRADITELJ §6): opisne analize odvojene od onih koje
    // grade predlog. Naslov grupe se crta kad se `grupa` promeni u odnosu na prethodnu stranu.
    strane: [
      { grupa: null, id: 'dashboard', naziv: 'Dashboard', ico: '🏠', opis: 'Ključni pokazatelji i predlog bazena', period: true },
      { grupa: 'Istorija i statistika', id: 'statistika', naziv: 'Statistika', ico: '📊', opis: 'Frekvencija, srednje vrednosti, dekade, poziciona analiza', period: true },
      { grupa: 'Istorija i statistika', id: 'razlicitost', naziv: 'Različitost', ico: '🧬', opis: 'Koliko se izvučene kombinacije razlikuju — poređenje sa čistom slučajnošću', period: true },
      { grupa: 'Istorija i statistika', id: 'mapa', naziv: 'Mapa kombinacija', ico: '🗺️', opis: 'Ceo prostor od 15.380.937 kombinacija — gde je koja i gde je tvoj tiket', period: false },
      { grupa: 'Istorija i statistika', id: 'haos', naziv: 'Test haosa', ico: '🌀', opis: 'Ljapunov, Takens i predviđanje — ima li u nizu kola determinističkog haosa', period: false },
      { grupa: 'Istorija i statistika', id: 'istorija', naziv: 'Istraži istoriju', ico: '🕰️', opis: 'Vremeplov kroz kola — šta je sistem znao u svakom trenutku', period: false },
      { grupa: 'Predviđanje', id: 'rangiranje', naziv: 'Rangiranje', ico: '🎯', opis: 'Rangiranje brojeva: Frekvencija / Bajes / Hibrid', period: false },
      { grupa: 'Predviđanje', id: 'prognoza', naziv: 'Prognoza', ico: '🔮', opis: 'Predviđanje jednog broja — statistički eksperiment sa kontrolnom grupom', period: true },
      { grupa: 'Predviđanje', id: 'generator', naziv: 'Generator', ico: '⚙️', opis: 'Generiši kombinacije po filterima i bodovanju', period: true },
      { grupa: 'Predviđanje', id: 'graditelj', naziv: 'Graditelj', ico: '🧱', opis: 'Potencijal → ritam i parovi → kombinacija, korak po korak', period: false },
      { grupa: 'Predviđanje', id: 'bektest', naziv: 'Bektest', ico: '🧪', opis: 'Uspešnost sačuvanih strategija', period: false },
      { grupa: 'Predviđanje', id: 'laboratorija', naziv: 'Laboratorija modela', ico: '🔢', opis: 'Statistika, numerologija i hibrid kroz celu istoriju — naspram slučajnog izbora', period: false },
      { grupa: 'Predviđanje', id: 'sidra', naziv: 'Sidra', ico: '⚓', opis: 'Od jedne kombinacije sedam: svaki broj + 6 brojeva koji najčešće izlaze sa njim', period: false },
      { grupa: 'Predviđanje', id: 'pracenje', naziv: 'Praćenje unapred', ico: '📅', opis: 'Zamrznuti modeli zapisuju tikete pre svakog kola, posle izvlačenja se ocenjuju', period: false },
      { grupa: 'Predviđanje', id: 'sinteza', naziv: 'Sinteza', ico: '⚖️', opis: 'Svi metodi i testovi pod istim sudom — jedna tabela, jedna korekcija', period: false },
      { grupa: 'Moja igra', id: 'popularnost', naziv: 'Popularnost kombinacija', ico: '👥', opis: 'Koje kombinacije ljudi retko igraju — da se dobitak ređe deli', period: false },
      { grupa: 'Moja igra', id: 'tiketi', naziv: 'Moji tiketi', ico: '🎟️', opis: 'Dnevnik odigranih kombinacija po kolima', period: false },
      { grupa: null, id: 'podaci', naziv: 'Podaci', ico: '🗄️', opis: 'Unos kola i uvoz istorije', period: false },
    ],
    strana: 'dashboard',
    meniOtvoren: false,   // fioka sa menijem na uskom ekranu (<720 px)
    period: 0,
    loading: false,
    brojKola: '…',
    igra: IGRA,
    igre: [{ id: 'loto', naziv: 'Loto' }, { id: 'loto_plus', naziv: 'Loto plus' }],
    toasts: [],

    // podaci strana
    dash: null, stat: null, hik: null,
    metoda: 'frekvencija', rang: [],
    gen: { koristiBazen: false, bazenText: '', min_sv: 1, max_sv: 39,
           f_parni: false, parni: 3, f_vruci: false, vruci: 4, f_hladni: false, hladni: 1,
           f_uzastopni: false, uzastopni: 0, f_dekada: false, dekada_max: 3,
           strategija: 'favorizuj', pristrasnost: true, unikati: false,
           diverzitet: false, max_slicnost: 4, radi: false, rezultati: [], rezime: '', razlicitost: null,
           granica: null },
    bektestovi: [],
    // Graditelj: f = koje pravilo je uključeno, p = vrednosti; podrazumevano dolazi sa servera.
    gr: { podaci: null, radi: false, ucitano: false, w: 22, bazen: 15, a: 1, b: 1, c: 1,
          f: { dekada: true, uzastopni: true, zbir: false, parni: false, istorija: true },
          p: { dekada_max: 3, uzastopni_max: 1, istorija_max: 5, zbir_min: 100, zbir_max: 180, parni_min: 2, parni_max: 5 } },
    odig: { redovi: [], sledece: null, poslednje: null, kolo: null, brojevi: '', napomena: '',
            slicnost: null, otvoriUvezene: false, pregled: null, pregledRadi: false,
            // Da li se uz tiket uplaćuje i Loto plus; pamti se kao poslednji izbor.
            lotoPlus: (() => { try { return localStorage.getItem('odigLotoPlus') === '1'; } catch (e) { return false; } })() },
    istorija: [], unos: { kolo: null, datum: new Date().toISOString().slice(0, 10), brojevi: '' }, fajl: null, uvozZameni: false,
    prog: { tab: 'broj', ciljnoKolo: null, predlozi: [], izvor: 'uzivo', statistika: [], istorija: [],
            filterMetod: '', prag: 0.00625, brojMetoda: 8, radi: false },
    progK: { ciljnoKolo: null, predlozi: [], izvor: 'uzivo', statistika: [], istorija: [],
             filterMetod: '', histMetod: '', hist: null, prag: 0.00278, brojMetoda: 18,
             ocekivano: 1.256, sigma: 0.9317, ucitano: false },
    razl: { podaci: null, profilTip: 'sredina', prikaziParove: false, detaljPar: null },
    mapa: { info: null, sloj: '', detalj: null, tiket: '', zum: 0, uklopljeno: false,
            prikaz: 'stvarno', stvarno: null, slucajno: null, seed: null, radiUzorak: false,
            korak: 0, rep: 50, putanja: true, animira: false,
            test: { otvoren: false, podaci: null, radi: false, granica: null },
            zone: { otvoren: false, podaci: null, radi: false, granica: null,
                    strana: 8, prikaz: 'stvarno', naMapi: false } },
    sin: { podaci: null, izvor: 'retro', radi: false, ucitano: false,
           detalj: null, detaljRed: null, detaljRadi: false,
           otvori: { ansambl: false, kako: false, metod: false } },
    ist: { granica: null, cilj: null, prozor: 100, broj: null, loading: false, kontekst: null, detalj: null,
           otvori: { sazetak: false, razl: false, rang: false, prog: false }, razl: null, rang: null,
           vremeplov: { podaci: null, ishod: null, radi: false }, sekv: null },
    sekv: { stanje: null, istorija: null, radi: false, ucitano: false,
            tiket: null, tiketFilteri: false, otvoriZasto: false },
    haos: { podaci: null, serija: 'zbir', m: 3, radi: false, prikaz: 'loto', otvoriKako: false },
    lab: { podaci: null, radi: false, kolo: null, datum: '', otvoriKako: false, otvoriSkor: false, otvoriNumSkor: false,
           eProzor: 50, rasporedTekst: '', otvoriRaspored: false,
           rasp: { kola: [], bez_izvlacenja: [] }, vanDatum: '' },
    pr: { podaci: null, radi: false, prikazKola: 10 },
    sd: { podaci: null, radi: false, osnova: 'A', brojevi: '' },
    vs: { podaci: null, radi: false, brojevi: '', predloga: 5 },
    pop: { podaci: null, radi: false, unos: '', ocena: null, prikazKola: 20 },

    aktivna() { return this.strane.find(s => s.id === this.strana) || this.strane[0]; },
    nazivIgre() { return (this.igre.find(g => g.id === this.igra) || this.igre[0]).naziv; },

    promeniIgru(id) {
      if (id === this.igra) return;
      try { localStorage.setItem('igra', id); } catch (e) { return this.toast('Browser ne dozvoljava pamćenje izbora igre.', 'err'); }
      location.reload();
    },

    async init() {
      document.title = this.nazivIgre() + ' · Loto Analizator';
      jget('/api/igre').then(g => { this.igre = g; }).catch(() => {});
      try { const d = await jget('/api/dashboard?period=0'); this.brojKola = d.broj_kola; } catch (e) {}
      this.ucitajStranu();
    },

    idi(id) {
      if (this.strana === 'mapa' && id !== 'mapa') this.mapaStani();   // animacija ne sme da radi u pozadini
      this.strana = id;
      this.meniOtvoren = false;
      this.ucitajStranu();
    },

    ucitajStranu() {
      const f = {
        dashboard: () => this.ucitajDashboard(),
        istorija: () => this.ucitajIstorijskiPregled(),
        mapa: () => this.ucitajMapu(),
        haos: () => this.ucitajHaos(),
        laboratorija: () => this.ucitajLab(),
        pracenje: () => this.ucitajPracenje(),
        sidra: () => this.ucitajSidra(),
        popularnost: () => this.ucitajPopularnost(),
        statistika: () => this.ucitajStatistiku(),
        razlicitost: () => this.ucitajRazlicitost(),
        rangiranje: () => this.ucitajRang(),
        prognoza: () => this.ucitajPrognozu(),
        generator: () => {},
        graditelj: () => this.ucitajGraditelj(),
        sinteza: () => this.ucitajSintezu(),
        bektest: () => this.ucitajBektest(),
        tiketi: () => this.ucitajTikete(),
        podaci: () => this.ucitajIstoriju(),
      }[this.strana];
      if (f) f();
    },

    // ---------- Popularnost kombinacija (broj dobitnika iz službenih izveštaja) ----------
    async ucitajPopularnost(osvezi = false) {
      const p = this.pop;
      if (p.podaci && !osvezi) { this.$nextTick(() => this.crtajPopularnost()); return; }
      p.radi = true;
      try {
        p.podaci = await jget('/api/popularnost');
        this.$nextTick(() => this.crtajPopularnost());
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
      finally { p.radi = false; }
    },
    popProcenat(x) { return x == null ? '—' : (x >= 1 ? '+' : '−') + this.grBroj(Math.abs(x - 1) * 100, 0) + ' %'; },
    popP(p) { return p == null ? '—' : (p < 1e-6 ? 'p < 0,000001' : 'p = ' + this.grBroj(p, 4)); },
    popOpis(o) {
      if (o == null) return '';
      if (o < 0.85) return 'retko igrana';
      if (o > 1.15) return 'često igrana';
      return 'tipična';
    },
    async popOceni() {
      const br = (this.pop.unos.match(/\d+/g) || []).map(Number);
      try { this.pop.ocena = await jget('/api/popularnost/oceni?brojevi=' + br.join(',')); }
      catch (e) { this.pop.ocena = null; this.toast(e.message, 'err'); }
    },
    popZakljucak() {
      const d = this.pop.podaci; if (!d || !d.dovoljno) return '';
      const pr = d.provera.model4, pe = d.petine;
      if (!d.radi) return `Model ne predviđa popularnost bolje od slučaja na kolima koja nije video (ρ = ${this.grBroj(pr.rho, 2)}, ${this.popP(pr.p)}), pa ocenama kombinacija ne treba verovati.`;
      return `Popularnost se može predvideti. Model naučen na prvih 70 % kola je na poslednjih ${pr.kola} kola pogodio koliko će biti dobitnika `
        + `(ρ = ${this.grBroj(pr.rho, 2)}, ${this.popP(pr.p)}). U petini kola za koju je predvideo najmanje igrača bilo je `
        + `${this.popProcenat(pe[0].dobitnika5)} dobitnika sa 5 pogodaka od tipičnog, a u petini sa najviše igrača ${this.popProcenat(pe[4].dobitnika5)}. `
        + 'Šanse za dobitak su iste za svaku kombinaciju; menja se samo sa koliko ljudi bi se dobitak delio.';
    },
    crtajPopularnost(pokusaj = 0) {
      const d = this.pop.podaci; if (!d || !d.dovoljno) return;
      const el = document.getElementById('pop-brojevi');
      if (!el || !el.clientWidth) {
        if (this.strana === 'popularnost' && pokusaj < 40) setTimeout(() => this.crtajPopularnost(pokusaj + 1), 50);
        return;
      }
      const tt = { trigger: 'axis', backgroundColor: '#1c2330', borderColor: '#262d3a', textStyle: { color: '#e6edf3' } };
      crtaj('pop-brojevi', {
        ...bazaOpcija(), tooltip: { ...tt, valueFormatter: v => (v >= 0 ? '+' : '') + this.grBroj(v, 1) + ' %' },
        grid: { left: 50, right: 12, top: 20, bottom: 40 },
        xAxis: { type: 'category', data: d.tezine.map(t => t.broj), name: 'broj', nameLocation: 'middle', nameGap: 26 },
        yAxis: { type: 'value', name: 'igrača više/manje', nameLocation: 'middle', nameGap: 38, axisLabel: { formatter: v => v + ' %' }, splitLine: { lineStyle: { color: BOJE.mreza } } },
        series: [{ type: 'bar', data: d.tezine.map(t => ({ value: Math.round(t.efekat * 1000) / 10,
          itemStyle: { color: t.efekat >= 0 ? BOJE.vruc : BOJE.hladan } })) }],
      });
      crtaj('pop-petine', {
        ...bazaOpcija(), tooltip: { ...tt, valueFormatter: v => this.grBroj(v, 2) + '×' },
        grid: { left: 50, right: 12, top: 20, bottom: 40 },
        xAxis: { type: 'category', data: ['najmanje', '2.', '3.', '4.', 'najviše'], name: 'predviđena popularnost (petina test kola)', nameLocation: 'middle', nameGap: 26 },
        yAxis: { type: 'value', name: 'dobitnika sa 5 / tipično', nameLocation: 'middle', nameGap: 36, min: 0, splitLine: { lineStyle: { color: BOJE.mreza } } },
        series: [{ type: 'bar', data: d.petine.map(x => ({ value: x.dobitnika5, itemStyle: { color: x.dobitnika5 >= 1 ? BOJE.vruc : BOJE.hladan } })),
          markLine: { silent: true, symbol: 'none', data: [{ yAxis: 1 }], lineStyle: { color: BOJE.tekst, type: 'dashed' }, label: { formatter: 'tipično', color: BOJE.tekst, position: 'insideStartTop' } } }],
      });
      crtaj('pop-do31', {
        ...bazaOpcija(), tooltip: { ...tt, valueFormatter: v => this.grBroj(v, 2) + '×' },
        grid: { left: 50, right: 12, top: 20, bottom: 40 },
        xAxis: { type: 'category', data: d.do31.map(x => x.do31), name: 'koliko izvučenih brojeva je ≤ 31', nameLocation: 'middle', nameGap: 26 },
        yAxis: { type: 'value', name: 'dobitnika sa 5 / tipično', nameLocation: 'middle', nameGap: 36, min: 0, splitLine: { lineStyle: { color: BOJE.mreza } } },
        series: [{ type: 'bar', data: d.do31.map(x => ({ value: x.puta, itemStyle: { color: x.puta >= 1 ? BOJE.vruc : BOJE.hladan } })) }],
      });
    },

    // ---------- Test haosa (Ljapunov, Takens, predviđanje najbližim susedima) ----------
    async ucitajHaos(osvezi = false) {
      const h = this.haos;
      if (h.podaci && !osvezi && h.podaci.serija === h.serija && h.podaci.m === h.m) {
        this.$nextTick(() => this.crtajHaos());
        return;
      }
      h.radi = true;
      try {
        const d = await jget(`/api/haos?serija=${h.serija}&m=${h.m}`);
        d.m = h.m;
        h.podaci = d;
        this.$nextTick(() => this.crtajHaos());
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
      finally { h.radi = false; }
    },

    haosDim(m) { if (this.haos.m !== m) { this.haos.m = m; this.ucitajHaos(); } },
    haosPrikaz(p) { this.haos.prikaz = p; this.$nextTick(() => this.crtajHaos()); },

    // Rezultat koji se trenutno prikazuje (loto ili Henonova mapa kao primer haosa).
    haosT() {
      const d = this.haos.podaci;
      return d && d.ok ? d[this.haos.prikaz] : null;
    },
    haosJeLoto() { return this.haos.prikaz === 'loto'; },
    haosP(p) { return p <= 0.025 ? 'p ≤ 0,025' : 'p = ' + this.grBroj(p, 3); },

    crtajHaos(pokusaj = 0) {
      const d = this.haos.podaci, t = this.haosT();
      if (!t) return;
      const el = document.getElementById('haos-ljap');
      if (!el || !el.clientWidth) {
        if (this.strana === 'haos' && pokusaj < 40) setTimeout(() => this.crtajHaos(pokusaj + 1), 50);
        return;
      }
      const loto = this.haosJeLoto();
      const boja = loto ? BOJE.vruc : BOJE.svez;
      const ime = loto ? 'Izvučena kola' : 'Henonova mapa';
      const tt = { trigger: 'axis', backgroundColor: '#1c2330', borderColor: '#262d3a', textStyle: { color: '#e6edf3' },
                   valueFormatter: v => v == null ? '—' : this.grBroj(v, 3) };
      const leg = { top: 0, textStyle: { color: BOJE.tekst }, data: [ime, 'Surogati (prosek)'] };
      // Pojas surogata 5–95 %: donja ivica nevidljiva, gornja kao naslagana površina.
      const pojas = (s) => [
        { name: 'od', type: 'line', data: s.od, stack: 'pojas', symbol: 'none', lineStyle: { opacity: 0 }, tooltip: { show: false } },
        { name: 'Surogati 5–95 %', type: 'line', data: s.do.map((v, i) => v == null || s.od[i] == null ? null : v - s.od[i]),
          stack: 'pojas', symbol: 'none', lineStyle: { opacity: 0 }, areaStyle: { color: 'rgba(154,167,181,.22)' }, tooltip: { show: false } },
        { name: 'Surogati (prosek)', type: 'line', data: s.prosek, symbol: 'none', lineStyle: { color: BOJE.tekst, type: 'dashed' }, itemStyle: { color: BOJE.tekst } },
      ];
      const glavna = (podaci) => ({ name: ime, type: 'line', data: podaci, symbolSize: 6, lineStyle: { color: boja, width: 2.5 }, itemStyle: { color: boja } });

      // 1. Ljapunov: prosečan ln rastojanja suseda po koracima.
      const L = t.ljapunov;
      crtaj('haos-ljap', {
        ...bazaOpcija(), tooltip: tt, legend: leg, grid: { left: 58, right: 16, top: 34, bottom: 40 },
        xAxis: { type: 'category', data: L.koraci, name: 'korak (kola)', nameLocation: 'middle', nameGap: 26 },
        yAxis: { type: 'value', name: 'ln rastojanja', nameLocation: 'middle', nameGap: 36, scale: true, splitLine: { lineStyle: { color: BOJE.mreza } } },
        series: [...pojas(L.surogati), glavna(L.kriva)],
      });

      // 2. Korelaciona dimenzija prema dimenziji ugrađivanja; dijagonala D2 = m je „čist šum".
      const D = t.dimenzija;
      crtaj('haos-dim', {
        ...bazaOpcija(), tooltip: tt, legend: { ...leg, data: [ime, 'Surogati (prosek)', 'D2 = m'] },
        grid: { left: 54, right: 16, top: 34, bottom: 40 },
        xAxis: { type: 'category', data: D.m, name: 'dimenzija ugrađivanja m', nameLocation: 'middle', nameGap: 26 },
        yAxis: { type: 'value', name: 'dimenzija D2', nameLocation: 'middle', nameGap: 30, min: 0, splitLine: { lineStyle: { color: BOJE.mreza } } },
        series: [...pojas(D.surogati),
          { name: 'D2 = m', type: 'line', data: D.m, symbol: 'none', lineStyle: { color: BOJE.mreza, width: 1 }, itemStyle: { color: BOJE.mreza } },
          glavna(D.d2)],
      });

      // 3. Greška prognoze po horizontu, sa dve referentne linije.
      const P = t.predvidjanje;
      crtaj('haos-pred', {
        ...bazaOpcija(), tooltip: tt, legend: leg, grid: { left: 54, right: 16, top: 34, bottom: 40 },
        xAxis: { type: 'category', data: P.horizonti.map(h => h === 1 ? '1 kolo' : h + ' kola'), name: 'koliko unapred', nameLocation: 'middle', nameGap: 26 },
        yAxis: { type: 'value', name: 'greška (NRMSE)', nameLocation: 'middle', nameGap: 34, min: 0, max: v => Math.max(1.5, Math.ceil(v.max * 10) / 10), splitLine: { lineStyle: { color: BOJE.mreza } } },
        series: [...pojas(P.surogati), {
          ...glavna(P.nrmse),
          markLine: { silent: true, symbol: 'none', label: { color: BOJE.tekst, formatter: p => p.name, position: 'insideEndTop' },
            data: [{ name: 'uvek prosek', yAxis: P.prosek_pogadjanje, lineStyle: { color: BOJE.hladan, type: 'dotted' } },
                   { name: 'nasumično pogađanje', yAxis: P.nasumicno_pogadjanje, lineStyle: { color: BOJE.neutralan, type: 'dotted' } }] } }],
      });

      // Fazni portret: x(t) prema x(t+1) — Takensova rekonstrukcija u 2 dimenzije.
      const niz = loto ? d.niz : d.henon_niz;
      const tacke = niz.slice(0, -1).map((v, i) => [v, niz[i + 1]]);
      crtaj('haos-fazni', {
        ...bazaOpcija(), grid: { left: 60, right: 16, top: 14, bottom: 40 },
        tooltip: { trigger: 'item', backgroundColor: '#1c2330', borderColor: '#262d3a', textStyle: { color: '#e6edf3' },
                   formatter: p => `x(t) = ${this.grBroj(p.data[0], loto ? 0 : 3)}<br>x(t+1) = ${this.grBroj(p.data[1], loto ? 0 : 3)}` },
        xAxis: { type: 'value', name: 'x(t)', nameLocation: 'middle', nameGap: 26, scale: true, splitLine: { show: false } },
        yAxis: { type: 'value', name: 'x(t+1)', nameLocation: 'middle', nameGap: 38, scale: true, splitLine: { lineStyle: { color: BOJE.mreza } } },
        series: [{ type: 'scatter', data: tacke, symbolSize: loto ? 4 : 2.5, itemStyle: { color: boja, opacity: 0.55 }, large: true }],
      });
    },

    haosRecenicaLjap() {
      const t = this.haosT(); if (!t) return '';
      const L = t.ljapunov, ls = L.lambda_surogati;
      const osnova = `Nagib (koraci 1–${L.fit_koraci}) je λ = ${this.grBroj(L.lambda, 3)} po kolu; izmešani nizovi daju `
        + `${this.grBroj(ls.od, 3)} do ${this.grBroj(ls.do, 3)} (${this.haosP(L.p)}). `;
      if (L.znacajno) return osnova + 'Rastojanje suseda raste brže nego kod šuma i to postepeno, korak po korak — potpis haosa: male razlike se eksponencijalno uvećavaju.';
      return osnova + 'I šum daje pozitivan broj, jer se dva bliska stanja posle jednog-dva koraka raziđu na prosečno rastojanje. '
        + 'Stvarni niz se ponaša isto kao njegove izmešane kopije, pa pozitivan eksponent ovde ne znači haos.';
    },

    haosRecenicaDim() {
      const t = this.haosT(); if (!t) return '';
      const D = t.dimenzija, mx = D.m[D.m.length - 1];
      const osnova = `Za m = ${mx} procena je ${this.grBroj(D.d2_max_m, 2)}, a izmešani nizovi daju `
        + `${this.grBroj(D.surogati.od[D.m.length - 1], 2)} do ${this.grBroj(D.surogati.do[D.m.length - 1], 2)} (${this.haosP(D.p)}). `;
      if (D.zasicena && D.znacajno) return osnova + 'Kriva se zaravnila: dodavanje dimenzija ne dodaje strukturu, pa tačke leže na atraktoru niske dimenzije. Takensova rekonstrukcija je uspela.';
      return osnova + 'Kriva raste zajedno sa m i ne zasićuje se: tačke popunjavaju svaki prostor u koji ih stavimo, kao šum. Nema atraktora koji bi se rekonstruisao.';
    },

    haosRecenicaPred() {
      const t = this.haosT(); if (!t) return '';
      const P = t.predvidjanje, n = P.nrmse;
      const osnova = `Greška za 1 kolo unapred je ${this.grBroj(n[0], 2)} (izmešano: ${this.grBroj(P.surogati.od[0], 2)}–${this.grBroj(P.surogati.do[0], 2)}, ${this.haosP(P.p)}), `
        + `za ${P.horizonti.length} kola ${this.grBroj(n[n.length - 1], 2)}. `;
      if (P.znacajno && n[0] < 0.8) return osnova + 'Kratkoročna prognoza je daleko bolja od pogađanja, a greška raste sa horizontom — tačno ono što haos dopušta: kratkoročno može, dugoročno ne.';
      return osnova + 'Sve je oko 1, tj. kao da se uvek pogađa prosek, i ne zavisi od toga koliko daleko gledamo: '
        + 'najsličnija prošla stanja ne govore ništa o tome šta sledi. Nema ni kratkoročne predvidljivosti.';
    },

    haosZakljucak() {
      const t = this.haosT(); if (!t) return '';
      const z = t.broj_znacajnih;
      if (!this.haosJeLoto()) {
        return t.haos
          ? 'Henonova mapa prolazi sva tri testa: pozitivan eksponent iznad surogata, dimenzija koja se zasićuje i dobra kratkoročna prognoza. Ovako izgleda pravi haos — uporedi sa lotom.'
          : `Henonova mapa je prošla ${z} od 3 testa sa ovom dimenzijom ugrađivanja.`;
      }
      if (t.haos) return 'Niz prolazi sva tri testa — neočekivano za loto. Pre bilo kakvog zaključka proveri unos podataka i ponovi sa drugom serijom i dimenzijom.';
      if (z === 0) return 'Nema znakova haosa: po sva tri testa izvučena kola se ne razlikuju od iste serije nasumično izmešane. '
        + 'Redosled kola ne nosi informaciju, što znači da nema ni determinističkog haosa ni kratkoročne predvidljivosti — kao što se i očekuje od ispravnog bubnja.';
      return `Samo ${z} od 3 testa odstupa od izmešanih nizova, a haos traži sva tri zajedno (i zasićenje dimenzije). `
        + 'Pri pragu 0,05 jedan „pogodak" od tri očekuje se slučajno u otprilike svakom sedmom pokušaju; proveri sa drugom serijom ili dimenzijom pre nego što mu poveruješ.';
    },

    // ---------- Sidra (sidro + 6 pratilaca iz istog kola) ----------
    async ucitajSidra() {
      const s = this.sd;
      s.radi = true;
      try {
        const q = s.brojevi.trim() ? 'brojevi=' + encodeURIComponent(s.brojevi.replace(/[^0-9]+/g, ',').replace(/^,|,$/g, ''))
                                   : 'osnova=' + encodeURIComponent(s.osnova);
        s.podaci = await jget('/api/sidra?retro=1&' + q);
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
      finally { s.radi = false; }
    },
    sdModeli() { return this.sd.podaci && this.sd.podaci.izbori ? Object.keys(this.sd.podaci.izbori) : ['A']; },
    sdRedovi() {
      const r = this.sd.podaci && this.sd.podaci.retro; if (!r) return [];
      const periodi = [['glavna', 'od 2012.'], ['arhiva', '1985–2011']].filter(([k]) => r[k] && r[k].ok);
      const mere = [['glavni', 'Pratioci izvučeni uz izvučeno sidro (od 6)', true, false],
                    ['po_tiketu', 'Pogoci po kombinaciji (od 7)', false, false],
                    ['najbolji', 'Najbolja od 7 kombinacija u kolu', false, false],
                    ['bar3', 'Kola sa bar jednom kombinacijom 3+', false, true],
                    ['bar4', 'Kola sa bar jednom kombinacijom 4+', false, true]];
      const red = [];
      for (const [k, naziv, glavni, procenat] of mere)
        for (const [pk, period] of periodi)
          red.push({ kljuc: k + pk, naziv, glavni, procenat, period: period + ' (' + r[pk].kola + ' kola)', m: r[pk][k] });
      return red;
    },
    sdZakljucak() {
      const r = this.sd.podaci && this.sd.podaci.retro; if (!r || !r.glavna.ok) return '';
      const g = r.glavna.glavni, a = r.arhiva.ok ? r.arhiva.glavni : null;
      const tekst = (m) => `${this.grBroj(m.stvarno, 3)} pratioca, a slučaj daje ${this.grBroj(m.ocekivano, 3)} (p ${this.labP(m.p)})`;
      if (r.nalaz) return `Pratioci prate sidro češće nego slučajno i to se ponavlja na arhivi: od 2012. ${tekst(g)}, u arhivi ${tekst(a)}. Vredi pratiti unapred.`;
      return `Kad je sidro izvučeno, njegovih 6 pratilaca je u proseku dalo ${tekst(g)} na kolima od 2012.`
        + (a ? `, a u arhivi 1985–2011 ${tekst(a)}.` : '.')
        + ' Pratioci ne prate sidro više nego što bi pratio bilo koji drugi broj: razlike koje se vide u istoriji su šum i ne prenose se na sledeće kolo.';
    },
    // Više sidara zajedno: 2–6 brojeva koji ostaju u svakoj kombinaciji.
    async ucitajViseSidara() {
      const v = this.vs;
      const brojevi = v.brojevi.split(/[^0-9]+/).filter(Boolean).map(Number);
      if (brojevi.length < 2 || brojevi.length > 6 || new Set(brojevi).size !== brojevi.length || brojevi.some(b => b < 1 || b > 39))
        return this.toast('Upiši od 2 do 6 različitih brojeva od 1 do 39.', 'warn');
      v.radi = true;
      try {
        const d = await jget(`/api/sidra/vise?brojevi=${brojevi.join(',')}&predloga=${v.predloga}`);
        if (d.ok) v.podaci = d; else this.toast(d.poruka, 'warn');
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
      finally { v.radi = false; }
    },
    vsOpis() {
      const d = this.vs.podaci; if (!d) return '';
      return `U ${d.kola} kola sva sidra (${d.sidra.join(', ')}) izašla su zajedno ${d.kola_sa_svima} puta, a slučaj bi dao oko ${this.grBroj(d.ocekivano_sa_svima, 1)}. `
        + `Uz svaki broj: u koliko % kola prati sidra, u proseku (slučaj ${this.grBroj(d.p0 * 100, 1)} %), i koliko puta je izašao sa svim sidrima zajedno.`;
    },
    async vsOdigraj(lista) {
      const d = this.vs.podaci; if (!d) return;
      await this.sdUpisi(d.kontekst, lista.map(p => ({
        brojevi: p.kombinacija, izvor: 'sidra', napomena: `Više sidara: ${d.sidra.join(', ')}; predlog ${p.rb}` })));
    },
    async sdOdigraj(lista) {
      const d = this.sd.podaci; if (!d || !d.ok) return;
      const lab = d.izvor === d.osnova_testa;   // samo osnova A je isto što i SID-k u praćenju
      await this.sdUpisi(d.kontekst, lista.map(s => ({
        brojevi: s.kombinacija, izvor: lab ? 'lab:' + s.model : 'sidra',
        napomena: `Sidra, sidro ${s.sidro}, osnova ${d.izvor === 'rucno' ? d.predlog.osnova.join(' ') : d.modeli[d.izvor]}` })));
    },
    async sdUpisi(k, tiketi) {
      let dodato = 0, vec = 0;
      try {
        for (const t of tiketi) {
          const r = await jsend('/api/odigrano', 'POST', { ...t, kolo: k.kolo, loto_plus: this.odig.lotoPlus });
          if (r.dodato) dodato++; else vec++;
        }
        this.toast(dodato ? `Upisano u Moje tikete za kolo ${this.formatKolo(k.kolo)}: ${dodato}` + (vec ? `, već upisano: ${vec}` : '')
                          : 'Već je upisano za to kolo.', dodato ? 'ok' : 'warn');
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
    },

    // ---------- Praćenje unapred (zamrznuti modeli, tiketi zapisani pre kola) ----------
    async ucitajPracenje() {
      const p = this.pr;
      p.radi = true;
      try {
        p.podaci = await jget('/api/pracenje');
        this.$nextTick(() => this.crtajPracenje());
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
      finally { p.radi = false; }
    },
    prVreme(utc) {
      const d = new Date(utc);
      return isNaN(d) ? utc : d.toLocaleString('sr-RS', { dateStyle: 'short', timeStyle: 'short' });
    },
    prSledece() {
      const d = this.pr.podaci; if (!d) return '—';
      const ceka = d.kola.find(k => !k.izvuceno);
      return ceka ? 'kolo ' + this.formatKolo(ceka.kolo) + ' zapisano' : ((d.poslednji_zapis && d.poslednji_zapis.poruka) || '—');
    },
    prZakljucak() {
      const d = this.pr.podaci; if (!d) return '';
      const n = d.broj_ocenjenih_kola;
      if (!n) return 'Još nijedno zapisano kolo nije izvučeno. Prvi rezultat stiže posle prvog izvlačenja za koje su tiketi zapisani na vreme.';
      const iznad = d.rezultati.filter(x => x.model !== 'K' && x.znacajno).map(x => x.model);
      const mde = this.grBroj(d.najmanji_efekat, 2);
      if (iznad.length) return `Posle ${n} kola iznad slučajnog (posle Holma): ${iznad.join(', ')}. To treba da izdrži još kola pre nego što se poveruje.`;
      return `Posle ${n} ocenjenih kola nijedan model nije iznad slučajnog izbora (posle Holma). `
        + `Sa ovoliko kola mogao bi da se otkrije tek model koji pogađa bar ${mde} broja po kolu više od slučajnog, pa je za sitnije efekte još rano.`;
    },
    crtajPracenje(pokusaj = 0) {
      const d = this.pr.podaci;
      if (!d || !d.broj_ocenjenih_kola) return;
      const el = document.getElementById('pr-visak');
      if (!el || !el.clientWidth) {
        if (this.strana === 'pracenje' && pokusaj < 40) setTimeout(() => this.crtajPracenje(pokusaj + 1), 50);
        return;
      }
      const os = d.kola_ocenjena, poz = Object.fromEntries(os.map((k, i) => [k, i]));
      const gr = os.map((_k, i) => +(1.96 * d.sigma * Math.sqrt(i + 1)).toFixed(2));
      const granica = (naziv, znak) => ({ name: naziv, type: 'line', data: gr.map(v => znak * v), symbol: 'none',
        lineStyle: { color: BOJE.tekst, type: 'dotted', width: 1 }, itemStyle: { color: BOJE.tekst }, tooltip: { show: false } });
      const tekuci = d.rezultati.filter(x => x.tekuca);
      const niz = x => { const v = Array(os.length).fill(null); x.kola_lista.forEach((k, i) => { v[poz[k]] = x.visak[i]; }); return v; };
      crtaj('pr-visak', {
        ...bazaOpcija(),
        tooltip: { trigger: 'axis', backgroundColor: '#1c2330', borderColor: '#262d3a', textStyle: { color: '#e6edf3' },
                   valueFormatter: v => v == null ? '—' : this.grBroj(v, 1) },
        legend: { top: 0, type: 'scroll', textStyle: { color: BOJE.tekst }, data: tekuci.map(x => x.model) },
        grid: { left: 58, right: 16, top: 52, bottom: 40 },
        xAxis: { type: 'category', data: os.map(k => this.formatKolo(k)), name: 'kolo', nameLocation: 'middle', nameGap: 26 },
        yAxis: { type: 'value', name: 'pogodaka više od očekivanog', nameLocation: 'middle', nameGap: 40, splitLine: { lineStyle: { color: BOJE.mreza } } },
        series: [granica('granica slučajnosti (95 %)', 1), granica('donja', -1),
          ...tekuci.map(x => ({ name: x.model, type: 'line', data: niz(x), connectNulls: true, symbol: os.length > 30 ? 'none' : 'circle',
            lineStyle: { width: x.model === 'K' ? 1.5 : 1.5, type: x.model === 'K' ? 'dashed' : 'solid',
                         ...(x.model === 'K' ? { color: BOJE.neutralan } : {}) },
            ...(x.model === 'K' ? { itemStyle: { color: BOJE.neutralan } } : {}) }))],
      });
    },

    // ---------- Laboratorija modela (A statistika, B numerologija, C hibrid, K slučajno) ----------
    async ucitajLab() {
      const l = this.lab;
      l.radi = !l.podaci;     // promena kola ili datuma ne gasi stranu, samo osveži predlog
      try {
        const q = new URLSearchParams();
        if (l.kolo) q.set('kolo', l.kolo);
        if (l.datum) q.set('datum', l.datum);
        const [podaci, rasp] = await Promise.all([jget(`/api/laboratorija?${q}`), jget('/api/laboratorija/raspored')]);
        l.podaci = podaci; l.rasp = rasp;
        const k = l.podaci.predlog && l.podaci.predlog.kontekst;
        if (k) { l.kolo = k.kolo; l.datum = k.datum; }
        this.$nextTick(() => this.crtajLab());
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
      finally { l.radi = false; }
    },

    labModeli() { return ['A', 'B', 'C', 'D', 'K']; },
    labNumModeli() { const d = this.lab.podaci; return d && d.num ? Object.keys(d.num.modeli) : []; },
    labGemModeli() { const d = this.lab.podaci; return d && d.gem ? Object.keys(d.gem.modeli) : []; },
    labMetaModeli() { const d = this.lab.podaci; return d && d.meta ? Object.keys(d.meta.modeli) : []; },
    labNumKratko(m) { return m.replace('NUM-', ''); },
    labBoja(m) { return { A: BOJE.hladan, B: '#c77dff', C: BOJE.svez, D: BOJE.vruc, K: BOJE.neutralan }[m]; },
    // Izbor kola iz rasporeda: datum dolazi iz rasporeda (server), ne iz polja.
    labIzaberiKolo(k) { this.lab.kolo = +k; this.lab.datum = ''; this.ucitajLab(); },
    labPromeniDatum() { this.ucitajLab(); },
    labIzvorDatuma() {
      const p = this.lab.podaci && this.lab.podaci.predlog; if (!p) return '';
      return { raspored: 'datum iz rasporeda', uneto: 'datum unet ručno', procena: 'procena: sledeći utorak ili petak' }[p.izvor_datuma];
    },
    // Raspored budućih kola: utorak i petak se postavljaju sami; ručno se dodaje
    // vanredno kolo, pomera kolo (praznik), briše kolo ili unosi tačan broj kola.
    async labRaspored(akcija, poruka) {
      try {
        const r = await akcija();
        if (poruka) this.toast(poruka, 'ok');
        this.lab.kolo = null; this.lab.datum = '';
        await this.ucitajLab();
        return r;
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
    },
    async labDodajRaspored() {
      const r = await this.labRaspored(() => jsend('/api/laboratorija/raspored', 'POST', { tekst: this.lab.rasporedTekst }));
      if (r) { this.toast(`Upisano kola u raspored: ${r.upisano}`, 'ok'); this.lab.rasporedTekst = ''; }
    },
    async labVanredno() {
      const d = this.lab.vanDatum; if (!d) return;
      const r = await this.labRaspored(() => jsend('/api/laboratorija/raspored/vanredno', 'POST', { datum: d }), `Dodato vanredno kolo ${d}`);
      if (r) this.lab.vanDatum = '';
    },
    labPomeri(kolo, datum) {
      if (!datum) return;
      this.labRaspored(() => jsend(`/api/laboratorija/raspored/${kolo}`, 'PUT', { datum }), `Kolo ${kolo} pomereno na ${datum}`);
    },
    labObrisiRaspored(b) {
      const poruka = b.izvor === 'auto' ? `${b.datum} je dan bez izvlačenja` : `Kolo ${b.kolo} je uklonjeno`;
      this.labRaspored(() => jsend(`/api/laboratorija/raspored/${b.kolo}`, 'DELETE'), poruka);
    },
    labVratiDan(datum) {
      this.labRaspored(() => jsend(`/api/laboratorija/raspored/bez-izvlacenja/${datum}`, 'DELETE'), `${datum} ponovo ima izvlačenje`);
    },
    labIzvorKola(izvor) { return { auto: 'redovno', dodato: 'vanredno / pomereno', rucno: 'uneto sa brojem' }[izvor] || izvor; },
    // Predlog za izabrano kolo → „Moji tiketi" (kolo i datum iz predloga, izvor lab:<model>).
    async labOdigraj(modeli) {
      const p = this.lab.podaci && this.lab.podaci.predlog; if (!p) return;
      const k = p.kontekst;
      let dodato = 0, vec = 0;
      try {
        for (const m of modeli) {
          const d = await jsend('/api/odigrano', 'POST', {
            brojevi: p.izbori[m], kolo: k.kolo, izvor: 'lab:' + m, loto_plus: this.odig.lotoPlus,
            napomena: `Laboratorija, ${this.lab.podaci.modeli[m]}, datum ${k.datum}` });
          if (d.dodato) dodato++; else vec++;
        }
        const plus = this.odig.lotoPlus ? ' (uz Loto plus)' : '';
        this.toast(dodato ? `Upisano u Moje tikete za kolo ${this.formatKolo(k.kolo)}${plus}: ${dodato}` + (vec ? `, već upisano: ${vec}` : '')
                          : 'Već je upisano za to kolo.', dodato ? 'ok' : 'warn');
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
    },
    labRedosled(cilj) {
      const d = this.lab.podaci; if (!d || !d.ok) return [];
      return d.redosled.redovi.filter(r => r.cilj === cilj);
    },
    labEntropija() {
      const d = this.lab.podaci; if (!d || !d.ok) return null;
      return d.entropija.prozori.find(e => e.prozor === this.lab.eProzor) || d.entropija.prozori[0] || null;
    },
    labEProzor(w) { this.lab.eProzor = w; this.$nextTick(() => this.crtajLab()); },
    labR(m) { const d = this.lab.podaci; return d && d.ok ? d.rezultati[m] : null; },
    labP(p) { return p == null ? '—' : (p < 0.0001 ? '< 0,0001' : this.grBroj(p, 4)); },

    crtajLab(pokusaj = 0) {
      const d = this.lab.podaci;
      if (!d || !d.ok) return;
      const el = document.getElementById('lab-visak');
      if (!el || !el.clientWidth) {
        if (this.strana === 'laboratorija' && pokusaj < 40) setTimeout(() => this.crtajLab(pokusaj + 1), 50);
        return;
      }
      const tt = { trigger: 'axis', backgroundColor: '#1c2330', borderColor: '#262d3a', textStyle: { color: '#e6edf3' },
                   valueFormatter: v => v == null ? '—' : this.grBroj(v, 1) };
      const ime = m => d.modeli[m];
      // Pojas u kom slučajan izbor ostaje u ~95 % slučajeva: ±1,96·σ·√t.
      const gr = d.kola_test.map((_k, i) => +(1.96 * d.sigma * Math.sqrt(i + 1)).toFixed(2));
      const granica = (naziv, znak) => ({ name: naziv, type: 'line', data: gr.map(v => znak * v), symbol: 'none',
        lineStyle: { color: BOJE.tekst, type: 'dotted', width: 1 }, itemStyle: { color: BOJE.tekst }, tooltip: { show: false } });
      crtaj('lab-visak', {
        ...bazaOpcija(), tooltip: tt,
        legend: { top: 0, textStyle: { color: BOJE.tekst }, data: [...this.labModeli().map(ime), 'granica slučajnosti (95 %)'] },
        grid: { left: 58, right: 16, top: 52, bottom: 40 },
        xAxis: { type: 'category', data: d.kola_test, name: 'kolo', nameLocation: 'middle', nameGap: 26 },
        yAxis: { type: 'value', name: 'pogodaka više od očekivanog', nameLocation: 'middle', nameGap: 40, splitLine: { lineStyle: { color: BOJE.mreza } } },
        series: [granica('granica slučajnosti (95 %)', 1), granica('donja', -1),
          ...this.labModeli().map(m => ({ name: ime(m), type: 'line', data: d.rezultati[m].visak, symbol: 'none',
            lineStyle: { color: this.labBoja(m), width: m === 'K' ? 1.5 : 2, type: m === 'K' ? 'dashed' : 'solid' },
            itemStyle: { color: this.labBoja(m) } }))],
      });
      // Raspodela pogodaka po kolu (0..7) naspram hipergeometrijske.
      const k = [0, 1, 2, 3, 4, 5, 6, 7];
      crtaj('lab-raspodela', {
        ...bazaOpcija(),
        tooltip: { ...tt, valueFormatter: v => v == null ? '—' : this.grBroj(v, 2) + ' %' },
        legend: { top: 0, textStyle: { color: BOJE.tekst }, data: [...this.labModeli().map(ime), 'očekivano slučajno'] },
        grid: { left: 50, right: 16, top: 52, bottom: 40 },
        xAxis: { type: 'category', data: k.map(String), name: 'pogodaka u kolu', nameLocation: 'middle', nameGap: 26 },
        yAxis: { type: 'value', name: '% kola', nameLocation: 'middle', nameGap: 34, splitLine: { lineStyle: { color: BOJE.mreza } } },
        series: [...this.labModeli().map(m => ({ name: ime(m), type: 'bar', itemStyle: { color: this.labBoja(m) },
            data: d.rezultati[m].raspodela.map(c => +(100 * c / d.rezultati[m].kola).toFixed(2)) })),
          { name: 'očekivano slučajno', type: 'line', data: d.pmf.map(p => +(100 * p).toFixed(2)), symbolSize: 7,
            lineStyle: { color: '#e6edf3', width: 1.5 }, itemStyle: { color: '#e6edf3' } }],
      });
      // META-T: težina najjačeg modela kroz vreme.
      if (d.meta && document.getElementById('lab-meta')) {
        crtaj('lab-meta', {
          ...bazaOpcija(), tooltip: { ...tt, valueFormatter: v => v == null ? '—' : this.grBroj(v, 2) },
          grid: { left: 52, right: 16, top: 16, bottom: 40 },
          xAxis: { type: 'category', data: d.kola_test, name: 'kolo', nameLocation: 'middle', nameGap: 26 },
          yAxis: { type: 'value', min: 0, max: 1, name: 'najveća težina', nameLocation: 'middle', nameGap: 36, splitLine: { lineStyle: { color: BOJE.mreza } } },
          series: [{ name: 'Najveća težina META-T', type: 'line', data: d.meta.kolebanje.najveca, symbol: 'none',
            lineStyle: { color: '#7fd1b9', width: 1.2 }, itemStyle: { color: '#7fd1b9' },
            markLine: { silent: true, symbol: 'none', label: { color: BOJE.tekst, formatter: 'sve jednako', position: 'insideEndTop' },
              data: [{ yAxis: +(1 / d.meta.bazni.length).toFixed(4), lineStyle: { color: BOJE.tekst, type: 'dotted' } }] } }],
        });
      }
      // Entropija u kliznom prozoru, sa pojasom 5–95 % iz simuliranih ispravnih istorija.
      const E = this.labEntropija();
      if (E) {
        const ravna = (v, naziv, tip) => ({ name: naziv, yAxis: v, lineStyle: { color: BOJE.tekst, type: tip } });
        crtaj('lab-entropija', {
          ...bazaOpcija(), tooltip: { ...tt, valueFormatter: v => v == null ? '—' : this.grBroj(v, 4) },
          grid: { left: 62, right: 16, top: 20, bottom: 40 },
          xAxis: { type: 'category', data: E.kola, name: 'kolo (kraj prozora)', nameLocation: 'middle', nameGap: 26 },
          yAxis: { type: 'value', name: 'entropija (bitova)', nameLocation: 'middle', nameGap: 46, scale: true,
                   min: v => +(Math.min(v.min, E.pojas.od) - 0.005).toFixed(3), max: v => +(Math.max(v.max, E.pojas.do) + 0.005).toFixed(3),
                   splitLine: { lineStyle: { color: BOJE.mreza } } },
          series: [{ name: 'Entropija', type: 'line', data: E.niz, symbol: 'none', lineStyle: { color: BOJE.accent, width: 1.5 },
            itemStyle: { color: BOJE.accent },
            markLine: { silent: true, symbol: 'none', label: { color: BOJE.tekst, formatter: p => p.name, position: 'insideEndTop' },
              data: [ravna(E.pojas.do, 'slučajno 95 %', 'dotted'), ravna(E.pojas.medijana, 'slučajno medijana', 'dashed'),
                     ravna(E.pojas.od, 'slučajno 5 %', 'dotted')] } }],
        });
      }
    },

    labZakljucak() {
      const d = this.lab.podaci; if (!d || !d.ok) return '';
      const R = d.rezultati, n = R.A.kola.toLocaleString('sr-RS');
      const iznad = d.testirani.filter(m => R[m].znacajno);
      if (!iznad.length) {
        return `Nijedan model ne pogađa više od slučajnog izbora. Kroz ${n} kola slučajan izbor u proseku pogađa `
          + `${this.grBroj(d.ocekivano, 3)} brojeva po kolu, a modeli: statistika ${this.grBroj(R.A.prosek, 3)}, `
          + `numerologija ${this.grBroj(R.B.prosek, 3)}, hibrid ${this.grBroj(R.C.prosek, 3)}, `
          + `tri ciklusa ${this.grBroj(R.D.prosek, 3)}. Razlike su u granicama `
          + 'koje proizvodi sama slučajnost (vidi kontrolu). To je očekivan i validan rezultat: bubanj ne zna ni koji je datum '
          + 'ni šta je ranije izvučeno, pa ni numerologija ni istorija ne mogu da pomeru verovatnoću.';
      }
      const imena = iznad.map(m => d.modeli[m]).join(', ');
      const bubanj = R.A.znacajno && (R.B.znacajno || R.C.znacajno || R.D.znacajno)
        ? ' Pošto je i statistika iznad slučajnog, prvo proveri ravnomernost bubnja: ako bubanj favorizuje neke brojeve, '
          + 'i numerologija dobija višak samo zato što češće bira male brojeve (dan, mesec), bez ikakve veze sa datumom.'
        : '';
      return `${imena}: više pogodaka nego što slučajnost dopušta i posle korekcije za ${d.testirani.length} testova. Pre nego što poveruješ, `
        + 'pogledaj da li je višak stabilan u sve četiri četvrtine istorije i da li se ponavlja na novim kolima. Kod ispravnog bubnja '
        + 'ovo se očekuje u manje od 5 % ponavljanja eksperimenta.' + bubanj;
    },

    labZakljucakNum() {
      const d = this.lab.podaci; if (!d || !d.ok || !d.num) return '';
      const R = d.rezultati, N = this.labNumModeli();
      const iznad = N.filter(m => R[m].znacajno), perm = N.filter(m => R[m].p_perm <= d.alfa);
      if (!iznad.length && !perm.length) {
        const najbolji = N.reduce((a, m) => R[m].prosek > R[a].prosek ? m : a, N[0]);
        return `Nijedan NUM-LOTTO režim ne pogađa više od slučajnog izbora. Najviši prosek ima ${najbolji} `
          + `(${this.grBroj(R[najbolji].prosek, 3)} po kolu, slučajno ${this.grBroj(d.ocekivano, 3)}), ali je to u granicama slučajnosti `
          + 'i po tačnoj raspodeli i po permutacionom testu. Prema specifikaciji, to je validan rezultat eksperimenta.';
      }
      const deo = [];
      if (iznad.length) deo.push(`iznad slučajnog posle Holmove korekcije: ${iznad.join(', ')}`);
      if (perm.length) deo.push(`permutacioni test ispod ${this.grBroj(d.alfa, 2)} (bez korekcije): ${perm.join(', ')}`);
      return 'Odstupanje — ' + deo.join('; ') + '. Prema specifikaciji ovo je razlog za dodatnu proveru, ne dokaz: rezultat mora da se '
        + 'ponovi u sve četiri četvrtine i na novim, ranije neviđenim kolima, bez menjanja pravila.';
    },
    labZakljucakGem() {
      const d = this.lab.podaci; if (!d || !d.ok || !d.gem) return '';
      const R = d.rezultati, G = this.labGemModeli();
      const iznad = G.filter(m => R[m].znacajno), perm = G.filter(m => R[m].p_perm <= d.alfa);
      const ispod = G.filter(m => R[m].interval && R[m].interval[1] < d.ocekivano);
      let t;
      if (!iznad.length && !perm.length) {
        const najbolji = G.reduce((a, m) => R[m].prosek > R[a].prosek ? m : a, G[0]);
        t = `Nijedan GEM model ne pogađa više od slučajnog izbora. Najviši prosek ima ${najbolji} `
          + `(${this.grBroj(R[najbolji].prosek, 3)} po kolu, slučajno ${this.grBroj(d.ocekivano, 3)}). Prediktivna prednost nije pokazana.`;
      } else {
        const deo = [];
        if (iznad.length) deo.push(`iznad slučajnog posle Holmove korekcije: ${iznad.join(', ')}`);
        if (perm.length) deo.push(`permutacioni test ispod ${this.grBroj(d.alfa, 2)} (bez korekcije): ${perm.join(', ')}`);
        t = 'Odstupanje — ' + deo.join('; ') + '. To je razlog za proveru na novim kolima bez menjanja pravila, ne dokaz.';
      }
      if (ispod.length) t += ` ${ispod.join(', ')} je ispod slučajnog (ceo 95 % interval ispod ${this.grBroj(d.ocekivano, 3)}). `
        + 'Ispravan bubanj ne može da „izbegava" tiket napravljen pre izvlačenja, pa je to najverovatnije slučajnost među mnogo testiranih modela; '
        + 'biranje „suprotnih" brojeva bi bilo štelovanje posle gledanja u rezultat.';
      return t;
    },
    labMetaKolebanje() {
      const d = this.lab.podaci; if (!d || !d.ok || !d.meta) return '';
      const k = d.meta.kolebanje, n = d.rezultati['META-T'].kola;
      return `META-T je promenio vodeći model ${k.promena_lidera.toLocaleString('sr-RS')} puta u ${n.toLocaleString('sr-RS')} kola. `
        + 'Najčešće je vodio: ' + k.lideri.map(l => `${l.model} (${this.grBroj(100 * l.udeo, 0)} % kola)`).join(', ') + '. '
        + `U proseku je težina bila raspoređena kao na ${this.grBroj(k.efektivno, 1)} od ${d.meta.bazni.length} modela. `
        + 'Grafikon: težina najjačeg modela u svakom kolu (1 = sve na jednom modelu).';
    },
    labZakljucakMeta() {
      const d = this.lab.podaci; if (!d || !d.ok || !d.meta) return '';
      const R = d.rezultati, M = this.labMetaModeli();
      const iznad = M.filter(m => R[m].znacajno);
      if (iznad.length) return `${iznad.join(', ')}: više pogodaka nego što slučajnost dopušta i posle Holmove korekcije. `
        + 'Pre nego što poveruješ, proveri da li se višak drži u sve četiri četvrtine i na novim kolima, bez menjanja pravila.';
      return `Ni meta-model ne pogađa više od slučajnog izbora (META-T ${this.grBroj(R['META-T'].prosek, 3)}, META-K ${this.grBroj(R['META-K'].prosek, 3)}, `
        + `slučajno ${this.grBroj(d.ocekivano, 3)} po kolu). Greška prethodnog kola ne govori ništa o sledećem, pa korekcija juri šum: težine stalno prelaze `
        + 's modela na model, a nijedan ne zadrži prednost. Ovo je najjači test koji Laboratorija ima: kad ni učenje na greškama svih modela '
        + 'ne nađe pravilnost, nijedan od tih modela ne nosi informaciju o sledećem izvlačenju.';
    },
    labNumPravila(r) {
      const ime = { date_root: 'koren datuma', draw_cycle: 'ciklus kola', day_cycle: 'ciklus dana', month_root: 'koren meseca',
                    pythagorean: 'Pitagorejski', chaldean: 'Kaldejski', master: 'glavni broj' };
      return r.pravila.length ? r.pravila.map(p => ime[p] || p).join(', ') : '—';
    },

    labZakljucakRedosleda() {
      const d = this.lab.podaci; if (!d || !d.ok) return '';
      const R = d.redosled;
      if (!R.redosled_ok) return `Pažnja: ${R.sortiranih} kola je upisano rastuće, pa redosled izvlačenja verovatno nije sačuvan i ovi testovi ne važe.`;
      const zn = R.redovi.filter(r => r.znacajno);
      if (!zn.length) return 'Nijedna pozicija ne pokazuje vezu sa korenom datuma ili kola: prvi, drugi, … sedmi izvučeni broj ima isti koren kao datum '
        + 'onoliko često koliko i slučajan broj (posle korekcije za 14 testova). Redosled izvlačenja ne nosi numerološku poruku.';
      return 'Odstupanje posle korekcije: ' + zn.map(r => `${r.pozicija}. izvučeni i ${R.ciljevi[r.cilj]}`).join(', ')
        + '. Proveri da li se ponavlja u novim kolima pre nego što mu poveruješ.';
    },

    labZakljucakEntropije() {
      const d = this.lab.podaci; if (!d || !d.ok) return '';
      const E = d.entropija;
      if (!E.broj_znacajnih) return 'Entropija se kreće u granicama ispravnog bubnja u sva tri prozora: učestalosti nisu koncentrisanije nego što daje slučajnost, '
        + 'niti se smenjuju „režimi" (kolebanje kroz vreme je kao u simulacijama). Nema ciklusa koje bi modeli mogli da prate.';
      const st = [];
      E.prozori.forEach(e => { if (e.nize) st.push(`niža entropija u prozoru od ${e.prozor} kola`); if (e.kolebljivije) st.push(`veće kolebanje u prozoru od ${e.prozor} kola`); });
      return 'Odstupanje od ispravnog bubnja: ' + st.join(', ') + '. Niža entropija znači da neki brojevi izlaze češće; proveri ravnomernost na Mapi kombinacija.';
    },

    toast(tekst, tip = '') {
      const id = Date.now() + Math.random();
      this.toasts.push({ id, tekst, tip });
      setTimeout(() => { this.toasts = this.toasts.filter(t => t.id !== id); }, 3600);
    },

    klasaBroja(b) {
      if (!this.dash) return 'neutralan';
      if (this.dash.vruci.includes(b)) return 'vruc';
      if (this.dash.hladni.includes(b)) return 'hladan';
      return 'neutralan';
    },
    formatSkor(s) { return s < 1 ? Number(s).toExponential(3) : Number(s).toFixed(2); },
    redBrojevi(r) { return [r.b1, r.b2, r.b3, r.b4, r.b5, r.b6, r.b7]; },
    formatKolo(k) { if (k == null) return '—'; const s = String(k); return s.length > 4 ? s.slice(0, 4) + '-' + s.slice(4) : s; },

    // ---------- ISTRAŽI ISTORIJU ----------
    istKolaObrnuto() { return this.ist.kontekst ? [...this.ist.kontekst.kola].reverse() : []; },

    async ucitajIstorijskiPregled() {
      this.ist.loading = true;
      try {
        if (this.ist.granica == null) {
          const g = await jget('/api/istorija/granice');
          this.ist.granica = g.najnovije;   // start = najnovije poznato kolo
        }
        if (this.ist.granica == null) { this.ist.kontekst = null; return; }  // prazna baza
        const k = await jget(`/api/istorija/kontekst?granica=${this.ist.granica}&prozor=${this.ist.prozor}`);
        this.ist.kontekst = k;
        this.ist.cilj = k.cilj;
        if (this.ist.broj != null) await this.istorijaBroj(this.ist.broj);   // osveži otvoreni detalj
        // osveži otvorene collapsible sekcije (Faza 3) da prate granicu/prozor
        if (this.ist.otvori.razl) await this.ucitajIstRazlicitost();
        if (this.ist.otvori.rang) await this.ucitajIstRangiranje();
        // vremeplov (Faza 4): ako je prognoza već izračunata, preračunaj za novu granicu
        if (this.ist.otvori.prog && this.ist.vremeplov.podaci) await this.vremeplovIzracunaj();
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
      this.ist.loading = false;
    },

    istToggle(sekcija) {
      this.ist.otvori[sekcija] = !this.ist.otvori[sekcija];
      if (!this.ist.otvori[sekcija]) return;
      if (sekcija === 'razl' && !this.ist.razl) this.ucitajIstRazlicitost();
      if (sekcija === 'rang' && !this.ist.rang) this.ucitajIstRangiranje();
    },

    async ucitajIstRazlicitost() {
      this.ist.razl = null;
      if (this.ist.cilj == null) return;   // granica = najnovije → nema cilja
      try {
        this.ist.razl = await jget(`/api/istorija/razlicitost?cilj=${this.ist.cilj}&prozor=${this.ist.prozor}`);
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
    },

    async ucitajIstRangiranje() {
      try {
        this.ist.rang = await jget(`/api/istorija/rangiranje?granica=${this.ist.granica}&prozor=${this.ist.prozor}`);
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
    },

    istSazetakSort() {
      const s = this.ist.kontekst && this.ist.kontekst.sazetak;
      return s ? [...s.brojevi].sort((a, b) => b.pojavljivanja - a.pojavljivanja || a.broj - b.broj) : [];
    },
    istRangSort() {
      const r = this.ist.rang;
      return r ? [...r.tabela].sort((a, b) => a.hibrid.rang - b.hibrid.rang) : [];
    },

    // Vremeplov prognoze (Faza 4)
    async vremeplovIzracunaj() {
      this.ist.vremeplov.ishod = null;            // stari ishod se ne prenosi na novu tačku
      this.ist.vremeplov.radi = true;
      try {
        this.ist.vremeplov.podaci = await jget(`/api/istorija/prognoza?granica=${this.ist.granica}`);
        try { this.ist.sekv = await jget(`/api/sekv/korak?granica=${this.ist.granica}`); }
        catch (e) { this.ist.sekv = null; }   // stanje još nije rekonstruisano — panel to preskače
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
      this.ist.vremeplov.radi = false;
    },
    async vremeplovIshod() {
      this.ist.vremeplov.radi = true;
      try {
        this.ist.vremeplov.ishod = await jget(`/api/istorija/prognoza/ishod?granica=${this.ist.granica}`);
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
      this.ist.vremeplov.radi = false;
    },
    vremeplovBroj(red) {
      // jednobrojna prognoza: kad postoji ishod, oboji po pogotku
      const i = this.ist.vremeplov.ishod;
      if (!i) return 'neutralan';
      const o = i.jedan_broj.find(x => x.metod === red.metod);
      return o && o.pogodak ? 'vruc' : 'hladan';
    },
    vremeplovPreklapanje(metod) {
      const i = this.ist.vremeplov.ishod;
      if (!i) return '—';
      const o = i.kombinacija.find(x => x.metod === metod);
      return o ? o.preklapanje : '—';
    },

    async istorijaBroj(broj) {
      this.ist.broj = broj;
      try {
        const d = await jget(`/api/istorija/broj/${broj}?granica=${this.ist.granica}&prozor=${this.ist.prozor}`);
        this.ist.detalj = d;
        this.$nextTick(() => {
          const t = d.timeline;
          crtaj('ist-timeline', {
            ...bazaOpcija(),
            grid: { left: 8, right: 12, top: 10, bottom: 20 },
            tooltip: { trigger: 'axis', backgroundColor: '#1c2330', borderColor: '#262d3a', textStyle: { color: '#e6edf3' },
              formatter: p => { const i = p[0].dataIndex; return this.formatKolo(t[i].kolo) + (t[i].pojavio ? ' · izašao' : ' · nije'); } },
            xAxis: { type: 'category', data: t.map(x => x.kolo), show: false },
            yAxis: { type: 'value', max: 1, min: 0, show: false },
            series: [{ type: 'bar', barWidth: '70%',
              data: t.map(x => ({ value: x.pojavio ? 1 : 0.06, itemStyle: { color: x.pojavio ? BOJE.accent : BOJE.mreza, borderRadius: [2, 2, 0, 0] } })) }],
          });
        });
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
    },

    brojRecenica() {
      const d = this.ist.detalj; if (!d) return '';
      const veza = d.znacajno ? 'razlika je značajna (proveriti)' : 'razlika nije značajna';
      return `Broj ${d.broj} se pojavio ${d.u_prozoru} puta u poslednjih ${d.prozor_n} kola; ` +
             `očekivanje ≈ ${d.ocekivano}; ${veza}.`;
    },

    istGranica(kolo) {
      if (kolo == null) return;
      this.ist.granica = kolo;
      this.ucitajIstorijskiPregled();
    },

    async izaberiKolo(kolo) {
      // Klik na kolo u tabeli: to kolo postaje cilj -> granica je kolo pre njega.
      try {
        const d = await jget(`/api/istorija/kolo/${kolo}`);
        this.ist.granica = d.prethodno != null ? d.prethodno : kolo;  // najstarije: ostaje granica
        this.ucitajIstorijskiPregled();
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
    },

    // ---------- MAPA KOMBINACIJA ----------
    mapaSloj() {
      const prazan = { sloj: '', opis: '', min: 0, max: 0 };
      if (!this.mapa.info) return prazan;
      return this.mapa.info.slojevi.find(s => s.sloj === this.mapa.sloj) || prazan;
    },

    mapaSkala(v) {
      // Opsezi osobina su celi brojevi, a ocena nije — legenda ne treba decimale.
      return v == null ? '' : Math.round(v).toLocaleString('sr-RS');
    },

    mapaRecenicaSloja() {
      const s = this.mapaSloj();
      if (!s.sloj) return '';
      if (!s.iz_baze) {
        return `Boja je osobina same kombinacije (${s.opis.toLowerCase()}), `
          + 'ne verovatnoća i ne učestalost izvlačenja.';
      }
      const strategija = s.strategija_svezine === 'favorizuj' ? '„favorizuj sveže"' : s.strategija_svezine;
      return `Boja je ocena Generatora — jedini sloj koji zavisi od baze. Pločice su ispečene za `
        + `stanje do kola ${this.formatKolo(s.granica)} (${(s.broj_kola || 0).toLocaleString('sr-RS')} kola), `
        + `strategijom ${strategija} i bez pristrasnosti, i ne menjaju se pri unosu novog kola. `
        + 'Ocena je pravilo po kom Generator bira, a ne verovatnoća: sve kombinacije imaju istu šansu.';
    },

    async ucitajMapu() {
      try {
        if (!this.mapa.info) {
          this.mapa.info = await jget('/api/mapa/info');
          if (!this.mapa.sloj && this.mapa.info.slojevi.length) this.mapa.sloj = this.mapa.info.slojevi[0].sloj;
        }
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); return; }
      if (!this.mapa.info.slojevi.length) return;      // pločice nisu generisane
      if (!this.mapa.stvarno) await this.mapaUcitajTacke();
      this.$nextTick(() => this.mapaPostavi());
    },

    mapaPostavi(pokusaj = 0) {
      const el = document.getElementById('mapa-platno');
      if (!el) {
        if (this.strana === 'mapa' && pokusaj < 100) setTimeout(() => this.mapaPostavi(pokusaj + 1), 60);
        return;
      }
      // Alpine-ov x-if ume da zameni platno; tada je stara instanca vezana za DOM
      // koji više ne postoji i javlja veličinu 0 (isti problem kao kod ECharts-a).
      if (mapaL && mapaL.getContainer() !== el) {
        mapaL.remove();
        mapaL = mapaSlojL = mapaOznakaL = null;
        this.mapa.uklopljeno = false;
      }
      const MAXZ = this.mapa.info.max_zoom, DIM = this.mapa.info.dimenzija;
      const novoPlatno = !mapaL;
      if (!mapaL) {
        mapaL = L.map(el, {
          crs: L.CRS.Simple, minZoom: 0, maxZoom: MAXZ + 3,
          attributionControl: false, zoomControl: true,
          preferCanvas: true,               // hiljade tačaka idu na canvas, ne u SVG

          // sitniji korak da mapa popuni platno; dugmad i dalje idu po ceo nivo
          zoomSnap: 0.25, zoomDelta: 1,
          // točak miša ostaje stranici (mapa je usred duge strane); Ctrl+točak zumira
          scrollWheelZoom: false,
        });
        el.addEventListener('wheel', e => {
          if (!e.ctrlKey) return;
          e.preventDefault();
          if (e.deltaY < 0) mapaL.zoomIn(1); else mapaL.zoomOut(1);
        }, { passive: false });
        // Putanja u svom sloju iznad pločica, a ispod tačaka (overlayPane je 400).
        mapaL.createPane('putanja');
        mapaL.getPane('putanja').style.zIndex = 390;
        mapaPutCrtac = L.canvas({ pane: 'putanja' });
        // Koordinate mape su pikseli najvišeg zuma, pa je (x, y) uvek ćelija kombinacije.
        mapaGranice = L.latLngBounds(mapaL.unproject([0, 0], MAXZ), mapaL.unproject([DIM, DIM], MAXZ));
        mapaL.setMaxBounds(mapaGranice.pad(0.1));
        mapaL.on('click', e => this.mapaKlik(e));
        mapaL.on('zoomend', () => { this.mapa.zum = mapaL.getZoom(); this.mapaAzurirajTacke(); });
        // Prvi fitBounds mora odmah: dok mapa nema postavljen pogled, Leaflet
        // ignoriše invalidateSize i veličina zauvek ostane 0.
        mapaL.fitBounds(mapaGranice);
        // Platno je skriveno dok se ne otvori tab, a menja veličinu i sa prozorom;
        // Leaflet mora da sazna za svaku takvu promenu, inače ostane na veličini 0.
        new ResizeObserver(() => this.mapaOsveziVelicinu()).observe(el);
      }
      if (novoPlatno) this.mapa.uklopljeno = false;
      this.mapaPostaviSloj();
      if (novoPlatno || !mapaSetovi.stvarno) this.mapaGradiSetove();
      this.mapaCrtajTacke();
      if (novoPlatno) mapaZoneL = null;
      this.mapaCrtajZoneNaMapi();
      this.mapaOsveziVelicinu();
    },

    mapaOsveziVelicinu() {
      if (!mapaL) return;
      mapaL.invalidateSize();
      const v = mapaL.getSize();
      if (!v.x || !v.y) return;             // platno još nije vidljivo
      if (!this.mapa.uklopljeno) {          // prvi put kad se zna prava veličina
        mapaL.fitBounds(mapaGranice);
        this.mapa.uklopljeno = true;
        this.mapaOznaci();
      }
      this.mapa.zum = mapaL.getZoom();
    },

    mapaPostaviSloj() {
      if (!mapaL) return;
      const MAXZ = this.mapa.info.max_zoom;
      if (mapaSlojL) mapaL.removeLayer(mapaSlojL);
      mapaSlojL = L.tileLayer(`/mapa/${this.mapa.sloj}/{z}/{x}/{y}.png`, {
        tileSize: this.mapa.info.velicina_plocice, minZoom: 0, maxZoom: MAXZ + 3,
        maxNativeZoom: MAXZ, noWrap: true, bounds: mapaGranice,
      }).addTo(mapaL);
    },

    async mapaUcitajTacke(seed = null) {
      try {
        if (!this.mapa.stvarno) {
          const s = await jget('/api/mapa/tacke');
          this.mapa.stvarno = s.tacke;
          this.mapa.korak = Math.max(0, s.tacke.length - 1);   // start: cela istorija
        }
        const k = await jget('/api/mapa/slucajno' + (seed === null ? '' : `?seed=${seed}`));
        this.mapa.slucajno = k.tacke;
        this.mapa.seed = k.seed;
        // podaci mogu stići i pošto je mapa već gore
        if (mapaL) { this.mapaGradiSetove(); this.mapaCrtajTacke(); }
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
    },

    async mapaNoviUzorak() {
      // Isti broj tačaka, drugi seed — poenta je da slika svaki put izgleda isto tako.
      this.mapa.radiUzorak = true;
      this.mapaStani();
      try {
        await this.mapaUcitajTacke(Math.floor(Math.random() * 1e9));
        if (this.mapa.prikaz === 'stvarno') this.mapa.prikaz = 'slucajno';
        this.mapaStilSetova();
        this.mapaCrtajTacke();
      } finally { this.mapa.radiUzorak = false; }
    },

    mapaPrikazi(prikaz) { this.mapa.prikaz = prikaz; this.mapaStilSetova(); this.mapaCrtajTacke(); },

    mapaPoluprecnik() {
      // Na malom zumu tačke moraju biti sitne: 1.422 krupnih kružića prekriju mapu
      // i slika bi lagala da je prostor pun. Na velikom zumu smeju da porastu.
      const z = mapaL ? mapaL.getZoom() : 0;
      return Math.max(1.2, Math.min(4.5, 1.4 + (z - 1) * 0.7));
    },

    mapaAzurirajTacke() {
      const r = this.mapaPoluprecnik();
      Object.values(mapaSetovi).forEach(set => set && set.tacke.elem.forEach(m => m.setRadius(r)));
    },

    mapaBojaTacaka(ime) {
      // Kad se gleda jedan set, oba imaju IDENTIČAN stil — u tome je poenta kontrole.
      // Boje se razlikuju samo kad su oba seta na mapi istovremeno.
      if (this.mapa.prikaz !== 'oba') return '#f2f6fb';
      return ime === 'stvarno' ? BOJE.vruc : '#f2f6fb';
    },

    mapaCrtaSlucajne() {
      // Putanja je i za stvarno i za slučajno obojena preklapanjem; kad su oba na
      // mapi, isprekidana linija kaže samo KOJI je set, ne i nešto o podacima.
      return this.mapa.prikaz === 'oba' ? '3,4' : null;
    },

    mapaGradiSetove() {
      // Pravi sve markere i sve segmente za oba seta. Poziva se pri prvom crtanju,
      // pri novom platnu i pri novom slučajnom uzorku — nikad na korak vremena.
      if (!mapaL || !this.mapa.info) return;
      const MAXZ = this.mapa.info.max_zoom;
      for (const ime of ['stvarno', 'slucajno']) {
        const stari = mapaSetovi[ime];
        if (stari) { mapaL.removeLayer(stari.tacke.grupa); mapaL.removeLayer(stari.put.grupa); }
        mapaSetovi[ime] = null;
        const niz = this.mapa[ime];
        if (!niz || !niz.length) continue;
        const boja = this.mapaBojaTacaka(ime);
        const crta = ime === 'slucajno' ? this.mapaCrtaSlucajne() : null;
        const tacke = [], segmenti = [null];      // segment i spaja tačku i-1 sa tačkom i
        let prethodna = null;
        niz.forEach((t, i) => {
          // +0.5 da tačka stoji na sredini svoje ćelije, a ne u njenom uglu
          const p = mapaL.unproject([t.x + 0.5, t.y + 0.5], MAXZ);
          const m = L.circleMarker(p, { radius: this.mapaPoluprecnik(), weight: 0,
                                        fillColor: boja, fillOpacity: 0.9 });
          m.on('click', e => {
            L.DomEvent.stop(e);                   // da klik ne ode i mapi ispod
            this.mapaKlikTacka(ime, i);
          });
          m.bindTooltip(this.mapaOpisTacke(ime, i), { direction: 'top', opacity: 0.95 });
          tacke.push(m);
          if (prethodna) {
            segmenti.push(L.polyline([prethodna, p], {
              color: bojaPreklapanja(t.preklapanje_sa_prethodnim),
              weight: 1.6, opacity: 0.8, dashArray: crta, interactive: false,
              pane: 'putanja', renderer: mapaPutCrtac,
            }));
          }
          prethodna = p;
        });
        mapaSetovi[ime] = {
          tacke: { grupa: L.layerGroup(), elem: tacke, lo: 0, hi: -1 },
          put: { grupa: L.layerGroup(), elem: segmenti, lo: 1, hi: 0 },
        };
      }
    },

    mapaStilSetova() {
      // Promena prikaza (Stvarno/Slučajno/Oba) menja samo boju, ne i geometriju.
      const r = this.mapaPoluprecnik();
      for (const ime of ['stvarno', 'slucajno']) {
        const set = mapaSetovi[ime];
        if (!set) continue;
        const boja = this.mapaBojaTacaka(ime);
        set.tacke.elem.forEach(m => m.setStyle({ fillColor: boja, radius: r }));
        if (ime === 'slucajno') {
          const crta = this.mapaCrtaSlucajne();
          set.put.elem.forEach(l => l && l.setStyle({ dashArray: crta }));
        }
      }
    },

    mapaCrtajTacke() {
      if (!mapaL || !this.mapa.info) return;
      const MAXZ = this.mapa.info.max_zoom;
      const korak = this.mapaKorak();
      if (mapaSadL) { mapaL.removeLayer(mapaSadL); mapaSadL = null; }
      const sada = [];
      for (const ime of ['stvarno', 'slucajno']) {
        const set = mapaSetovi[ime];
        if (!set) continue;
        if (this.mapa.prikaz !== ime && this.mapa.prikaz !== 'oba') {
          mapaOpseg(set.tacke, 0, -1);
          mapaOpseg(set.put, 1, 0);
          mapaL.removeLayer(set.tacke.grupa);
          mapaL.removeLayer(set.put.grupa);
          continue;
        }
        if (!mapaL.hasLayer(set.put.grupa)) set.put.grupa.addTo(mapaL);      // putanja ide ispod tačaka
        if (!mapaL.hasLayer(set.tacke.grupa)) set.tacke.grupa.addTo(mapaL);
        const hi = Math.min(korak, set.tacke.elem.length - 1);
        mapaOpseg(set.tacke, 0, hi);
        const rep = Number(this.mapa.rep) || 0;                             // 0 = ceo put
        if (this.mapa.putanja && hi >= 1) mapaOpseg(set.put, rep ? Math.max(1, hi - rep + 1) : 1, hi);
        else mapaOpseg(set.put, 1, 0);
        if (hi >= 0 && !this.mapaNaKrajuVremena()) {
          const t = this.mapa[ime][hi];
          sada.push(L.circleMarker(mapaL.unproject([t.x + 0.5, t.y + 0.5], MAXZ),
            { radius: 7, color: '#f2f6fb', weight: 2, fill: false, interactive: false }));
        }
      }
      if (sada.length) mapaSadL = L.layerGroup(sada).addTo(mapaL);
    },

    // ---------- vreme na mapi: isti pojam „granica" kao u Istraži istoriju ----------
    mapaBrojKola() { return (this.mapa.stvarno || []).length; },

    mapaKorak() {
      const n = this.mapaBrojKola();
      if (!n) return -1;
      return Math.max(0, Math.min(Number(this.mapa.korak) || 0, n - 1));
    },

    mapaNaKrajuVremena() { return this.mapaKorak() >= this.mapaBrojKola() - 1; },

    mapaTekuceKolo() {
      const t = (this.mapa.stvarno || [])[this.mapaKorak()];
      return t ? t.kolo : null;
    },

    mapaVreme() { this.mapaStani(); this.mapaCrtajTacke(); },

    mapaPomeri(d) {
      const n = this.mapaBrojKola();
      if (!n) return;
      this.mapaStani();
      this.mapa.korak = Math.max(0, Math.min(this.mapaKorak() + d, n - 1));
      this.mapaCrtajTacke();
    },

    mapaVremeNaKolo(kolo) {
      const i = (this.mapa.stvarno || []).findIndex(t => t.kolo === kolo);
      if (i < 0) return;
      this.mapaStani();
      this.mapa.korak = i;
      this.mapaCrtajTacke();
    },

    mapaKorakAnimacije() {
      // Cela istorija prođe za oko pola minuta bez obzira na to koliko ima kola.
      return Math.max(1, Math.round(this.mapaBrojKola() / 400));
    },

    mapaPusti() {
      if (mapaTajmer) { this.mapaStani(); return; }
      const n = this.mapaBrojKola();
      if (!n) return;
      if (this.mapaNaKrajuVremena()) this.mapa.korak = 0;    // sa kraja kreni ispočetka
      this.mapa.animira = true;
      const d = this.mapaKorakAnimacije();
      mapaTajmer = setInterval(() => {
        if (this.strana !== 'mapa' || this.mapaNaKrajuVremena()) { this.mapaStani(); return; }
        this.mapa.korak = Math.min(this.mapaKorak() + d, this.mapaBrojKola() - 1);
        this.mapaCrtajTacke();
      }, 70);
      this.mapaCrtajTacke();
    },

    mapaStani() {
      if (mapaTajmer) { clearInterval(mapaTajmer); mapaTajmer = null; }
      this.mapa.animira = false;
    },

    mapaSveVreme() {
      this.mapaStani();
      this.mapa.korak = Math.max(0, this.mapaBrojKola() - 1);
      this.mapaCrtajTacke();
    },

    mapaOpisTacke(ime, i) {
      const t = this.mapa[ime][i];
      const glava = t.kolo != null ? `kolo ${this.formatKolo(t.kolo)}` : `slučajna tačka ${i + 1}`;
      if (t.preklapanje_sa_prethodnim == null) return glava + ' · prva u nizu';
      return `${glava} · deli ${t.preklapanje_sa_prethodnim} od 7 sa prethodnom`;
    },

    async mapaKlikTacka(ime, i) {
      const t = this.mapa[ime][i];
      await this.mapaUcitajCeliju(`/api/mapa/komb?x=${t.x}&y=${t.y}`, false);
    },

    mapaZaboraviPodatke() {
      // Novo kolo menja i broj tačaka i veličinu kontrolnog seta, pa se sve učitava
      // ponovo pri sledećem otvaranju mape. Bez ovoga bi slajder ostao na starom broju kola.
      this.mapaStani();
      for (const ime of ['stvarno', 'slucajno']) {
        const set = mapaSetovi[ime];
        if (set && mapaL) { mapaL.removeLayer(set.tacke.grupa); mapaL.removeLayer(set.put.grupa); }
        mapaSetovi[ime] = null;
      }
      if (mapaSadL && mapaL) { mapaL.removeLayer(mapaSadL); mapaSadL = null; }
      this.mapa.info = null;
      this.mapa.stvarno = null;
      this.mapa.slucajno = null;
      this.mapa.detalj = null;
      this.mapa.korak = 0;
      this.mapa.zone.podaci = null;
      this.mapa.zone.granica = null;
      this.mapaCrtajZoneNaMapi();
      this.mapaOznaci();
      if (this.strana === 'mapa') this.ucitajMapu();
    },

    mapaRecenicaRazmere() {
      if (!this.mapa.info || !this.mapa.stvarno) return '';
      const n = this.mapa.stvarno.length, uk = this.mapa.info.ukupno_kombinacija;
      const vid = this.mapaKorak() + 1;
      const procenat = (100 * vid / uk).toFixed(3).replace('.', ',');
      const dokle = vid < n
        ? `sve što je izvučeno do kola ${this.formatKolo(this.mapaTekuceKolo())}, od ukupno ${n.toLocaleString('sr-RS')} izvučenih.`
        : 'sve što je ikad izvučeno.';
      return `Na mapi je ${vid.toLocaleString('sr-RS')} od ${uk.toLocaleString('sr-RS')} `
        + `mogućih kombinacija (${procenat}%) — ${dokle} Tačke stoje onako kako teorija predviđa `
        + `za slučajno izvlačenje; uključi „Slučajno" i uporedi dve slike.`;
    },

    async mapaKlik(e) {
      const MAXZ = this.mapa.info.max_zoom, DIM = this.mapa.info.dimenzija;
      const p = mapaL.project(e.latlng, MAXZ);
      const x = Math.floor(p.x), y = Math.floor(p.y);
      if (x < 0 || y < 0 || x >= DIM || y >= DIM) return;
      await this.mapaUcitajCeliju(`/api/mapa/komb?x=${x}&y=${y}`, false);
    },

    async mapaUcitajCeliju(url, centriraj) {
      try {
        this.mapa.detalj = await jget(url);
        this.mapaOznaci(centriraj);
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
    },

    mapaOznaci(centriraj = false) {
      const d = this.mapa.detalj;
      if (!mapaL) return;
      if (mapaOznakaL) { mapaL.removeLayer(mapaOznakaL); mapaOznakaL = null; }
      if (!d || d.rang === null) return;
      const MAXZ = this.mapa.info.max_zoom;
      const okvir = L.latLngBounds(mapaL.unproject([d.x, d.y], MAXZ),
                                   mapaL.unproject([d.x + 1, d.y + 1], MAXZ));
      const sredina = okvir.getCenter();
      mapaOznakaL = L.layerGroup([
        L.rectangle(okvir, { color: '#ff6b4a', weight: 2, fill: false }),
        L.circleMarker(sredina, { radius: 9, color: '#ff6b4a', weight: 2, fill: false }),
      ]).addTo(mapaL);
      if (centriraj) mapaL.setView(sredina, Math.max(mapaL.getZoom(), MAXZ + 2));
    },

    mapaZatvori() { this.mapa.detalj = null; this.mapaOznaci(); },

    mapaCelaSlika() { if (mapaL && mapaGranice) mapaL.fitBounds(mapaGranice); },

    async mapaPronadjiTiket() {
      const t = (this.mapa.tiket || '').trim();
      if (!t) { this.toast('Unesi 7 brojeva.', 'err'); return; }
      await this.mapaUcitajCeliju(`/api/mapa/rang?brojevi=${encodeURIComponent(t)}`, true);
    },

    async mapaSlucajna() {
      // Nasumična ćelija; prazan deo krive je oko 8%, pa je nekoliko pokušaja dovoljno.
      const DIM = this.mapa.info.dimenzija;
      for (let i = 0; i < 6; i++) {
        const x = Math.floor(Math.random() * DIM), y = Math.floor(Math.random() * DIM);
        await this.mapaUcitajCeliju(`/api/mapa/komb?x=${x}&y=${y}`, true);
        if (this.mapa.detalj && this.mapa.detalj.brojevi) {
          this.mapa.tiket = this.mapa.detalj.brojevi.join(' ');
          return;
        }
      }
    },

    mapaRazmera() {
      if (!this.mapa.info) return '';
      const mz = this.mapa.info.max_zoom, z = this.mapa.zum;
      if (z >= mz) {
        const px = Math.round(Math.pow(2, z - mz) * 10) / 10;
        return px === 1 ? '1 piksel = 1 kombinacija' : `1 kombinacija = ${px}×${px} piksela`;
      }
      const n = Math.round(Math.pow(4, mz - z));
      return `1 piksel = prosek ${n.toLocaleString('sr-RS')} kombinacija`;
    },

    mapaOsobineTekst() {
      const o = this.mapa.detalj && this.mapa.detalj.osobine;
      if (!o) return '—';
      return `zbir ${o.zbir} · raspon ${o.raspon} · parnih ${o.parni} · dekada ${o.dekade}`;
    },

    mapaKoloZaOtvaranje() {
      const d = this.mapa.detalj;
      if (!d || !d.preklapanje) return null;
      return d.izvucena.length ? d.izvucena[0] : (d.preklapanje.maks ? d.preklapanje.maks.kolo : null);
    },

    mapaPreklapanjeRecenica() {
      const d = this.mapa.detalj, p = d && d.preklapanje;
      if (!p) return '';
      const delovi = [];
      if (d.izvucena.length) {
        delovi.push(`Ova kombinacija je izvučena: ${d.izvucena.map(this.formatKolo).join(', ')}.`);
      } else {
        delovi.push('Ova kombinacija nikad nije izvučena.');
        if (p.maks) delovi.push(`Najviše se poklopila sa kolom ${this.formatKolo(p.maks.kolo)} — ${p.maks.k} od 7 brojeva.`);
      }
      // ako je baš to poslednje kolo, „deli 7 sa samim sobom" ne govori ništa
      if (p.sa_prethodnim && !d.izvucena.includes(p.sa_prethodnim.kolo)) {
        delovi.push(`Sa poslednjim kolom (${this.formatKolo(p.sa_prethodnim.kolo)}) deli ${p.sa_prethodnim.k}.`);
      }
      delovi.push(`Za slučajnu kombinaciju očekuje se ${p.teorija.ocekivano.toFixed(2)} zajedničkih brojeva (σ ${p.teorija.sigma.toFixed(2)}).`);
      return delovi.join(' ');
    },

    // ---------- sekcija „Test": dužine skokova po mapi ----------
    mapaTestToggle() {
      this.mapa.test.otvoren = !this.mapa.test.otvoren;
      if (this.mapa.test.otvoren && !this.mapa.test.podaci) this.mapaUcitajSkokove();
      else if (this.mapa.test.otvoren) this.$nextTick(() => this.crtajSkokove());
    },

    async mapaUcitajSkokove() {
      const granica = this.mapaNaKrajuVremena() ? null : this.mapaTekuceKolo();
      this.mapa.test.radi = true;
      try {
        this.mapa.test.podaci = await jget('/api/mapa/skokovi' + (granica ? `?granica=${granica}` : ''));
        this.mapa.test.granica = granica;
        this.$nextTick(() => this.crtajSkokove());
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
      finally { this.mapa.test.radi = false; }
    },

    mapaTestZastareo() {
      // Slajder je pomeren posle učitavanja: histogram više ne opisuje ono što se vidi.
      if (!this.mapa.test.podaci) return false;
      const sada = this.mapaNaKrajuVremena() ? null : this.mapaTekuceKolo();
      return sada !== this.mapa.test.granica;
    },

    crtajSkokove(pokusaj = 0) {
      const d = this.mapa.test.podaci;
      if (!d) return;
      // x-show otkriva sekciju tek u sledećem frejmu, pa platno ume da ima visinu 0
      // baš u trenutku prvog crtanja; ECharts bi tada ostao prazan zauvek.
      const el = document.getElementById('mapa-skokovi');
      if (!el || !el.clientHeight || !el.clientWidth) {
        if (this.mapa.test.otvoren && pokusaj < 40) setTimeout(() => this.crtajSkokove(pokusaj + 1), 40);
        return;
      }
      crtaj('mapa-skokovi', {
        ...bazaOpcija(), grid: { left: 48, right: 18, top: 30, bottom: 44 },
        legend: { top: 2, textStyle: { color: BOJE.tekst, fontSize: 11 },
                  data: ['stvarna kola', 'slučajno (kontrola)'] },
        tooltip: { trigger: 'axis', backgroundColor: '#1c2330', borderColor: '#262d3a',
          textStyle: { color: '#e6edf3' },
          formatter: p => `skok oko ${Number(p[0].axisValue).toLocaleString('sr-RS')} ćelija<br>`
            + p.map(x => `${x.marker}${x.seriesName}: ${x.value}%`).join('<br>') },
        xAxis: { type: 'category', data: d.sredine, name: 'dužina skoka (ćelija)',
          nameLocation: 'middle', nameGap: 30, axisLabel: { fontSize: 9, interval: 3 },
          axisLine: { lineStyle: { color: BOJE.mreza } } },
        yAxis: { type: 'value', axisLabel: { formatter: '{value}%' },
          splitLine: { lineStyle: { color: BOJE.mreza } } },
        series: [
          { name: 'stvarna kola', type: 'bar', data: d.stvarno.udeli,
            itemStyle: { color: BOJE.accent, borderRadius: [3, 3, 0, 0] } },
          { name: 'slučajno (kontrola)', type: 'line', data: d.slucajno.udeli,
            symbol: 'circle', symbolSize: 6, smooth: true,
            lineStyle: { color: BOJE.vruc, width: 2 }, itemStyle: { color: BOJE.vruc } },
        ],
      });
    },

    mapaSkokoviRecenica() {
      const d = this.mapa.test.podaci;
      if (!d || !d.stvarno.broj) return '';
      const br = v => Math.round(v).toLocaleString('sr-RS');
      return `Prosečan skok je ${br(d.stvarno.prosek)} ćelija za stvarna kola i `
        + `${br(d.slucajno.prosek)} za kontrolni set (medijane ${br(d.stvarno.medijana)} i `
        + `${br(d.slucajno.medijana)}), na ${d.stvarno.broj.toLocaleString('sr-RS')} koraka. `
        + 'Dužina skoka je druga mera razlike dva uzastopna kola, pa je ovo isti test kao na '
        + 'strani „Različitost", samo u drugom obliku: dok se dve raspodele poklapaju, kola se '
        + 'po mapi pomeraju isto kao slučajan izbor.';
    },

    // ---------- test ravnomernosti po zonama (hi-kvadrat) ----------
    mapaZoneToggle() {
      this.mapa.zone.otvoren = !this.mapa.zone.otvoren;
      if (this.mapa.zone.otvoren && !this.mapa.zone.podaci) this.mapaUcitajZone();
      else if (this.mapa.zone.otvoren) this.$nextTick(() => this.crtajZone());
    },

    mapaZoneGranica() {
      // Bez učitanih tačaka (nema pločica) test ide za celu istoriju.
      if (!this.mapa.stvarno || this.mapaNaKrajuVremena()) return null;
      return this.mapaTekuceKolo();
    },

    async mapaUcitajZone() {
      const granica = this.mapaZoneGranica();
      const z = this.mapa.zone;
      z.radi = true;
      try {
        z.podaci = await jget(`/api/mapa/zone?strana=${z.strana}` + (granica ? `&granica=${granica}` : ''));
        z.granica = granica;
        this.$nextTick(() => { this.crtajZone(); this.mapaCrtajZoneNaMapi(); });
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
      finally { z.radi = false; }
    },

    mapaZoneStrana(g) {
      if (this.mapa.zone.strana === g) return;
      this.mapa.zone.strana = g;
      this.mapaUcitajZone();
    },

    mapaZonePrikaz(p) {
      this.mapa.zone.prikaz = p;
      this.$nextTick(() => { this.crtajZone(); this.mapaCrtajZoneNaMapi(); });
    },

    mapaZoneTest() {
      const d = this.mapa.zone.podaci;
      return d ? d[this.mapa.zone.prikaz] : null;
    },

    mapaZoneZastareo() {
      if (!this.mapa.zone.podaci) return false;
      return this.mapaZoneGranica() !== this.mapa.zone.granica;
    },

    crtajZone(pokusaj = 0) {
      const t = this.mapaZoneTest();
      if (!t) return;
      const el = document.getElementById('mapa-zone');
      if (!el || !el.clientHeight || !el.clientWidth) {
        if (this.mapa.zone.otvoren && pokusaj < 40) setTimeout(() => this.crtajZone(pokusaj + 1), 40);
        return;
      }
      const g = t.strana, ose = [...Array(g).keys()];
      const podaci = t.zone.map(z => ({ value: [z.kol, z.red, z.odstupanje], zona: z }));
      const br = v => Number(v).toLocaleString('sr-RS');
      crtaj('mapa-zone', {
        ...bazaOpcija(), grid: { left: 30, right: 14, top: 8, bottom: 70 },
        tooltip: { backgroundColor: '#1c2330', borderColor: '#262d3a', textStyle: { color: '#e6edf3' },
          formatter: p => {
            const z = p.data.zona;
            return `zona ${z.red + 1}. red, ${z.kol + 1}. kolona<br>`
              + `rangovi ${br(z.rang_od)} – ${br(z.rang_do)} (${br(z.kombinacija)} kombinacija)<br>`
              + `palo: <b>${z.posmatrano}</b> · očekivano ${this.grBroj(z.ocekivano, 1)}<br>`
              + `odstupanje ${z.odstupanje > 0 ? '+' : ''}${this.grBroj(z.odstupanje, 2)} σ`;
          } },
        xAxis: { type: 'category', data: ose, show: false },
        yAxis: { type: 'category', data: ose, inverse: true, show: false },
        visualMap: { min: -3, max: 3, calculable: true, orient: 'horizontal', left: 'center', bottom: 6,
          dimension: 2, precision: 1,
          inRange: { color: ['#4f8cff', '#161b22', '#ff6b4a'] }, textStyle: { color: BOJE.tekst },
          text: ['više od očekivanog', 'manje od očekivanog'] },
        series: [{ type: 'heatmap', data: podaci,
          itemStyle: { borderColor: '#0d1117', borderWidth: g > 8 ? 1 : 2 },
          emphasis: { itemStyle: { borderColor: '#e6edf3', borderWidth: 1 } } }],
      });
    },

    mapaCrtajZoneNaMapi() {
      if (!mapaL) return;
      if (mapaZoneL) { mapaL.removeLayer(mapaZoneL); mapaZoneL = null; }
      const t = this.mapaZoneTest();
      if (!this.mapa.zone.naMapi || !t || !this.mapa.info) return;
      if (!mapaL.getPane('zone')) {
        mapaL.createPane('zone');
        mapaL.getPane('zone').style.zIndex = 380;            // iznad pločica, ispod putanje i tačaka
        mapaL.getPane('zone').style.pointerEvents = 'none';  // klik ide na ćeliju ispod
      }
      const MAXZ = this.mapa.info.max_zoom, s = this.mapa.info.dimenzija / t.strana;
      const crtac = L.svg({ pane: 'zone' });
      mapaZoneL = L.layerGroup(t.zone.map(z => {
        const v = Math.max(-3, Math.min(3, z.odstupanje));
        return L.rectangle(L.latLngBounds(mapaL.unproject([z.kol * s, z.red * s], MAXZ),
                                          mapaL.unproject([(z.kol + 1) * s, (z.red + 1) * s], MAXZ)), {
          renderer: crtac, interactive: false, weight: 1, color: '#e6edf3', opacity: 0.35,
          fillColor: v >= 0 ? '#ff6b4a' : '#4f8cff', fillOpacity: 0.08 + 0.5 * Math.abs(v) / 3,
        });
      })).addTo(mapaL);
    },

    mapaZoneRecenica() {
      const t = this.mapaZoneTest();
      if (!t) return '';
      const br = v => Number(v).toLocaleString('sr-RS');
      const ko = this.mapa.zone.prikaz === 'stvarno' ? 'izvučena kola' : 'kontrolni slučajni set';
      if (!t.broj) return 'Nema kola za test.';
      if (!t.dovoljno_podataka) {
        return `Premalo podataka za ${br(t.broj_zona)} zona: u proseku ${this.grBroj(t.prosek_ocekivano, 1)} `
          + 'kola po zoni, a hi-kvadrat traži bar 5 u većini zona. Izaberi manje zona.';
      }
      const p = t.p, pTxt = p < 0.001 ? 'manje od 0,001' : this.grBroj(p, 3);
      const osnova = `Za ${ko} (${br(t.broj)}) hi-kvadrat je ${this.grBroj(t.chi2, 1)} uz ${t.df} stepeni slobode, p = ${pTxt}. `;
      if (p >= 0.05) {
        return osnova + 'Raspored po zonama se ne razlikuje od ravnomernog — upravo ono što daje ispravan bubanj. '
          + `Pojedinačne crvene i plave zone su očekivane: od ${t.broj_zona} zona, nekoliko uvek slučajno odstupi za oko ±2σ.`;
      }
      return osnova + 'To je ispod uobičajenog praga 0,05: raspored odstupa od ravnomernog više nego što se obično '
        + 'dešava slučajno. Jedan takav rezultat nije dokaz, jer i ispravan bubanj „padne" na ovom pragu u svakom '
        + 'dvadesetom testu. Proveri sa drugim brojem zona i uporedi sa kontrolom; ako odstupanje ostane, '
        + 'pogledaj koje zone su najjače obojene.';
    },

    mapaOtvoriKolo(kolo) {
      if (kolo == null) return;
      this.ist.granica = kolo;
      this.ist.broj = null;
      this.ist.detalj = null;
      this.idi('istorija');
    },

    // ---------- DASHBOARD ----------
    async ucitajDashboard() {
      this.loading = true;
      try {
        this.dash = await jget(`/api/dashboard?period=${this.period}`);
        this.brojKola = this.dash.broj_kola;
        this.ucitajSekvStanje();          // kartica koeficijenta; ne blokira dashboard
        const stat = await jget(`/api/statistika?period=${this.period}`);
        this.$nextTick(() => {
          const f = stat.frekvencija;
          crtaj('dash-freq', {
            ...bazaOpcija(),
            xAxis: { type: 'category', data: f.map(x => x.broj), axisLine: { lineStyle: { color: BOJE.mreza } }, axisLabel: { fontSize: 9 } },
            yAxis: { type: 'value', splitLine: { lineStyle: { color: BOJE.mreza } } },
            series: [{ type: 'bar', data: f.map(x => ({ value: x.frekvencija, itemStyle: { color: BOJE[x.kategorija], borderRadius: [3, 3, 0, 0] } })) }],
          });
        });
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
      this.loading = false;
    },

    // ---------- STATISTIKA ----------
    async ucitajStatistiku() {
      this.loading = true; this.hik = null;
      try {
        this.stat = await jget(`/api/statistika?period=${this.period}`);
        this.$nextTick(() => this.crtajStatistiku());
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
      this.loading = false;
    },

    crtajStatistiku() {
      const s = this.stat;
      const f = s.frekvencija;
      crtaj('st-freq', {
        ...bazaOpcija(), grid: { left: 44, right: 18, top: 16, bottom: 30 },
        xAxis: { type: 'category', data: f.map(x => x.broj), axisLine: { lineStyle: { color: BOJE.mreza } }, axisLabel: { fontSize: 9 } },
        yAxis: { type: 'value', splitLine: { lineStyle: { color: BOJE.mreza } } },
        series: [{ type: 'bar', data: f.map(x => ({ value: x.frekvencija, itemStyle: { color: BOJE[x.kategorija], borderRadius: [3, 3, 0, 0] } })) }],
      });

      // Histogram srednjih vrednosti
      const sv = s.srednje_vrednosti;
      const binN = 20, minv = Math.min(...sv), maxv = Math.max(...sv), sirina = (maxv - minv) / binN || 1;
      const binovi = new Array(binN).fill(0), labele = [];
      sv.forEach(v => { let i = Math.min(binN - 1, Math.floor((v - minv) / sirina)); binovi[i]++; });
      for (let i = 0; i < binN; i++) labele.push((minv + i * sirina).toFixed(1));
      crtaj('st-sv', {
        ...bazaOpcija(),
        xAxis: { type: 'category', data: labele, axisLine: { lineStyle: { color: BOJE.mreza } }, axisLabel: { fontSize: 9, interval: 3 } },
        yAxis: { type: 'value', splitLine: { lineStyle: { color: BOJE.mreza } } },
        series: [{ type: 'bar', data: binovi, itemStyle: { color: BOJE.accent, borderRadius: [3, 3, 0, 0] } }],
      });

      // Trend
      const ts = s.vremenska_serija;
      crtaj('st-trend', {
        ...bazaOpcija(),
        xAxis: { type: 'category', data: ts.kola, axisLine: { lineStyle: { color: BOJE.mreza } }, axisLabel: { fontSize: 9 } },
        yAxis: { type: 'value', splitLine: { lineStyle: { color: BOJE.mreza } } },
        dataZoom: [{ type: 'inside' }, { type: 'slider', height: 16, bottom: 6 }],
        series: [{ type: 'line', data: ts.vrednosti, smooth: true, symbol: 'none', lineStyle: { color: BOJE.svez, width: 1 }, areaStyle: { color: 'rgba(53,208,127,.08)' } }],
      });

      // Ritam
      const ritam = Object.entries(s.ritam).sort((a, b) => a[0] - b[0]);
      crtaj('st-ritam', {
        ...bazaOpcija(),
        xAxis: { type: 'category', data: ritam.map(r => r[0]), axisLine: { lineStyle: { color: BOJE.mreza } }, axisLabel: { fontSize: 8 } },
        yAxis: { type: 'value', splitLine: { lineStyle: { color: BOJE.mreza } } },
        series: [{ type: 'bar', data: ritam.map(r => r[1]), itemStyle: { color: '#8a5cff', borderRadius: [3, 3, 0, 0] } }],
      });

      // Uzastopni
      const uz = Object.entries(s.uzastopni).sort((a, b) => a[0] - b[0]);
      crtaj('st-uzastopni', {
        ...bazaOpcija(),
        xAxis: { type: 'category', data: uz.map(u => u[0]), axisLine: { lineStyle: { color: BOJE.mreza } } },
        yAxis: { type: 'value', splitLine: { lineStyle: { color: BOJE.mreza } } },
        series: [{ type: 'bar', data: uz.map(u => u[1]), itemStyle: { color: BOJE.hladan, borderRadius: [3, 3, 0, 0] } }],
      });

      // Dekade
      const dek = Object.entries(s.dekade);
      crtaj('st-dekade', {
        ...bazaOpcija(), tooltip: { trigger: 'item' },
        xAxis: { type: 'category', data: dek.map(d => d[0]), axisLine: { lineStyle: { color: BOJE.mreza } } },
        yAxis: { type: 'value', splitLine: { lineStyle: { color: BOJE.mreza } } },
        series: [{ type: 'bar', data: dek.map(d => d[1]), itemStyle: { color: BOJE.vruc, borderRadius: [3, 3, 0, 0] } }],
      });

      // Heatmap poziciona
      const pz = s.poziciona;
      const podaci = [];
      pz.vrednosti.forEach((red, bi) => red.forEach((v, pi) => podaci.push([pi, bi, v])));
      const maxv2 = Math.max(...podaci.map(d => d[2]));
      crtaj('st-heat', {
        backgroundColor: BOJE.pozadina, textStyle: { color: BOJE.tekst },
        tooltip: { position: 'top', formatter: p => `Broj ${pz.brojevi[p.data[1]]}, poz. ${pz.pozicije[p.data[0]]}: ${p.data[2]}` },
        grid: { left: 40, right: 20, top: 10, bottom: 50 },
        xAxis: { type: 'category', data: pz.pozicije, name: 'Pozicija', axisLine: { lineStyle: { color: BOJE.mreza } } },
        yAxis: { type: 'category', data: pz.brojevi, axisLabel: { fontSize: 8, interval: 1 }, axisLine: { lineStyle: { color: BOJE.mreza } } },
        visualMap: { min: 0, max: maxv2, calculable: true, orient: 'horizontal', left: 'center', bottom: 6,
          inRange: { color: ['#161b22', '#1e2b45', '#4f8cff', '#ff6b4a'] }, textStyle: { color: BOJE.tekst } },
        series: [{ type: 'heatmap', data: podaci }],
      });
    },

    async pokreniHiKvadrat() {
      try { this.hik = await jget('/api/hi-kvadrat'); } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
    },

    // ---------- RAZLIČITOST ----------
    async ucitajRazlicitost() {
      this.loading = true; this.razl.detaljPar = null;
      try {
        if (!this.dash) { try { this.dash = await jget('/api/dashboard?period=0'); } catch (e) {} }
        this.razl.podaci = await jget(`/api/razlicitost?period=${this.period}`);
        this.$nextTick(() => this.crtajRazlicitost());
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
      this.loading = false;
    },

    testTekst(t) {
      if (!t || t.p == null) return 'Premalo podataka za test (očekivana frekvencija < 5).';
      return t.p < 0.05
        ? `χ² = ${t.chi2}, df = ${t.df}, p = ${t.p} → odstupa od slučajnosti (proveriti podatke!).`
        : `χ² = ${t.chi2}, df = ${t.df}, p = ${t.p} → nerazlučivo od čiste slučajnosti.`;
    },

    crtajRazlicitost() {
      const d = this.razl.podaci;
      if (!d || !d.dovoljno_podataka) return;
      this.crtHistogram('razl-uzastopna', d.uzastopna.histogram);
      this.crtHistogram('razl-parovi', d.svi_parovi.histogram);
      this.crtScatter();
      this.crtHeat();
    },

    crtHistogram(id, h) {
      crtaj(id, {
        ...bazaOpcija(), grid: { left: 48, right: 18, top: 30, bottom: 34 },
        legend: { top: 2, textStyle: { color: BOJE.tekst, fontSize: 11 }, data: ['posmatrano', 'slučajnost (teorija)'] },
        tooltip: { trigger: 'axis', backgroundColor: '#1c2330', borderColor: '#262d3a', textStyle: { color: '#e6edf3' },
          formatter: p => `k = ${p[0].axisValue}<br>` + p.map(s => `${s.marker}${s.seriesName}: ${s.value}%`).join('<br>') },
        xAxis: { type: 'category', data: h.k, name: 'zajedničkih brojeva (k)', nameLocation: 'middle', nameGap: 24,
          axisLine: { lineStyle: { color: BOJE.mreza } } },
        yAxis: { type: 'value', axisLabel: { formatter: '{value}%' }, splitLine: { lineStyle: { color: BOJE.mreza } } },
        series: [
          { name: 'posmatrano', type: 'bar', data: h.posmatrano_udeo,
            itemStyle: { color: BOJE.accent, borderRadius: [3, 3, 0, 0] } },
          { name: 'slučajnost (teorija)', type: 'line', data: h.teorija_udeo, symbol: 'circle', symbolSize: 7,
            lineStyle: { color: BOJE.vruc, width: 2 }, itemStyle: { color: BOJE.vruc } },
        ],
      });
    },

    async promeniProfil() {
      try {
        const p = await jget(`/api/razlicitost/profil?period=${this.period}&tip=${this.razl.profilTip}`);
        this.razl.podaci.profil = p;
        this.$nextTick(() => this.crtScatter());
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
    },

    crtScatter() {
      const pf = this.razl.podaci.profil;
      crtaj('razl-scatter', {
        ...bazaOpcija(), grid: { left: 48, right: 18, top: 20, bottom: 40 },
        tooltip: { trigger: 'item', backgroundColor: '#1c2330', borderColor: '#262d3a', textStyle: { color: '#e6edf3' },
          formatter: p => p.seriesName === 'prosek po binu'
            ? `Δprofil ≈ ${p.data[0]}: prosek ${p.data[1]}` : `Δprofil ${p.data[0]}, preklapanje ${Math.round(p.data[1])}` },
        xAxis: { type: 'value', name: pf.profili[pf.tip], nameLocation: 'middle', nameGap: 26,
          axisLine: { lineStyle: { color: BOJE.mreza } }, splitLine: { show: false } },
        yAxis: { type: 'value', name: 'zajedničkih', min: -0.5, max: 7.5,
          splitLine: { lineStyle: { color: BOJE.mreza } } },
        series: [
          { name: 'parovi', type: 'scatter', data: pf.tacke, symbolSize: 3,
            itemStyle: { color: 'rgba(79,140,255,.35)' } },
          { name: 'prosek po binu', type: 'line', data: pf.linija_proseka, symbol: 'circle', symbolSize: 5,
            lineStyle: { color: BOJE.vruc, width: 2 }, itemStyle: { color: BOJE.vruc },
            markLine: { silent: true, symbol: 'none', lineStyle: { color: BOJE.svez, type: 'dashed' },
              data: [{ yAxis: pf.referenca, label: { formatter: 'μ = ' + pf.referenca, color: BOJE.svez, position: 'insideEndTop' } }] } },
        ],
      });
    },

    crtHeat() {
      const ko = this.razl.podaci.ko_okurencija;
      const N = ko.matrica_z.length - 1;
      const podaci = [];
      let apsmax = 0.001;
      for (let a = 1; a <= N; a++) for (let b = 1; b <= N; b++) {
        if (a === b) continue;
        const z = ko.matrica_z[a][b];
        podaci.push([b - 1, a - 1, z]);
        apsmax = Math.max(apsmax, Math.abs(z));
      }
      const brojevi = Array.from({ length: N }, (_, i) => i + 1);
      crtaj('razl-heat', {
        backgroundColor: BOJE.pozadina, textStyle: { color: BOJE.tekst },
        tooltip: { position: 'top', formatter: p => `Par ${p.data[1] + 1} & ${p.data[0] + 1}<br>z-skor: ${p.data[2]}<br><small>klik za detalje</small>` },
        grid: { left: 34, right: 20, top: 10, bottom: 60 },
        xAxis: { type: 'category', data: brojevi, axisLabel: { fontSize: 7, interval: 1 }, axisLine: { lineStyle: { color: BOJE.mreza } } },
        yAxis: { type: 'category', data: brojevi, axisLabel: { fontSize: 7, interval: 1 }, axisLine: { lineStyle: { color: BOJE.mreza } } },
        visualMap: { min: -apsmax, max: apsmax, calculable: true, orient: 'horizontal', left: 'center', bottom: 8,
          inRange: { color: ['#4f8cff', '#161b22', '#ff6b4a'] }, textStyle: { color: BOJE.tekst },
          text: ['češće (crveno)', 'ređe (plavo)'] },
        series: [{ type: 'heatmap', data: podaci, progressive: 2000,
          emphasis: { itemStyle: { borderColor: '#e6edf3', borderWidth: 1 } } }],
      });
      const el = document.getElementById('razl-heat');
      const g = echarts.getInstanceByDom(el);
      if (g) { g.off('click'); g.on('click', p => this.klikCelija(p.data[1] + 1, p.data[0] + 1)); }
    },

    async klikCelija(a, b) {
      try { this.razl.detaljPar = await jget(`/api/razlicitost/par?a=${a}&b=${b}&period=${this.period}`); }
      catch (e) { this.toast('Greška: ' + e.message, 'err'); }
    },

    // ---------- RANGIRANJE ----------
    async ucitajRang() {
      try {
        const d = await jget(`/api/rangiranje?metoda=${this.metoda}`);
        this.rang = d.rang;
        this.$nextTick(() => {
          const r = [...this.rang].sort((a, b) => a.broj - b.broj);
          crtaj('rang-chart', {
            ...bazaOpcija(),
            tooltip: { trigger: 'axis', backgroundColor: '#1c2330', borderColor: '#262d3a', textStyle: { color: '#e6edf3' } },
            xAxis: { type: 'category', data: r.map(x => x.broj), axisLine: { lineStyle: { color: BOJE.mreza } }, axisLabel: { fontSize: 9 } },
            yAxis: { type: 'value', splitLine: { lineStyle: { color: BOJE.mreza } } },
            series: [{ type: 'bar', data: r.map(x => x.skor), itemStyle: { color: BOJE.accent, borderRadius: [3, 3, 0, 0] } }],
          });
        });
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
    },

    // ---------- GENERATOR ----------
    // Filteri se grade na JEDNOM mestu, pa tab Generator i tiket na tabu Sekvencijalni
    // ne mogu da se raziđu — isti dict ide na oba endpointa.
    genFilteri() {
      const filteri = {
        min_sv: this.gen.min_sv, max_sv: this.gen.max_sv,
        strategija_svezine: this.gen.strategija, primeni_pristrasnost: this.gen.pristrasnost,
        filtriraj_unikate: this.gen.unikati,
      };
      if (this.gen.f_parni) filteri.parni = this.gen.parni;
      if (this.gen.f_vruci) filteri.vruci = this.gen.vruci;
      if (this.gen.f_hladni) filteri.hladni = this.gen.hladni;
      if (this.gen.f_uzastopni) filteri.uzastopni = this.gen.uzastopni;
      if (this.gen.f_dekada) filteri.dekada_max = this.gen.dekada_max;
      if (this.gen.diverzitet) { filteri.diverzitet = true; filteri.max_slicnost = this.gen.max_slicnost; }
      return filteri;
    },

    // Server racuna tiket u /api/sekv/stanje sa podrazumevanim filterima i kesira ga.
    // Trazi se ponovo samo ako je korisnik nesto stvarno promenio.
    genFilteriPodrazumevani() {
      const f = this.genFilteri();
      return f.min_sv === 1 && f.max_sv === 39 && f.strategija_svezine === 'favorizuj'
        && f.primeni_pristrasnost === true && f.filtriraj_unikate === false
        && f.parni === undefined && f.vruci === undefined && f.hladni === undefined
        && f.uzastopni === undefined && f.dekada_max === undefined && !f.diverzitet;
    },

    async generisi() {
      this.gen.radi = true; this.gen.rezultati = []; this.gen.razlicitost = null;
      try {
        const filteri = this.genFilteri();

        let bazen = null;
        if (this.gen.koristiBazen && this.gen.bazenText.trim()) {
          bazen = this.gen.bazenText.split(',').map(x => parseInt(x.trim())).filter(x => !isNaN(x));
        }
        const granica = this.gen.granica || null;
        const d = await jsend('/api/generator', 'POST', { period: this.period, bazen, filteri, granica });
        this.gen.rezultati = d.kombinacije;
        this.gen.razlicitost = d.razlicitost;
        const doKola = d.granica ? ` · analiza do ${this.formatKolo(d.granica)} (${d.broj_kola} kola)` : '';
        this.gen.rezime = `Validnih: ${d.ukupno_validnih} · posle diverziteta: ${d.posle_diverziteta} · prikazano ${d.kombinacije.length}${doKola}`;
        if (!d.kombinacije.length) this.toast('Nijedna kombinacija ne zadovoljava filtere.', 'warn');
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
      this.gen.radi = false;
    },

    bazenUGenerator(bazen) {
      this.gen.koristiBazen = true;
      this.gen.bazenText = bazen.join(', ');
      this.idi('generator');
      this.toast('Bazen prebačen u Generator.', 'ok');
    },

    // Vremeplov → Generator: generiši sa znanjem samo do granice (Faza 5)
    generisiDoKola() {
      this.gen.granica = this.ist.granica;
      this.idi('generator');
      this.toast(`Generator će analizirati samo do kola ${this.formatKolo(this.ist.granica)}.`, 'ok');
    },

    // BrojDetalj → skok na drugi tab sa istaknutim brojem (Faza 5)
    skociNaBroj(broj, tab) {
      this.idi(tab);
      // istakni stubić broja u grafikonu ciljnog taba (indeks = broj - 1, brojevi 1..39)
      this.$nextTick(() => setTimeout(() => {
        const id = tab === 'statistika' ? 'st-freq' : 'rang-chart';
        const g = window.echarts && echarts.getInstanceByDom(document.getElementById(id));
        if (g) {
          g.dispatchAction({ type: 'highlight', seriesIndex: 0, dataIndex: broj - 1 });
          g.dispatchAction({ type: 'showTip', seriesIndex: 0, dataIndex: broj - 1 });
        }
      }, 350));
      this.toast(`Broj ${broj} istaknut u tabu.`, 'ok');
    },

    // „+ tiket" sa drugih strana: upis u dnevnik za sledeće kolo, uz izvor.
    async dodajTiketIz(brojevi, izvor = 'rucno') {
      try {
        const d = await jsend('/api/odigrano', 'POST', { brojevi, izvor, loto_plus: this.odig.lotoPlus });
        const plus = this.odig.lotoPlus ? ' (uz Loto plus)' : '';
        this.toast(d.dodato ? `Upisano u Moje tikete za kolo ${this.formatKolo(d.kolo)}${plus}.` : 'Već je upisana za to kolo.', d.dodato ? 'ok' : 'warn');
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
    },

    // ---------- GRADITELJ ----------
    ucitajGraditelj() { if (!this.gr.ucitano) this.grSklopi(); else this.$nextTick(() => this.crtajGraditelj()); },

    grPravila() {
      const f = this.gr.f, p = this.gr.p, out = {};
      if (f.dekada) out.dekada_max = p.dekada_max;
      if (f.uzastopni) out.uzastopni_max = p.uzastopni_max;
      if (f.zbir) { out.zbir_min = p.zbir_min; out.zbir_max = p.zbir_max; }
      if (f.parni) { out.parni_min = p.parni_min; out.parni_max = p.parni_max; }
      if (f.istorija) out.istorija_max = p.istorija_max;
      return out;
    },

    async grSklopi() {
      this.gr.radi = true;
      try {
        this.gr.podaci = await jsend('/api/graditelj/sklopi', 'POST', {
          w: this.gr.w, bazen: this.gr.bazen, tezine: [this.gr.a, this.gr.b, this.gr.c], pravila: this.grPravila() });
        this.gr.ucitano = true;
        this.$nextTick(() => this.crtajGraditelj());
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
      this.gr.radi = false;
    },

    grPodrazumevano() {
      const d = this.gr.podaci && this.gr.podaci.podrazumevano;
      if (!d) return;
      Object.assign(this.gr, { w: d.w, bazen: d.bazen, a: d.tezine[0], b: d.tezine[1], c: d.tezine[2] });
      Object.assign(this.gr.f, { dekada: 'dekada_max' in d.pravila, uzastopni: 'uzastopni_max' in d.pravila,
                                 zbir: false, parni: false, istorija: 'istorija_max' in d.pravila });
      if ('dekada_max' in d.pravila) this.gr.p.dekada_max = d.pravila.dekada_max;
      if ('uzastopni_max' in d.pravila) this.gr.p.uzastopni_max = d.pravila.uzastopni_max;
      if ('istorija_max' in d.pravila) this.gr.p.istorija_max = d.pravila.istorija_max;
      this.grSklopi();
    },

    // Da li se podešavanja razlikuju od zaključanih (§2.5) — samo ta ulaze u bektest.
    grIzmenjeno() {
      const d = this.gr.podaci && this.gr.podaci.podrazumevano;
      if (!d) return false;
      return JSON.stringify([this.gr.w, this.gr.bazen, this.gr.a, this.gr.b, this.gr.c, this.grPravila()])
        !== JSON.stringify([d.w, d.bazen, ...d.tezine, d.pravila]);
    },

    grBroj(v, dec) { return v == null ? '—' : Number(v).toLocaleString('sr-RS', { minimumFractionDigits: dec, maximumFractionDigits: dec }); },

    crtajGraditelj() {
      const d = this.gr.podaci;
      if (!d) return;
      // Potencijal: 39 stubova sortiranih po z, bazen istaknut; ±2σ kao referentne linije.
      const pot = d.potencijal.brojevi.slice().sort((x, y) => y.z - x.z);
      crtaj('gr-pot', {
        ...bazaOpcija(),
        grid: { left: 44, right: 18, top: 20, bottom: 40 },
        tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' }, backgroundColor: '#1c2330', borderColor: '#262d3a',
                   textStyle: { color: '#e6edf3' },
                   formatter: ps => { const x = pot[ps[0].dataIndex];
                     return `broj ${x.broj}${x.u_bazenu ? ' · u bazenu' : ''}<br>izašao ${x.pojava}× u ${d.w} kola `
                       + `(očekivano ${this.grBroj(d.potencijal.ocekivano, 1)})<br>z = ${this.grBroj(x.z, 2)}`; } },
        xAxis: { type: 'category', data: pot.map(x => x.broj), name: 'broj (sortirano po potencijalu)',
                 nameLocation: 'middle', nameGap: 26, axisLabel: { fontSize: 9, interval: 0 },
                 axisLine: { lineStyle: { color: BOJE.mreza } } },
        yAxis: { type: 'value', name: 'z', splitLine: { lineStyle: { color: BOJE.mreza } } },
        series: [{
          type: 'bar', barCategoryGap: '25%',
          data: pot.map(x => ({ value: x.z, itemStyle: { color: x.u_bazenu ? BOJE.accent : BOJE.neutralan,
                                                         borderRadius: x.z >= 0 ? [3, 3, 0, 0] : [0, 0, 3, 3] } })),
          markLine: { silent: true, symbol: 'none', label: { color: BOJE.tekst, fontSize: 10, formatter: p => p.value > 0 ? '+2σ' : '−2σ' },
                      lineStyle: { color: BOJE.tekst, type: 'dashed', width: 1 }, data: [{ yAxis: 2 }, { yAxis: -2 }] },
        }],
      });

      // Lift parova u bazenu: dvobojna skala oko 1 (isti stil kao Ko-okurencija na strani Različitost).
      const brojevi = d.bazen.map(x => x.broj);
      const podaci = [];
      let odst = 0;
      d.lift.forEach((red, i) => red.forEach((v, j) => {
        if (v == null) return;
        podaci.push([j, i, Number(v.toFixed(3))]);
        odst = Math.max(odst, Math.abs(v - 1));
      }));
      odst = Math.max(odst, 0.05);
      crtaj('gr-lift', {
        backgroundColor: BOJE.pozadina, textStyle: { color: BOJE.tekst },
        tooltip: { position: 'top', backgroundColor: '#1c2330', borderColor: '#262d3a', textStyle: { color: '#e6edf3' },
                   formatter: p => `par ${brojevi[p.data[1]]} – ${brojevi[p.data[0]]}<br>lift ${this.grBroj(p.data[2], 2)}` },
        grid: { left: 34, right: 12, top: 8, bottom: 70 },
        xAxis: { type: 'category', data: brojevi, axisLabel: { fontSize: 9, interval: 0 }, axisLine: { lineStyle: { color: BOJE.mreza } } },
        yAxis: { type: 'category', data: brojevi, axisLabel: { fontSize: 9, interval: 0 }, axisLine: { lineStyle: { color: BOJE.mreza } } },
        visualMap: { min: 1 - odst, max: 1 + odst, calculable: true, orient: 'horizontal', left: 'center', bottom: 6,
                     inRange: { color: ['#4f8cff', '#161b22', '#ff6b4a'] }, textStyle: { color: BOJE.tekst },
                     text: ['češće', 'ređe'], formatter: v => this.grBroj(v, 2) },
        series: [{ type: 'heatmap', data: podaci, emphasis: { itemStyle: { borderColor: '#e6edf3', borderWidth: 1 } } }],
      });
    },

    // ---------- PROGNOZA ----------
    async ucitajPrognozu() {
      try {
        if (!this.dash) { try { this.dash = await jget('/api/dashboard?period=0'); } catch (e) {} }
        const d = await jget(`/api/prognoza/predlozi?period=${this.period}`);
        this.prog.ciljnoKolo = d.ciljno_kolo;
        this.prog.predlozi = d.predlozi;
        await this.progUcitajRezultate();
        await this.progUcitajIstoriju();
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
    },

    progNaziv(metod) {
      const p = this.prog.predlozi.find(x => x.metod === metod);
      return p ? p.naziv : metod;
    },

    async progPreracunaj() {
      try {
        const d = await jsend(`/api/prognoza/preracunaj?period=${this.period}`, 'POST');
        this.prog.ciljnoKolo = d.ciljno_kolo;
        this.prog.predlozi = d.predlozi;
        this.toast('Predlozi preračunati (ocenjeni ostaju zaključani).', 'ok');
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
    },

    async progRetro() {
      if (!confirm('Retro-bektest briše postojeće retro rezultate i računa iznova nad celom istorijom.\nNastaviti?')) return;
      this.prog.radi = true;
      try {
        const d = await jsend('/api/prognoza/retro', 'POST');
        this.toast(`Retro-bektest gotov: ${d.kola_ocenjeno} kola, ${d.redova} prognoza za ${d.trajanje_s}s.`, 'ok');
        this.prog.izvor = 'retro';
        await this.progUcitajRezultate();
        await this.progUcitajIstoriju();
        // retro računa i kombinacijske — osveži i taj tab ako je učitan
        this.progK.izvor = 'retro';
        if (this.progK.ucitano) {
          await this.progKUcitajRezultate();
          await this.progKUcitajHistogram();
          await this.progKUcitajIstoriju();
        }
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
      this.prog.radi = false;
    },

    async progUcitajRezultate() {
      try {
        const d = await jget(`/api/prognoza/rezultati?izvor=${this.prog.izvor}`);
        this.prog.statistika = d.statistika.metode;
        this.prog.prag = Math.round(d.statistika.prag * 10000) / 10000;
        this.prog.brojMetoda = d.statistika.broj_metoda;
        this.$nextTick(() => this.progCrtaj(d.grafikon));
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
    },

    progCrtaj(g) {
      const bojeMetoda = {
        hot: '#ff6b4a', cold: '#4f8cff', bayes: '#8a5cff', hybrid: '#35d07f',
        rhythm: '#f2b955', fresh: '#ff5c9d', random: '#9aa7b5',
      };
      const x = Array.from({ length: g.n_max }, (_, i) => i + 1);
      const serije = [
        // pojas pouzdanosti (stack trik: donja transparentna + razlika osenčena)
        { name: 'pojas-donja', type: 'line', data: g.pojas_donja, stack: 'pojas', symbol: 'none',
          lineStyle: { opacity: 0 }, silent: true, tooltip: { show: false }, showInLegend: false },
        { name: 'pojas 95%', type: 'line', data: g.pojas_gornja.map((v, i) => Math.round((v - g.pojas_donja[i]) * 100) / 100),
          stack: 'pojas', symbol: 'none', lineStyle: { opacity: 0 },
          areaStyle: { color: 'rgba(154,167,181,.10)' }, silent: true, tooltip: { show: false } },
        // baseline
        { name: 'slučajnost 17,95%', type: 'line', symbol: 'none',
          data: x.map(() => g.baseline), lineStyle: { color: '#9aa7b5', type: 'dashed', width: 1.5 } },
      ];
      for (const [metod, podaci] of Object.entries(g.serije)) {
        if (!podaci.length) continue;
        serije.push({
          name: g.nazivi[metod], type: 'line', data: podaci, symbol: 'none', smooth: false,
          lineStyle: { color: bojeMetoda[metod] || '#4f8cff', width: metod === 'random' ? 1.5 : 2,
                       type: metod === 'random' ? 'dotted' : 'solid' },
        });
      }
      crtaj('prog-chart', {
        ...bazaOpcija(),
        grid: { left: 44, right: 18, top: 46, bottom: 34 },
        legend: { top: 4, textStyle: { color: '#9aa7b5', fontSize: 11 },
                  data: serije.filter(s => !s.silent).map(s => s.name) },
        xAxis: { type: 'category', data: x, name: 'ocenjeno kola',
                 axisLine: { lineStyle: { color: BOJE.mreza } }, axisLabel: { fontSize: 9 } },
        yAxis: { type: 'value', axisLabel: { formatter: '{value}%' }, max: 60,
                 splitLine: { lineStyle: { color: BOJE.mreza } } },
        series: serije,
      });
    },

    async progUcitajIstoriju() {
      try {
        this.prog.istorija = await jget(`/api/prognoza/istorija?izvor=${this.prog.izvor}&metod=${this.prog.filterMetod}&limit=50`);
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
    },

    // ---------- PROGNOZA / KOMBINACIJA ----------
    // ---- Sekvencijalni prediktor (PLAN_SEKVENCIJALNI §5) ----
    // Kartica na Dashboardu i panel u Prognozi gledaju isto stanje; panel dodatno
    // uzima seriju kroz vreme. Nijedan broj se ovde ne racuna — sve stize gotovo.

    async ucitajSekvStanje() {
      try { this.sekv.stanje = await jget('/api/sekv/stanje'); }
      catch (e) { this.sekv.stanje = null; }
    },

    async ucitajSekvPanel() {
      try {
        this.sekv.stanje = await jget('/api/sekv/stanje');
        if (!this.sekv.stanje.n) return;
        await this.ucitajSekvTiket();
        this.sekv.istorija = await jget('/api/sekv/istorija');
        this.sekv.ucitano = true;
        this.$nextTick(() => this.crtajSekv());
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
    },

    // Tiket sa filterima koje je korisnik podesio na tabu Generator. Kad su filteri
    // podrazumevani, vec ga je vratio /api/sekv/stanje — nema drugog poziva.
    async ucitajSekvTiket() {
      if (this.genFilteriPodrazumevani()) { this.sekv.tiket = null; this.sekv.tiketFilteri = false; return; }
      try {
        const d = await jsend('/api/sekv/tiket', 'POST', { period: this.period, filteri: this.genFilteri() });
        this.sekv.tiket = d.tiket;
        this.sekv.tiketFilteri = true;
      } catch (e) { this.sekv.tiket = null; this.sekv.tiketFilteri = false; }
    },

    async sekvRekonstruisi() {
      this.sekv.radi = true;
      try {
        const r = await jsend('/api/sekv/rekonstruisi', 'POST');
        this.toast(`Prošao kroz ${r.kola} kola za ${r.trajanje_s}s — K = ${this.sekvBroj(r.k)}`, 'ok');
        await this.ucitajSekvPanel();
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
      this.sekv.radi = false;
    },

    // Zajednicki format: koeficijent se cita na sestoj decimali, sa decimalnim zarezom
    // kao i ostatak UI-ja. Bez toliko decimala pojas (±0,0001) se ne bi ni video.
    sekvBroj(v) { return v == null ? '—' : Number(v).toFixed(6).replace('.', ','); },
    sekvProcenat(v) { return v == null ? '—' : (100 * v).toFixed(1).replace('.', ',') + '%'; },

    sekvUPojasu() {
      const s = this.sekv.stanje;
      if (!s || !s.n) return true;
      return s.k >= s.pojas_donja && s.k <= s.pojas_gornja;
    },

    // ---- Ravnoca raspodele (PLAN_KORAK_IZBORA 2.3, 4.1) ----
    // Verovatnoce se citaju na cetvrtoj decimali, zazor na petoj — ispod toga se
    // razlika 7. i 8. kandidata ne bi ni videla. Nista se ovde ne racuna: raspon,
    // zazor i njihovi udeli stizu gotovi iz API-ja, zajedno sa pragom.

    sekvP(v, d = 4) { return v == null ? '—' : Number(v).toFixed(d).replace('.', ','); },

    sekvUdeo(v, d = 1) {
      return v == null ? '—' : (100 * v).toFixed(d).replace('.', ',') + '%';
    },

    // Recenica o ravnoci. Stoji IZNAD predloga i uvek se prikazuje (4.2) — predlog
    // bez nje izgleda kao odluka, a jeste izbor iz gotovo ravne raspodele.
    sekvRavnocaTekst(r) {
      if (!r) return 'Mera ravnoće nije zapisana za ovo kolo — pokreni ponovni prolaz.';
      if (r.bez_preferencije) {
        return 'Model nema značajnu preferenciju. Predlog je praktično nasumičan izbor iz gotovo ravne raspodele.';
      }
      return 'Raspon je iznad praga od ' + this.sekvUdeo(r.prag_raspona)
        + ', koliko čist šum daje u najviše 5% koraka. To je izuzetak, ne dobra vest: '
        + 'prvo proveriti curenje budućnosti i ponoviti merenje na sintetici.';
    },

    sekvRecenica() {
      const s = this.sekv.stanje;
      if (!s || !s.n) return '';
      if (s.k > s.pojas_gornja) return 'Model gubi više nego uniformni model. To je znak preučavanja — proveriti pre bilo kakvog zaključka.';
      if (s.k < s.pojas_donja) return 'Model gubi manje nego što bi na slučajnim podacima. Prvo proveriti curenje budućnosti, tek onda tražiti signal.';
      return 'Sistem uči iz svakog kola. Do sada nije naučio ništa što slučajnost ne zna.';
    },

    sekvRecenicaPredloga() {
      const s = this.sekv.stanje;
      if (!s || !s.n) return '';
      if (!this.sekvUPojasu()) return 'koeficijent je izašao iz pojasa — pre svega ostalog proveriti podatke.';
      return 'ovaj predlog ima istu šansu kao bilo koja druga kombinacija.';
    },

    // ---- Dva izlaza (PLAN_KORAK_IZBORA 2.1) ----
    // Tiket sa korisnickim filterima ima prednost nad podrazumevanim iz /stanje.

    sekvTiket() {
      if (this.sekv.tiketFilteri) return this.sekv.tiket;
      return this.sekv.stanje ? this.sekv.stanje.tiket : null;
    },

    // Osobine CELE kombinacije — one koje marginalne verovatnoce ne vide.
    sekvOsobine(o) {
      if (!o) return '';
      return `par/nepar ${o.parni}/${7 - o.parni}  ·  zbir ${o.zbir}  ·  `
        + `uzastopnih ${o.uzastopni}  ·  raspon ${o.raspon}  ·  dekada ${o.dekade}`;
    },

    // ---- „Zasto predlog izgleda neobicno" (PLAN_KORAK_IZBORA 4.3) ----
    // Svi brojevi u tekstu se IZVODE: parnost i uzastopni iz samog predloga, velicine
    // klasa iz kombinatorike na serveru. Nijedan nije upisan u sablon.

    sekvKlasa() {
      const p = this.sekv.stanje && this.sekv.stanje.predlog_izlaz;
      return p ? p.klasa : null;
    },

    sekvOsobinaPredloga(ime) {
      const p = this.sekv.stanje && this.sekv.stanje.predlog_izlaz;
      return p && p.osobine ? p.osobine[ime] : '—';
    },

    // Grupise cifre tackom, kao ostatak UI-ja: 15380937 -> 15.380.937
    sekvBrojSaTackom(v) {
      return v == null ? '—' : Number(v).toLocaleString('sr-RS').replace(/ /g, '.');
    },

    // Srpska promena uz broj: 1 paran, 2-4 parna, 0 i 5+ parnih. Bez ovoga bi tekst
    // koji se izvodi iz podataka glasio „1 neparnih".
    sekvMnozina(n, oblici) {
      const d = n % 10, dd = n % 100;
      if (d === 1 && dd !== 11) return `${n} ${oblici[0]}`;
      if (d >= 2 && d <= 4 && (dd < 12 || dd > 14)) return `${n} ${oblici[1]}`;
      return `${n} ${oblici[2]}`;
    },

    sekvUzastopniTekst(n) {
      return n === 0 ? 'nijedan par uzastopnih brojeva'
                     : this.sekvMnozina(n, ['uzastopni par', 'uzastopna para', 'uzastopnih parova']);
    },

    sekvZastoTekst() {
      const p = this.sekv.stanje && this.sekv.stanje.predlog_izlaz;
      if (!p || !p.osobine) return '';
      const o = p.osobine;
      const parni = this.sekvMnozina(o.parni, ['paran', 'parna', 'parnih']);
      const neparni = this.sekvMnozina(7 - o.parni, ['neparan', 'neparna', 'neparnih']);
      return `Trenutni predlog ima ${parni} i ${neparni}, ${this.sekvUzastopniTekst(o.uzastopni)}, `
        + `zbir ${o.zbir} i raspon ${o.raspon}.`;
    },

    sekvSansaTekst() {
      const k = this.sekvKlasa();
      if (!k) return '';
      return 'Takve kombinacije su ređe kao klasa, ali svaka pojedinačna ima istu šansu kao '
        + 'bilo koja druga: 1 prema ' + this.sekvBrojSaTackom(k.ukupno) + '. '
        + 'Redak je oblik, ne kombinacija.';
    },

    // ---- Ravnoca kroz vreme (Faza 4) ----
    sekvRavnocaSazetakTekst() {
      const s = this.sekv.istorija && this.sekv.istorija.ravnoca_sazetak;
      if (!s) return 'Mera ravnoće nije zapisana ni za jedno kolo — pokreni ponovni prolaz.';
      return `Kroz ${s.n} ocenjenih kola medijana raspona je ${this.sekvUdeo(s.medijana, 2)}, `
        + `najveći ${this.sekvUdeo(s.najveci, 2)}, a prag šuma je ${this.sekvUdeo(s.prag_raspona, 2)}. `
        + `Iznad praga je ${s.preko_praga} kola (${this.sekvUdeo(s.preko_praga_udeo, 1)}) — `
        + `otprilike onoliko koliko čist šum i daje. Raspodela je ravna kroz celu istoriju, ne samo sada.`;
    },

    sekvPodesiFiltere() {
      const bazen = this.sekv.stanje && this.sekv.stanje.bazen;
      if (bazen) this.bazenUGenerator(bazen);
      else this.idi('generator');
    },

    // Redosled u tabeli: uniformni prvi (referenca), pa ostali po tezini opadajuce.
    sekvPoredak() {
      const k = this.sekv.stanje && this.sekv.stanje.poslednji_korak;
      if (!k) return [];
      const ostali = Object.keys(k.tezine_posle).filter(e => e !== 'uniformni');
      ostali.sort((a, b) => k.tezine_posle[b] - k.tezine_posle[a]);
      return ['uniformni', ...ostali];
    },

    sekvVrhTezina(tezine, n) {
      if (!tezine) return [];
      return Object.keys(tezine).sort((a, b) => tezine[b] - tezine[a]).slice(0, n);
    },

    sekvGubitak(e) {
      const k = this.sekv.stanje && this.sekv.stanje.poslednji_korak;
      const v = k && k.gubitak_eksperta[e];
      return v == null ? '—' : Number(v).toFixed(3).replace('.', ',');
    },
    sekvRazlikaGubitka(e) {
      const k = this.sekv.stanje && this.sekv.stanje.poslednji_korak;
      if (!k || k.gubitak_eksperta[e] == null) return 0;
      return k.gubitak_eksperta[e] - k.gubitak_eksperta['uniformni'];
    },
    sekvRazlikaGubitkaTekst(e) {
      const d = this.sekvRazlikaGubitka(e);
      if (e === 'uniformni') return '—';
      return (d > 0 ? '+' : '') + d.toFixed(3).replace('.', ',');
    },

    // Prvih stotinak kola ima ogroman pojas (σ opada kao 1/T), pa bi razmera po
    // celom nizu spljostila sve ostalo u pravu liniju. Granice se zato racunaju
    // po repu; rani deo linije izlazi van okvira, a hint ispod naslova to kaze.
    sekvOpseg(nizovi, preskok) {
      const v = [];
      for (const niz of nizovi) for (let i = preskok; i < niz.length; i++) if (niz[i] != null) v.push(niz[i]);
      if (!v.length) return {};
      const lo = Math.min(...v), hi = Math.max(...v), pad = Math.max((hi - lo) * 0.25, 1e-6);
      return { min: lo - pad, max: hi + pad };
    },

    crtajSekv() {
      const h = this.sekv.istorija;
      if (!h || !h.n) return;
      const x = h.kola.map(k => this.formatKolo(k));
      const preskok = Math.min(Math.max(30, Math.floor(h.n * 0.1)), h.n - 1);

      // K kroz vreme: pojas se crta stackovanjem dve nevidljive linije, isti trik
      // kao na tabu Prognoza, pa oba grafika izgledaju isto.
      crtaj('sekv-k', {
        ...bazaOpcija(),
        legend: { top: 4, textStyle: { color: BOJE.tekst, fontSize: 11 }, data: ['K mešavine', 'očekivano pod slučajnošću'] },
        grid: { left: 66, right: 18, top: 40, bottom: 46 },
        xAxis: { type: 'category', data: x, name: 'kolo', nameLocation: 'middle', nameGap: 28,
                 axisLine: { lineStyle: { color: BOJE.mreza } }, axisLabel: { fontSize: 9 } },
        yAxis: { type: 'value', ...this.sekvOpseg([h.k, h.pojas_donja, h.pojas_gornja], preskok),
                 splitLine: { lineStyle: { color: BOJE.mreza } },
                 axisLabel: { formatter: v => Number(v).toFixed(4) } },
        series: [
          { name: 'pojas-donja', type: 'line', data: h.pojas_donja, stack: 'pojas', symbol: 'none',
            lineStyle: { opacity: 0 }, silent: true, tooltip: { show: false } },
          { name: 'pojas ±2σ', type: 'line', data: h.pojas_gornja.map((v, i) => v - h.pojas_donja[i]),
            stack: 'pojas', symbol: 'none', lineStyle: { opacity: 0 },
            areaStyle: { color: 'rgba(154,167,181,.10)' }, silent: true, tooltip: { show: false } },
          { name: 'očekivano pod slučajnošću', type: 'line', data: h.ocekivano, symbol: 'none',
            lineStyle: { color: BOJE.tekst, type: 'dashed', width: 1.5 } },
          { name: 'K mešavine', type: 'line', data: h.k, symbol: 'none',
            lineStyle: { color: BOJE.accent, width: 2 } },
        ],
      });

      // Ravnoca kroz vreme: prag je vodoravna linija, pa se odmah vidi da krivulja
      // gotovo ceo vek stoji ispod njega. Y-osa krece od nule — udeo baseline-a je
      // velicina koja ima apsolutnu nulu, za razliku od K.
      if (h.ravnoca_sazetak) {
        const prag = h.prag_raspona;
        crtaj('sekv-ravnoca', {
          ...bazaOpcija(),
          legend: { top: 4, textStyle: { color: BOJE.tekst, fontSize: 11 },
                    data: ['raspon verovatnoća', 'prag šuma'] },
          grid: { left: 58, right: 18, top: 40, bottom: 46 },
          xAxis: { type: 'category', data: x, name: 'kolo', nameLocation: 'middle', nameGap: 28,
                   axisLine: { lineStyle: { color: BOJE.mreza } }, axisLabel: { fontSize: 9 } },
          yAxis: { type: 'value', min: 0, splitLine: { lineStyle: { color: BOJE.mreza } },
                   axisLabel: { formatter: v => (100 * v).toFixed(1).replace('.', ',') + '%' } },
          series: [
            { name: 'prag šuma', type: 'line', data: h.kola.map(() => prag), symbol: 'none',
              lineStyle: { color: BOJE.tekst, type: 'dashed', width: 1.5 } },
            { name: 'raspon verovatnoća', type: 'line', data: h.raspon_udeo, symbol: 'none',
              connectNulls: false, lineStyle: { color: BOJE.accent, width: 1.5 } },
          ],
        });
      }

      const ids = Object.keys(h.eksperti);
      crtaj('sekv-k-eksperti', {
        ...bazaOpcija(),
        legend: { type: 'scroll', top: 4, textStyle: { color: BOJE.tekst, fontSize: 10 },
                  data: ids.map(e => h.eksperti[e].naziv) },
        grid: { left: 66, right: 18, top: 46, bottom: 46 },
        xAxis: { type: 'category', data: x, axisLine: { lineStyle: { color: BOJE.mreza } }, axisLabel: { fontSize: 9 } },
        yAxis: { type: 'value', ...this.sekvOpseg(ids.map(e => h.k_eksperti[e]), preskok),
                 splitLine: { lineStyle: { color: BOJE.mreza } },
                 axisLabel: { formatter: v => Number(v).toFixed(3) } },
        series: ids.map(e => ({
          name: h.eksperti[e].naziv, type: 'line', data: h.k_eksperti[e], symbol: 'none',
          lineStyle: { width: e === 'uniformni' ? 2 : 1, type: e === 'uniformni' ? 'dashed' : 'solid' },
        })),
      });

      const poredak = this.sekvPoredak();
      const tezine = this.sekv.stanje.tezine || {};
      crtaj('sekv-tezine', {
        ...bazaOpcija(),
        tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
        grid: { left: 120, right: 24, top: 12, bottom: 30 },
        xAxis: { type: 'value', max: 1, splitLine: { lineStyle: { color: BOJE.mreza } },
                 axisLabel: { formatter: v => Math.round(100 * v) + '%' } },
        yAxis: { type: 'category', data: poredak.slice().reverse().map(e => h.eksperti[e].naziv),
                 axisLine: { lineStyle: { color: BOJE.mreza } }, axisLabel: { fontSize: 10 } },
        series: [{ type: 'bar', barMaxWidth: 16,
          data: poredak.slice().reverse().map(e => ({
            value: tezine[e] || 0,
            itemStyle: { color: e === 'uniformni' ? BOJE.svez : BOJE.accent, borderRadius: [0, 3, 3, 0] },
          })) }],
      });
    },

    async ucitajPrognozuKomb() {
      try {
        if (!this.dash) { try { this.dash = await jget('/api/dashboard?period=0'); } catch (e) {} }
        const d = await jget(`/api/prognoza/komb/predlozi?period=${this.period}`);
        this.progK.ciljnoKolo = d.ciljno_kolo;
        this.progK.predlozi = d.predlozi;
        if (!this.progK.histMetod && d.predlozi.length) this.progK.histMetod = d.predlozi[0].metod;
        this.progK.ucitano = true;
        await this.progKUcitajRezultate();
        await this.progKUcitajHistogram();
        await this.progKUcitajIstoriju();
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
    },

    progKNaziv(metod) { const p = this.progK.predlozi.find(x => x.metod === metod); return p ? p.naziv : metod; },

    async progKPreracunaj() {
      try {
        const d = await jsend(`/api/prognoza/komb/preracunaj?period=${this.period}`, 'POST');
        this.progK.ciljnoKolo = d.ciljno_kolo;
        this.progK.predlozi = d.predlozi;
        this.toast('Kombinacijski predlozi preračunati (ocenjeni ostaju zaključani).', 'ok');
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
    },

    async progKUcitajRezultate() {
      try {
        const d = await jget(`/api/prognoza/komb/rezultati?izvor=${this.progK.izvor}`);
        this.progK.statistika = d.statistika.metode;
        this.progK.prag = Math.round(d.statistika.prag * 100000) / 100000;
        this.progK.brojMetoda = d.statistika.broj_metoda;
        this.progK.ocekivano = d.statistika.ocekivano;
        this.progK.sigma = d.statistika.sigma;
        this.$nextTick(() => this.progKCrtaj(d.grafikon));
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
    },

    progKCrtaj(g) {
      const boje = {
        k_hot7: '#ff6b4a', k_cold7: '#4f8cff', k_bayes7: '#8a5cff', k_hybrid7: '#35d07f',
        k_rhythm7: '#f2b955', k_cooc: '#ff5c9d', k_random: '#9aa7b5',
      };
      const x = Array.from({ length: g.n_max }, (_, i) => i + 1);
      const serije = [
        { name: 'pojas-donja', type: 'line', data: g.pojas_donja, stack: 'pojas', symbol: 'none',
          lineStyle: { opacity: 0 }, silent: true, tooltip: { show: false }, showInLegend: false },
        { name: 'pojas 95%', type: 'line', data: g.pojas_gornja.map((v, i) => Math.round((v - g.pojas_donja[i]) * 1000) / 1000),
          stack: 'pojas', symbol: 'none', lineStyle: { opacity: 0 },
          areaStyle: { color: 'rgba(154,167,181,.10)' }, silent: true, tooltip: { show: false } },
        { name: 'slučajnost μ=' + g.baseline, type: 'line', symbol: 'none',
          data: x.map(() => g.baseline), lineStyle: { color: '#9aa7b5', type: 'dashed', width: 1.5 } },
      ];
      for (const [metod, podaci] of Object.entries(g.serije)) {
        if (!podaci.length) continue;
        serije.push({
          name: g.nazivi[metod], type: 'line', data: podaci, symbol: 'none',
          lineStyle: { color: boje[metod] || '#4f8cff', width: metod === 'k_random' ? 1.5 : 2,
                       type: metod === 'k_random' ? 'dotted' : 'solid' },
        });
      }
      crtaj('progk-chart', {
        ...bazaOpcija(),
        grid: { left: 44, right: 18, top: 46, bottom: 34 },
        legend: { top: 4, textStyle: { color: '#9aa7b5', fontSize: 11 }, data: serije.filter(s => !s.silent).map(s => s.name) },
        xAxis: { type: 'category', data: x, name: 'ocenjeno kola', axisLine: { lineStyle: { color: BOJE.mreza } }, axisLabel: { fontSize: 9 } },
        yAxis: { type: 'value', name: 'prosek preklapanja', min: 0,
                 splitLine: { lineStyle: { color: BOJE.mreza } } },
        series: serije,
      });
    },

    async progKUcitajHistogram() {
      if (!this.progK.histMetod) return;
      try {
        this.progK.hist = await jget(`/api/prognoza/komb/histogram?izvor=${this.progK.izvor}&metod=${this.progK.histMetod}`);
        this.$nextTick(() => this.crtHistogram('progk-hist', this.progK.hist.histogram));
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
    },

    async progKUcitajIstoriju() {
      try {
        this.progK.istorija = await jget(`/api/prognoza/komb/istorija?izvor=${this.progK.izvor}&metod=${this.progK.filterMetod}&limit=50`);
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
    },

    // ---------- SINTEZA ----------
    // Strana ne racuna nista sama: sve dolazi iz jednog /api/sinteza poziva, a
    // Bonferroni je vec primenjen na serveru preko SVIH redova.

    async ucitajSintezu() {
      this.loading = !this.sin.podaci;
      try {
        this.sin.podaci = await jget(`/api/sinteza?izvor=${this.sin.izvor}`);
        this.sin.ucitano = true;
        this.sinZatvoriDetalj();
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
      this.loading = false;
    },

    async sinOsvezi() {
      this.sin.radi = true;
      try {
        const r = await jsend('/api/sinteza/osvezi', 'POST');
        this.toast(`Retro-bektest: ${r.kola_ocenjeno} kola za ${r.trajanje_s} s.`, 'ok');
        await this.ucitajSintezu();
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
      this.sin.radi = false;
    },

    sinToggle(sekcija) { this.sin.otvori[sekcija] = !this.sin.otvori[sekcija]; },

    // Klik na red otvara panel; ponovni klik na isti red ga zatvara.
    async sinOtvoriRed(r) {
      if (this.sin.detaljRed && this.sin.detaljRed.metod === r.metod) {
        this.sin.detaljRed = null; this.sin.detalj = null; return;
      }
      this.sin.detaljRed = r;
      this.sin.detalj = null;
      this.sin.detaljRadi = true;
      try {
        this.sin.detalj = await jget(`/api/sinteza/metod/${r.metod}?izvor=${this.sin.izvor}`);
        this.$nextTick(() => this.crtajSinDetalj());
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
      this.sin.detaljRadi = false;
    },

    sinZatvoriDetalj() { this.sin.detaljRed = null; this.sin.detalj = null; },

    // Panel ne pravi nov grafikon nego crta iste serije koje već postoje na
    // tabu Prognoza (krivulja + pojas) odnosno histogram testa.
    crtajSinDetalj() {
      const d = this.sin.detalj;
      if (!d) return;
      if (d.tip === 'test') {
        crtaj('sin-detalj-chart', {
          ...bazaOpcija(),
          tooltip: { trigger: 'axis' },
          legend: { top: 4, textStyle: { color: '#9aa7b5', fontSize: 11 } },
          grid: { left: 52, right: 18, top: 40, bottom: 46 },
          xAxis: { type: 'category', data: d.histogram.oznake, name: d.osa, nameLocation: 'middle',
                   nameGap: 28, axisLine: { lineStyle: { color: BOJE.mreza } },
                   axisLabel: { fontSize: 9 } },
          yAxis: { type: 'value', splitLine: { lineStyle: { color: BOJE.mreza } } },
          series: [
            { name: 'posmatrano', type: 'bar', data: d.histogram.posmatrano,
              itemStyle: { color: BOJE.accent } },
            { name: 'teorija', type: 'line', data: d.histogram.ocekivano, symbol: 'none',
              lineStyle: { color: '#9aa7b5', type: 'dashed', width: 1.5 } },
          ],
        });
        return;
      }
      const x = Array.from({ length: d.serija.length }, (_, i) => i + 1);
      const procenti = d.tip === 'jedan_broj';
      crtaj('sin-detalj-chart', {
        ...bazaOpcija(),
        // Pomocne serije pojasa ostaju van legende — inace bi trik sa stackovanjem
        // procurio u UI kao dve besmislene stavke.
        legend: { top: 4, textStyle: { color: '#9aa7b5', fontSize: 11 },
                  data: ['očekivano pod slučajnošću', d.naziv] },
        grid: { left: 52, right: 18, top: 40, bottom: 46 },
        xAxis: { type: 'category', data: x, name: 'ocenjeno kola', nameLocation: 'middle',
                 nameGap: 28, axisLine: { lineStyle: { color: BOJE.mreza } },
                 axisLabel: { fontSize: 9 } },
        // Prvih nekoliko kola imaju ogroman pojas; bez gornje granice bi spljostili
        // ceo grafik. Ista granica kao na tabu Prognoza.
        yAxis: { type: 'value', max: procenti ? 60 : undefined,
                 axisLabel: procenti ? { formatter: '{value}%' } : {},
                 splitLine: { lineStyle: { color: BOJE.mreza } } },
        series: [
          { name: 'pojas-donja', type: 'line', data: d.pojas_donja.slice(0, x.length), stack: 'pojas',
            symbol: 'none', lineStyle: { opacity: 0 }, silent: true, tooltip: { show: false } },
          { name: 'pojas 95%', type: 'line',
            data: d.pojas_gornja.slice(0, x.length).map((v, i) => v - d.pojas_donja[i]),
            stack: 'pojas', symbol: 'none', lineStyle: { opacity: 0 },
            areaStyle: { color: 'rgba(154,167,181,.10)' }, silent: true, tooltip: { show: false } },
          { name: 'očekivano pod slučajnošću', type: 'line', symbol: 'none',
            data: x.map(() => d.baseline),
            lineStyle: { color: '#9aa7b5', type: 'dashed', width: 1.5 } },
          { name: d.naziv, type: 'line', data: d.serija, symbol: 'none',
            lineStyle: { color: BOJE.accent, width: 2 } },
        ],
      });
    },

    sinVodiNa() {
      const d = this.sin.detalj;
      if (!d) return;
      if (d.vodi_na === 'prognoza') {
        this.prog.izvor = this.sin.izvor;
        this.progK.izvor = this.sin.izvor;
        this.prog.tab = d.tip === 'kombinacija' ? 'komb' : 'broj';
        this.idi('prognoza');
        if (this.prog.tab === 'komb') this.ucitajPrognozuKomb();
      } else {
        this.idi('razlicitost');
      }
    },

    // Jedini istaknuti slucaj je metod koji odstupa; kontrola koja odstupa je
    // ocekivan lazno pozitivan nalaz i nosi neutralnu oznaku.
    sinKlasa(r) {
      if (r.zakljucak === 'odstupa — proveriti') return 'err';
      return 'neutralan';
    },

    sinBroj(v, decimala = 3) {
      if (v == null) return '—';
      return Number(v).toFixed(decimala).replace('.', ',');
    },

    // Statistika testa se cita u svojoj jedinici. Hi-kvadrat i |z| na dve decimale,
    // ali K na sestoj: njegov pojas je sirok oko 1e-4, pa bi na dve decimale svaki
    // red sa koeficijentom pisao "K = 1,00" i razlika se ne bi videla.
    sinDecimala(jedinica) { return jedinica === 'K' ? 6 : 2; },
    sinStat(r) {
      if (r.rezultat == null) return '—';
      return r.jedinica + ' = ' + this.sinBroj(r.rezultat, this.sinDecimala(r.jedinica));
    },
    sinOcek(r) { return this.sinBroj(r.ocekivano, this.sinDecimala(r.jedinica)); },

    sinP(v) {
      if (v == null) return '—';
      if (v > 0 && v < 0.0001) return '< 0,0001';
      return Number(v).toFixed(4).replace('.', ',');
    },

    // ---------- BEKTEST ----------
    async ucitajBektest() { try { this.bektestovi = await jget('/api/bektest'); } catch (e) { this.toast('Greška: ' + e.message, 'err'); } },
    opisBektesta(b) { try { return JSON.parse(b.filter_podesavanja).opis || JSON.parse(b.filter_podesavanja).tip || '—'; } catch { return (b.filter_podesavanja || '—').slice(0, 40); } },
    async obrisiBektest(id) { try { await jsend('/api/bektest/' + id, 'DELETE'); this.ucitajBektest(); this.toast('Obrisano.', 'ok'); } catch (e) { this.toast('Greška: ' + e.message, 'err'); } },

    // ---------- TIKETI ----------
    // ---------- MOJI TIKETI (dnevnik odigranih kombinacija) ----------
    async ucitajTikete() {
      try {
        const d = await jget('/api/odigrano');
        this.odig.redovi = d.redovi;
        this.odig.sledece = d.sledece_kolo;
        this.odig.poslednje = d.poslednje_kolo;
        if (this.odig.kolo == null) this.odig.kolo = d.sledece_kolo;
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
      this.ucitajPregledIgre();
    },

    // Prvi poziv posle promene istorije traje ~3 s (očekivanja nad svim kolima), pa ne blokira listu.
    async ucitajPregledIgre() {
      this.odig.pregledRadi = true;
      try {
        this.odig.pregled = await jget('/api/odigrano/pregled');
        this.$nextTick(() => this.crtajPregledIgre());
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
      this.odig.pregledRadi = false;
    },

    // Svaki tiket je tačka; linije su kumulativni proseci — tvoj i očekivani za iste kombinacije.
    crtajPregledIgre() {
      const t = this.odig.pregled && this.odig.pregled.tacke;
      if (!t || t.length < 2) return;
      let s1 = 0, s2 = 0;
      const tvoj = [], ocek = [];
      t.forEach((x, i) => { s1 += x.percentil; s2 += x.ocekivano; tvoj.push(s1 / (i + 1)); ocek.push(s2 / (i + 1)); });
      const pct = v => (100 * v).toFixed(1).replace('.', ',') + '%';
      crtaj('odig-graf', {
        ...bazaOpcija(),
        legend: { top: 4, textStyle: { color: BOJE.tekst, fontSize: 11 },
                  data: ['percentil tiketa', 'tvoj kumulativni prosek', 'očekivano pod slučajem'] },
        grid: { left: 52, right: 18, top: 40, bottom: 46 },
        tooltip: { ...bazaOpcija().tooltip, formatter: ps => {
          const i = ps[0].dataIndex, x = t[i];
          return `kolo ${this.formatKolo(x.kolo)} · ${x.brojevi.join(' ')}<br>`
            + `percentil ${pct(x.percentil)} (očekivano ${pct(x.ocekivano)}) · ${x.pogoci} pogod.<br>`
            + `kumulativno: ${pct(tvoj[i])} naspram ${pct(ocek[i])}`;
        } },
        xAxis: { type: 'category', data: t.map(x => this.formatKolo(x.kolo)), name: 'kolo',
                 nameLocation: 'middle', nameGap: 28,
                 axisLine: { lineStyle: { color: BOJE.mreza } }, axisLabel: { fontSize: 9 } },
        yAxis: { type: 'value', min: 0, max: 1, splitLine: { lineStyle: { color: BOJE.mreza } },
                 axisLabel: { formatter: v => Math.round(100 * v) + '%' } },
        series: [
          { name: 'percentil tiketa', type: 'scatter', data: t.map(x => x.percentil), symbolSize: 8,
            itemStyle: { color: BOJE.accent, opacity: 0.55 } },
          // itemStyle nosi boju u legendu; bez njega legenda uzima podrazumevanu paletu
          { name: 'očekivano pod slučajem', type: 'line', data: ocek, symbol: 'none',
            itemStyle: { color: BOJE.tekst }, lineStyle: { color: BOJE.tekst, type: 'dashed', width: 1.5 } },
          { name: 'tvoj kumulativni prosek', type: 'line', data: tvoj, symbol: 'none',
            itemStyle: { color: BOJE.accent }, lineStyle: { color: BOJE.accent, width: 2 } },
        ],
      });
    },

    odigMera(m, v) {
      if (v == null) return '—';
      if (m === 'percentil') return (100 * v).toLocaleString('sr-RS', { maximumFractionDigits: 1 }) + '%';
      return v.toLocaleString('sr-RS', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
    },
    odigZ(z) { return (z >= 0 ? '+' : '') + z.toLocaleString('sr-RS', { minimumFractionDigits: 2, maximumFractionDigits: 2 }); },
    odigP(p) { return p < 0.001 ? '< 0,001' : p.toLocaleString('sr-RS', { maximumFractionDigits: 3 }); },

    // Brojevi iz polja: bilo koji separator. Vraća i poruku dok unos nije potpun.
    odigParsiraj() {
      const b = (this.odig.brojevi.match(/\d+/g) || []).map(Number);
      const jed = [...new Set(b)];
      if (b.some(x => x < 1 || x > 39)) return { ok: false, poruka: 'Brojevi su od 1 do 39.' };
      if (jed.length !== b.length) return { ok: false, poruka: 'Brojevi se ponavljaju.' };
      if (b.length < 7) return { ok: false, poruka: b.length ? `Još ${7 - b.length}.` : '' };
      if (b.length > 7) return { ok: false, poruka: 'Više od 7 brojeva.' };
      return { ok: true, brojevi: b.sort((x, y) => x - y), poruka: '' };
    },

    async odigProveri() {
      const p = this.odigParsiraj();
      if (!p.ok) { this.odig.slicnost = null; return; }
      try { this.odig.slicnost = await jget('/api/odigrano/slicnost?brojevi=' + p.brojevi.join(',')); }
      catch (e) { this.odig.slicnost = null; }
    },

    async odigUpisi(potvrdi = false) {
      const p = this.odigParsiraj();
      if (!p.ok) { this.toast(p.poruka || 'Unesi 7 brojeva.', 'err'); return; }
      const telo = { brojevi: p.brojevi, kolo: this.odig.kolo || null, napomena: this.odig.napomena,
                     loto_plus: this.odig.lotoPlus, potvrdi };
      try {
        const d = await jsend('/api/odigrano', 'POST', telo);
        this.toast(d.dodato ? `Upisano za kolo ${this.formatKolo(d.kolo)}.` : 'Ta kombinacija je već upisana za to kolo.', d.dodato ? 'ok' : 'warn');
        if (d.dodato) { this.odig.brojevi = ''; this.odig.napomena = ''; this.odig.slicnost = null; }
        this.ucitajTikete();
      } catch (e) {
        if (e.status === 409 && !potvrdi && confirm(e.message + ' Ipak upisati?')) return this.odigUpisi(true);
        if (e.status !== 409) this.toast('Greška: ' + e.message, 'err');
      }
    },

    odigZapamtiPlus() { try { localStorage.setItem('odigLotoPlus', this.odig.lotoPlus ? '1' : '0'); } catch (e) {} },

    // Naknadno uključi/isključi Loto plus za već upisan tiket.
    async odigPlus(r) {
      try { await jsend(`/api/odigrano/${r.id}/loto-plus`, 'PUT', { loto_plus: !r.loto_plus }); this.ucitajTikete(); }
      catch (e) { this.toast('Greška: ' + e.message, 'err'); }
    },

    async odigObrisi(r) {
      if (!confirm(`Obrisati ${r.brojevi.join(' ')} iz kola ${this.formatKolo(r.kolo)}?`)) return;
      try { await jsend('/api/odigrano/' + r.id, 'DELETE'); this.ucitajTikete(); }
      catch (e) { this.toast('Greška: ' + e.message, 'err'); }
    },

    // Redovi sa kolom, grupisani po kolu (lista već stiže sortirana, najnovije prvo).
    odigGrupe() {
      const grupe = [];
      for (const r of this.odig.redovi) {
        if (r.kolo == null) continue;
        let g = grupe[grupe.length - 1];
        if (!g || g.kolo !== r.kolo) {
          g = { kolo: r.kolo, status: r.status, izvuceni: r.izvuceni || [], izvuceniPlus: r.izvuceni_plus || null,
                imaPlus: false, redovi: [] };
          grupe.push(g);
        }
        if (r.loto_plus) g.imaPlus = true;
        g.redovi.push(r);
      }
      return grupe;
    },
    odigUvezeni() { return this.odig.redovi.filter(r => r.kolo == null); },

    // Na krajevima zaokruživanje laže („100%" za 99,986%), pa se tu prikazuje granica.
    odigPercentil(p) {
      if (p == null) return '—';
      if (p >= 0.9995) return '> 99,9%';
      if (p < 0.0005) return '< 0,1%';
      return (p * 100).toLocaleString('sr-RS', { maximumFractionDigits: 1 }) + '%';
    },
    // Iznad 90% zeleno, ispod 10% prigušeno; između neutralno — 50% je prosek slučaja.
    odigBojaPercentila(p) { return p >= 0.9 ? '#7fe0a3' : p < 0.1 ? 'var(--text-faint)' : 'var(--text)'; },

    odigIzvor(izvor) {
      if (!izvor) return '';
      if (izvor.startsWith('prognoza:')) return 'Prognoza · ' + izvor.slice(9);
      if (izvor.startsWith('lab:')) {
        const m = izvor.slice(4);
        if (m.startsWith('SID-')) return 'Sidra · ' + m;
        return 'Laboratorija · ' + (m === 'K' ? 'kontrola' : (m.startsWith('NUM-') || m.startsWith('GEM-') || m.startsWith('META-')) ? m : 'Model ' + m);
      }
      return { rucno: 'ručno', generator: 'Generator', sekv: 'Sekvencijalni', graditelj: 'Graditelj', uvoz: 'uvoz', laboratorija: 'Laboratorija', sidra: 'Sidra' }[izvor] || izvor;
    },

    // ---------- PODACI ----------
    async ucitajIstoriju() { try { this.istorija = await jget('/api/istorija?limit=60'); } catch (e) { this.toast('Greška: ' + e.message, 'err'); } },
    async dodajKolo() {
      try {
        const brojevi = this.unos.brojevi.split(',').map(x => parseInt(x.trim())).filter(x => !isNaN(x));
        const d = await jsend('/api/istorija', 'POST', { kolo: this.unos.kolo, datum: this.unos.datum, brojevi });
        this.toast(d.dodato ? `Kolo ${d.kolo} dodato. Ocenjeno tvojih tiketa: ${d.ocenjeno_odigranih}, bektestova: ${d.provereno_bektestova}, ocenjeno prognoza: ${d.ocenjeno_prognoza}.` : `Kolo već postoji; provere ažurirane.`, d.dodato ? 'ok' : 'warn');
        this.unos.brojevi = '';
        this.mapaZaboraviPodatke();
        this.ucitajSekvStanje();   // kartica koeficijenta se pomera bez ručne akcije
        this.ucitajIstoriju();
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
    },
    izabranFajl(ev) { this.fajl = ev.target.files[0] || null; },
    async uvezi() {
      if (!this.fajl) return;
      if (this.uvozZameni && !confirm(`Ovo će obrisati svih ${this.brojKola} kola i uvesti nova iz fajla.\nPre brisanja se pravi rezervna kopija.\n\nNastaviti?`)) return;
      const fd = new FormData(); fd.append('fajl', this.fajl);
      try {
        const r = await fetch('/api/uvoz?zameni=' + (this.uvozZameni ? 'true' : 'false'), { method: 'POST', headers: ZAGLAVLJE_IGRE, body: fd });
        const d = await r.json();
        if (!r.ok) throw new Error(d.detail || 'Greška');
        const poruka = d.zamenjeno
          ? `Istorija zamenjena: obrisano ${d.obrisano}, uvezeno ${d.uvezeno}. Kopija: ${d.backup}`
          : `Uvezeno ${d.uvezeno} od ${d.ukupno_u_fajlu} kola.`;
        this.toast(poruka, 'ok');
        this.fajl = null; this.uvozZameni = false;
        const dd = await jget('/api/dashboard?period=0'); this.brojKola = dd.broj_kola;
        this.mapaZaboraviPodatke();
        this.ucitajIstoriju();
      } catch (e) { this.toast('Greška: ' + e.message, 'err'); }
    },
  };
}
