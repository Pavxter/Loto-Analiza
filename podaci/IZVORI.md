# Izvori podataka o kolima Loto 7/39

| Fajl | Kola | Izvor |
|---|---|---|
| `loto_dobitnici.csv` | 2012001–2026101 | službeni izveštaji DLS (PDF, lutrija.rs). Za 2012001, 2014030 i 2014050 izveštaj je skeniran, pa su podaci prepisani ručno. |
| `kola_2012.csv` | 2012001–2012104 | brojevi iz službenih izveštaja; redosled izvlačenja sa lotostatistika.rs, jer ga izveštaji do 100. kola 2012. daju samo sortirano. |
| `arhiva_1985_2011.csv` | 30.07.1985–31.12.2011 (1512 kola) | lotostatistika.rs (tabele su slike, pročitane programom). **Nema službene potvrde.** |

## Napomene

- Tabela `istorijski_rezultati` u bazi je istorija od 2012001 i po njoj rade sve analize. Redosled kola je redosled `id`, pa se starije kolo ne sme dodati na kraj.
- Tabela `arhiva_kola` sadrži isto što i `arhiva_1985_2011.csv`. Aplikacija je ne koristi. Modeli su na njoj provereni odvojeno skriptom `provera_arhive.py`, a rezultat je u `provera_arhive.json` (20.12.2026: 37 testova, nijedan nalaz).
- U arhivi `redosled_poznat=0` (13 kola) znači da su brojevi na sajtu sortirani, a `datum_u_ritmu=0` (45 kola) da datum odstupa od uobičajenih dana izvlačenja.
- Redni broj na lotostatistika.rs teče od 30.07.1985: n-to kolo 2012. je 1512+n.
- Za 2024095 službeni izveštaj daje samo sortirane brojeve, pa redosled izvlačenja nije poznat.
- lotometer.com se slaže sa svih 1557 kola od 2012, ali podatke uzima sa lutrija.rs, pa nije nezavisan izvor.
- lotostatistika.rs u robots.txt traži razmak od 10 s između zahteva.
