# Praca magisterska — analiza obciążeń ruchomych mostu metodą linii wpływu

**Autor:** Karol Mikłasz · **Opiekun:** dr inż. Przemysław Fiołek
**Norma:** PN-EN 1991-2 (obciążenia ruchome mostów drogowych, model LM1)

Program liczy łańcuch sytuacji obliczeniowych dla przekroju mostu drogowego:
**płyta pomostu → poprzecznica → dźwigar główny**, korzystając z linii wpływu
(metoda elementów skończonych dla belki ciągłej) oraz symulacji położeń
tandemów. Wyznacza wielkości decydujące o wymiarowaniu (momenty, reakcje,
siły tnące) wraz z wizualizacjami i walidacją.

> **Relacja do pracy inżynierskiej.** Praca inżynierska (2025) dotyczyła
> osobnego programu do automatycznego generowania sytuacji obliczeniowych
> ruchu kołowego i eksportu do programu LUSAS (analiza 7 punktów A–G).
> Niniejszy program to **praca magisterska** — niezależna implementacja
> analizy w modelu 1D (linie wpływu + symulacja), bez LUSAS.

---

## Wymagania

- Python 3.9 lub nowszy
- `numpy`, `matplotlib`

Instalacja zależności:

```
pip install -r requirements.txt
```

> **Windows.** Skrypty same przełączają konsolę na UTF-8 (moduł `konsola_utf8.py`),
> więc polskie znaki i symbole (→, √, ✓) wyświetlają się poprawnie i nie
> powodują błędu `UnicodeEncodeError`. Nie trzeba nic ustawiać.

## Uruchomienie

Wszystkie skrypty uruchamia się **z tego folderu**, bezpośrednio:

```
python main_symulacja.py        # GŁÓWNY: łańcuch w modelu symulacyjnym (zalecane)
python main_uproszczony.py      # łańcuch w modelu uproszczonym (q = R_max/szer)
```

`main_symulacja.py` drukuje też tabelę porównawczą obu modeli i zapisuje
wszystkie wykresy do folderu `wyniki/` (tworzony automatycznie).

Można też uruchomić każdy moduł osobno (ma własny test/demonstrację):

```
python demo_linie_wplywu.py     # 6 linii wpływu belki 2-przęsłowej + tandem
python krok1_plyta.py           # Krok 1: płyta pomostu (3 warianty)
python krok2_symulacja.py       # Krok 2: M_max / M_min poprzecznicy (symulacja)
python wykres_momentu_poprzecznicy.py   # wykres momentu zginającego poprzecznicy
python krok3_symulacja.py       # Krok 3: moment dźwigara (propagacja R2)
```

---

## Łańcuch obliczeń

```
linie_wplywu_2p.py  (belka 2-przęsłowa, MES)
        │  R1, R2, R3, MP, QPL, QPR
        ▼
KROK 1: PŁYTA POMOSTU          krok1_plyta.py
        │  reakcje na dźwigarach R1, R2, R3
        ▼
KROK 2: POPRZECZNICA           krok2_poprzecznica.py  (model uproszczony)
        │                      krok2_symulacja.py     (symulacja M_max/M_min)
        │                      wykres_momentu_poprzecznicy.py (wykres momentu M(x))
        │  reakcja R2 na dźwigarze środkowym D2
        ▼
KROK 3: DŹWIGAR GŁÓWNY D2      krok3_dzwigar.py       (model uproszczony)
        (belka 1-przęsłowa)    krok3_symulacja.py     (symulacja)
        │  linie_wplywu_1p.py
        ▼
   M, V w przęśle dźwigara
```

## Dwa modele obciążenia poprzecznicy

| Model | Plik | Idea |
|-------|------|------|
| Uproszczony | `krok2_poprzecznica.py` | obciążenie zastępcze `q = R_max / szer.pasa` |
| Symulacyjny | `krok2_symulacja.py` | tandemy (koła) przemiatane wprost po linii wpływu; M_max **i** M_min |

Model symulacyjny daje pełną obwiednię (ścisłą — z liniowości superpozycji)
oraz rozrzut Monte Carlo. Dla rozpatrywanej geometrii daje wartości o ok.
25–29% większe od modelu uproszczonego (skupione naciski kół zamiast
rozmazanego `q`).

---

## Pliki

| Plik | Rola |
|------|------|
| `linie_wplywu_2p.py` | rdzeń MES — belka ciągła 2-przęsłowa (R1, R2, R3, MP, QPL, QPR) |
| `linie_wplywu_1p.py` | belka 1-przęsłowa swobodnie podparta (analitycznie) — dźwigar |
| `tandem.py` | tandem LM1 przesuwany po linii wpływu (wjazd/wyjazd) |
| `krok1_plyta.py` | Krok 1 — płyta pomostu w przekroju poprzecznym |
| `krok2_poprzecznica.py` | Krok 2 — poprzecznica, model uproszczony |
| `krok2_symulacja.py` | Krok 2 — symulacja M_max/M_min poprzecznicy |
| `wykres_momentu_poprzecznicy.py` | wykres momentu zginającego M(x) poprzecznicy |
| `krok3_dzwigar.py` | Krok 3 — dźwigar główny, model uproszczony |
| `krok3_symulacja.py` | Krok 3 — symulacja momentu dźwigara |
| `demo_linie_wplywu.py` | demonstracja rdzenia: 6 linii wpływu + tandem |
| `main_uproszczony.py` | łańcuch Krok 1→2→3 (model uproszczony) |
| `main_symulacja.py` | łańcuch Krok 1→2→3 (model symulacyjny) + porównanie |
| `sciezki.py` | pomocnik ścieżek zapisu do `wyniki/` |
| `konsola_utf8.py` | wymusza UTF-8 na konsoli (zapobiega błędom kodowania na Windows) |

## Walidacja

Poprawność weryfikowana warunkami fizycznymi i analitycznymi, m.in.:
- równowaga `R1 + R2 + R3 = P` oraz `ΣM = 0` (rząd błędu ~1e-9),
- ekstremum momentu nad podporą środkową belki 2-przęsłowej: `MP_min = −L/(6√3)`,
- moment w środku belki 1-przęsłowej: `M = P·L/4`,
- zgodność wykresu momentu (statyka) z linią wpływu nad D2 (rząd błędu ~1e-12).
