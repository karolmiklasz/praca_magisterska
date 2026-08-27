"""
Moduł: plyta_poprzeczna.py
(krok 1 łańcucha obliczeń)

ANALIZA PŁYTY POMOSTU W PRZEKROJU POPRZECZNYM
==============================================

Schemat statyczny (wg szkicu promotora, rys. 1):

         Pas 1      Pas 2      Pas 3   obszar
       ┌────────┬────────┬────────┐  poz.
   ↓↓  ↓↓       ↓↓       ↓↓         ←  koła tandemów (rozstaw 2.0 m)
   ════════════════════════════════════  ← płyta pomostu
       ▲              ▲              ▲
      D1             D2             D3   ← dźwigary podłużne (3 podpory)
       │←───  L_d  ──→│←───  L_d  ──→│

Płyta to belka 2-przęsłowa oparta na 3 dźwigarach.
Każde przęsło ma długość L_d (rozstaw dźwigarów).

OBCIĄŻENIE LM1 W PRZEKROJU POPRZECZNYM
---------------------------------------
W przekroju poprzecznym widzimy 1 oś tandemu = 2 koła obok siebie:
  rozstaw poprzeczny: 2.0 m (wg PN-EN 1991-2)
  każde koło = 1/2 wartości osi tandemu:
    Pas 1: oś Q1k = 300 kN → koło = 150 kN
    Pas 2: oś Q2k = 200 kN → koło = 100 kN
    Pas 3: oś Q3k = 100 kN → koło = 50 kN

Tandem może być położony w dowolnym miejscu w obrębie pasa.
Środek tandemu (środek między 2 kołami) jest ograniczony tak,
żeby oba koła mieściły się w pasie:
  środek ∈ [pas_lewy + 1.0,  pas_prawy - 1.0]

ALTERNATYWY OBCIĄŻEŃ (jak mówił promotor)
-----------------------------------------
Każdy z N obszarów (3 pasy + obszar pozostały) może być
obciążony LUB pominięty. Daje to 2^4 = 16 kombinacji.
Bierzemy maksimum z wszystkich kombinacji.

W tym module liczymy SAMO KROK 1:
  → linie wpływu poprzeczne dla R1, R2, R3 (reakcje na dźwigarach)
  → ekstrema reakcji dla każdego dźwigara
  → kombinacje pasów

Wynik (max R na każdym dźwigarze) pójdzie dalej do Kroku 3:
analiza dźwigara głównego.
"""

import konsola_utf8  # noqa: F401  (UTF-8 na konsoli — Windows)
import numpy as np
import matplotlib.pyplot as plt
from itertools import product

from linie_wplywu_2p import oblicz_linie_wplywu
from sciezki import sciezka_wyniku


# ============================================================
# STAŁE NORMOWE (PN-EN 1991-2, tab. 4.2)
# ============================================================

# Wartości obciążeń tandemowych - SIŁA NA OŚ [kN]
Q_OSI_LM1 = {
    'pas_1': 300.0,
    'pas_2': 200.0,
    'pas_3': 100.0,
}

# W przekroju poprzecznym widzimy koła (1 oś = 2 koła)
def Q_kolo(pas):
    """Siła na pojedyncze koło tandemu w pasie [kN]."""
    return Q_OSI_LM1[pas] / 2.0

# Geometria tandemu
ROZSTAW_KOL_POPRZECZNY = 2.0   # [m] PN-EN 1991-2

# UDL na pasach [kN/m²]
UDL_LM1 = {
    'pas_1': 9.0,
    'pas_2': 2.5,
    'pas_3': 2.5,
    'obszar_poz': 2.5,
}

# Szerokość pasa umownego [m]
SZER_PASA = 3.0


# ============================================================
# REPREZENTACJA OBSZARU OBCIĄŻENIA
# ============================================================

class ObszarPoprzeczny:
    """
    Reprezentuje jeden obszar w przekroju poprzecznym jezdni:
    pas umowny lub obszar pozostały.

    Atrybuty:
        typ         - 'pas' lub 'obszar_poz'
        x_lewy      - lewa krawędź obszaru w przekroju poprzecznym [m]
        x_prawy     - prawa krawędź obszaru w przekroju poprzecznym [m]
        nr_pasa     - numer pasa umownego (1, 2, 3) - przypisywany dynamicznie
                      podczas permutacji; None dla obszaru pozostałego
        ma_tandem   - czy w tym obszarze jest tandem (True dla pasów)
        q_kolo      - siła na pojedyncze koło tandemu [kN]
                      (zależy od nr_pasa, ustawiana razem z nim)
        q_udl       - obciążenie powierzchniowe [kN/m²]
                      (zależy od nr_pasa)

    Klasa jest "mutowalna" w sensie nr_pasa - tę samą instancję można
    przepisać między permutacjami. Tworzymy obszary raz, potem tylko
    aktualizujemy numerację.
    """
    def __init__(self, typ, x_lewy, x_prawy):
        if typ not in ('pas', 'obszar_poz'):
            raise ValueError(f"Nieznany typ obszaru: {typ}")
        self.typ = typ
        self.x_lewy = x_lewy
        self.x_prawy = x_prawy
        self.szerokosc = x_prawy - x_lewy
        self.nr_pasa = None
        self.ma_tandem = False
        self.q_kolo = None
        self.q_udl = 0.0

        if typ == 'obszar_poz':
            # Obszar pozostały: tylko UDL 2.5 kN/m², bez tandemu
            self.q_udl = UDL_LM1['obszar_poz']

    def ustaw_numer_pasa(self, nr_pasa):
        """
        Przypisuje numer pasa (1, 2, 3) i odpowiednie wartości obciążenia.
        Działa tylko dla typu 'pas'. Wywoływane podczas iteracji
        po permutacjach.
        """
        if self.typ != 'pas':
            raise ValueError("ustaw_numer_pasa() działa tylko dla typu 'pas'")
        klucz = f'pas_{nr_pasa}'
        if klucz not in Q_OSI_LM1:
            raise ValueError(f"Brak danych normowych dla {klucz}")
        self.nr_pasa = nr_pasa
        self.ma_tandem = True
        self.q_kolo = Q_kolo(klucz)
        self.q_udl = UDL_LM1[klucz]

    def nazwa(self):
        """Czytelna nazwa do logów i tabel."""
        if self.typ == 'pas' and self.nr_pasa is not None:
            return f'Pas {self.nr_pasa}'
        elif self.typ == 'pas':
            return 'Pas (?)'
        else:
            return 'obszar poz.'

    def __repr__(self):
        s = f"{self.nazwa()} [{self.x_lewy:.2f}..{self.x_prawy:.2f}] m,"
        s += f" UDL={self.q_udl} kN/m²"
        if self.ma_tandem:
            s += f", koło={self.q_kolo} kN"
        return s

    def zakres_srodka_tandemu(self):
        """
        Zwraca (x_min, x_max) dopuszczalnego położenia ŚRODKA tandemu
        w tym obszarze. None jeśli brak tandemu albo pas za wąski.
        """
        if not self.ma_tandem:
            return None
        polowa = ROZSTAW_KOL_POPRZECZNY / 2.0
        x_min = self.x_lewy + polowa
        x_max = self.x_prawy - polowa
        if x_min >= x_max:
            return None
        return (x_min, x_max)



# ============================================================
# EFEKT TANDEMU NA LINII WPŁYWU POPRZECZNEJ
# ============================================================

def efekt_tandemu_dla_srodka(x_srodek, q_kolo, x_lw, y_lw):
    """
    Efekt 1 osi tandemu (= 2 koła obok siebie) na linii wpływu η(x).

    S = q_kolo · [η(x_srodek - 1.0) + η(x_srodek + 1.0)]

    gdzie x_srodek to położenie środka między kołami w przekroju
    poprzecznym (jednostka: ta sama co linia wpływu = metr od D1).
    """
    polowa = ROZSTAW_KOL_POPRZECZNY / 2.0
    x_kolo_L = x_srodek - polowa
    x_kolo_P = x_srodek + polowa

    # Interpolacja - linia wpływu poza belką = 0
    L_belki = x_lw[-1]

    def eta(s):
        if s < 0 or s > L_belki:
            return 0.0
        return np.interp(s, x_lw, y_lw)

    return q_kolo * (eta(x_kolo_L) + eta(x_kolo_P))


def max_min_tandemu_w_pasie(pas, x_lw, y_lw, dx=0.05):
    """
    Przesuwa tandem (2 koła) w obrębie zadanego pasa i zwraca
    max i min efektu dla danej linii wpływu.

    Argumenty:
        pas    - obiekt ObszarPoprzeczny (musi mieć ma_tandem=True)
        x_lw   - pozycje linii wpływu [m]
        y_lw   - wartości linii wpływu
        dx     - krok przesuwu środka tandemu [m]

    Zwraca:
        (S_max, x_srodek_max, S_min, x_srodek_min)
    """
    if not pas.ma_tandem:
        return 0.0, None, 0.0, None

    x_min, x_max = pas.zakres_srodka_tandemu()
    if x_min >= x_max:
        # Pas węższy niż rozstaw kół - nie ma sensownej pozycji
        return 0.0, None, 0.0, None

    x_kandydaci = np.arange(x_min, x_max + dx/2, dx)
    S = np.array([
        efekt_tandemu_dla_srodka(xs, pas.q_kolo, x_lw, y_lw)
        for xs in x_kandydaci
    ])

    i_max = int(np.argmax(S))
    i_min = int(np.argmin(S))
    return S[i_max], x_kandydaci[i_max], S[i_min], x_kandydaci[i_min]


def efekt_udl_obszaru(obszar, x_lw, y_lw):
    """
    Efekt UDL na obszarze [x_lewy, x_prawy] dla linii wpływu η(x).

    S = q_udl · ∫_{x_lewy}^{x_prawy} η(x) dx

    Uwaga: dla R [kN] obciążenie = q_udl [kN/m²] × długość pasa [m] = [kN/m]
    czyli η jest bezwymiarowe, całka po x ma wymiar [m], i wynik
    pomnożony przez q_udl [kN/m²] da [kN/m] (obciążenie liniowe na dźwigar).

    Tu liczymy efekt w "kierunku poprzecznym" - czyli wkład UDL na
    odpowiednią reakcję / moment w płycie. Wartość q_udl jest w [kN/m²]
    i traktujemy ją jak obciążenie liniowe [kN/m] na metr bieżący wzdłuż
    osi mostu (bo patrzymy na pasek o szerokości 1 m).
    """
    # Maska: punkty na obszarze
    mask = (x_lw >= obszar.x_lewy) & (x_lw <= obszar.x_prawy)
    if not np.any(mask):
        return 0.0

    # Całkujemy η(x) po x w obszarze
    # Bierzemy też brzegi z interpolacji
    x_seg = np.concatenate([[obszar.x_lewy],
                             x_lw[mask],
                             [obszar.x_prawy]])
    y_seg = np.concatenate([[np.interp(obszar.x_lewy, x_lw, y_lw)],
                             y_lw[mask],
                             [np.interp(obszar.x_prawy, x_lw, y_lw)]])
    # Posortowane (na wszelki wypadek)
    idx = np.argsort(x_seg)
    x_seg = x_seg[idx]
    y_seg = y_seg[idx]

    calka = np.trapezoid(y_seg, x_seg)
    return obszar.q_udl * calka


# ============================================================
# KOMBINACJE ALTERNATYW
# ============================================================

def wszystkie_kombinacje_obszarow(obszary):
    """
    Generator wszystkich 2^N kombinacji włącz/wyłącz obszarów.
    Każda kombinacja to lista booli o długości len(obszary).

    Pomija kombinację "wszystko wyłączone" (trywialnie zerowy efekt).
    """
    N = len(obszary)
    for kombo in product([False, True], repeat=N):
        if not any(kombo):
            continue
        yield kombo


def efekt_kombinacji(kombo, obszary, x_lw, y_lw, dx=0.05):
    """
    Liczy efekt jednej kombinacji obszarów na linii wpływu.

    UWAGA: zakłada że pasy mają już ustawioną numerację
    (ustaw_numer_pasa() wywołane wcześniej). Zwykle wywoływane
    przez maksimum_globalne, które dba o permutacje.

    Strategia: dla każdego włączonego obszaru
      - UDL: dodaj efekt całki
      - Jeśli to pas z tandemem: dodaj NAJGORSZY (max i min) tandemu

    Zwraca słownik:
        S_max - łączny efekt MAX
        S_min - łączny efekt MIN
        opis  - słownik {nazwa: {'udl', 'tandem_max', 'tandem_min'}}
    """
    S_max_total = 0.0
    S_min_total = 0.0
    opis = {}

    for wlaczony, obszar in zip(kombo, obszary):
        if not wlaczony:
            continue

        nazwa = obszar.nazwa()

        # UDL na obszarze
        S_udl = efekt_udl_obszaru(obszar, x_lw, y_lw)
        S_max_total += S_udl
        S_min_total += S_udl
        opis[nazwa] = {'udl': S_udl,
                       'x_lewy': obszar.x_lewy,
                       'x_prawy': obszar.x_prawy}

        # Tandem (jeśli pas z tandemem)
        if obszar.ma_tandem:
            S_t_max, x_t_max, S_t_min, x_t_min = max_min_tandemu_w_pasie(
                obszar, x_lw, y_lw, dx=dx
            )
            S_max_total += S_t_max
            S_min_total += S_t_min
            opis[nazwa]['tandem_max'] = (S_t_max, x_t_max)
            opis[nazwa]['tandem_min'] = (S_t_min, x_t_min)
            opis[nazwa]['q_kolo'] = obszar.q_kolo

    return {'S_max': S_max_total, 'S_min': S_min_total, 'opis': opis}


def maksimum_globalne(obszary, x_lw, y_lw, dx=0.05):
    """
    Liczy globalne maksimum efektu na linii wpływu, iterując po:
      - WSZYSTKICH permutacjach numeracji pasów (3! = 6 dla 3 pasów)
      - WSZYSTKICH kombinacjach włącz/wyłącz obszarów (2^N - 1)

    Zgodnie z PN-EN 1991-2, 4.2.4(2): numerację pasów dobieramy tak,
    żeby uzyskać najbardziej niekorzystny efekt.

    Argumenty:
        obszary - lista ObszarPoprzeczny z typami 'pas' / 'obszar_poz'.
                  Pasy NIE muszą mieć ustawionej numeracji.
        x_lw    - pozycje linii wpływu
        y_lw    - wartości linii wpływu
        dx      - krok przesuwu środka tandemu w pasie

    Zwraca słownik:
        S_max_global, S_min_global
        permutacja_max, kombo_max, opis_max
        permutacja_min, kombo_min, opis_min
        permutacja_max: tuple - dla każdego pasa po kolei mówi jaki ma numer

    Uwaga wydajnościowa: dla N pasów = 3, 4, 5:
      permutacje × kombinacje = 6×16=96, 24×32=768, 120×64=7680
      Dla N=3 (typowy przypadek) jest bardzo szybko.
    """
    from itertools import permutations

    # Wydziel pasy i pozostałe obszary
    indeksy_pasow = [i for i, o in enumerate(obszary) if o.typ == 'pas']
    n_pasow = len(indeksy_pasow)

    # Numery pasów do przypisania: 1, 2, ..., n_pasow
    numery = list(range(1, n_pasow + 1))

    S_max_global = -np.inf
    S_min_global = +np.inf
    najlepsza_max = None  # {'perm', 'kombo', 'opis'}
    najlepsza_min = None

    for permutacja in permutations(numery):
        # Przypisz numery pasów wg tej permutacji
        for idx_pasa, numer in zip(indeksy_pasow, permutacja):
            obszary[idx_pasa].ustaw_numer_pasa(numer)

        # Iteruj po wszystkich kombinacjach włącz/wyłącz
        for kombo in wszystkie_kombinacje_obszarow(obszary):
            wyn = efekt_kombinacji(kombo, obszary, x_lw, y_lw, dx=dx)

            if wyn['S_max'] > S_max_global:
                S_max_global = wyn['S_max']
                najlepsza_max = {
                    'permutacja': permutacja,
                    'kombo': kombo,
                    'opis': wyn['opis'],
                    'numery_pasow': [obszary[i].nr_pasa for i in indeksy_pasow],
                }
            if wyn['S_min'] < S_min_global:
                S_min_global = wyn['S_min']
                najlepsza_min = {
                    'permutacja': permutacja,
                    'kombo': kombo,
                    'opis': wyn['opis'],
                    'numery_pasow': [obszary[i].nr_pasa for i in indeksy_pasow],
                }

    # Przywróć pasom numery z najlepszej permutacji MAX (do dalszej wizualizacji)
    if najlepsza_max:
        for idx_pasa, numer in zip(indeksy_pasow, najlepsza_max['permutacja']):
            obszary[idx_pasa].ustaw_numer_pasa(numer)

    return {
        'S_max_global': S_max_global,
        'S_min_global': S_min_global,
        'najlepsza_max': najlepsza_max,
        'najlepsza_min': najlepsza_min,
    }


# ============================================================
# BUDOWA UKŁADU PASÓW Z DANYCH O JEZDNI
# ============================================================

def buduj_pasy(x_jezdnia_L, x_jezdnia_P, szer_pasa=SZER_PASA,
               obszar_pozostaly_na='lewo'):
    """
    Buduje listę obszarów (pasów + obszar pozostały) wzdłuż przekroju
    poprzecznego jezdni. Pasy są tworzone BEZ numeracji - numerację
    nadaje się dynamicznie podczas iteracji po permutacjach.

    Argumenty:
        x_jezdnia_L  - lewa krawędź jezdni [m]  (w układzie globalnym mostu)
        x_jezdnia_P  - prawa krawędź jezdni [m]
        szer_pasa    - szerokość pojedynczego pasa umownego [m] (3.0)
        obszar_pozostaly_na - 'lewo' / 'prawo' / 'srodek'
                              gdzie umieścić obszar pozostały
                              (3 przypadki wg pracy inżynierskiej)

    Zwraca listę ObszarPoprzeczny w kolejności od lewej do prawej.

    Uwaga o wariancie 'srodek': obszar pozostały jest dzielony na 2 części
    (po połowie z lewej i prawej strony pasów). Razem jest to nadal jeden
    obszar pozostały (z punktu widzenia normy), tylko geometrycznie
    podzielony - dlatego oba kawałki dostają typ 'obszar_poz'.
    """
    szer_jezdni = x_jezdnia_P - x_jezdnia_L
    n_pasow = int(szer_jezdni // szer_pasa)
    szer_obszar_poz = szer_jezdni - n_pasow * szer_pasa

    obszary = []

    if obszar_pozostaly_na == 'lewo':
        if szer_obszar_poz > 1e-6:
            obszary.append(ObszarPoprzeczny('obszar_poz',
                x_jezdnia_L, x_jezdnia_L + szer_obszar_poz))
        x_start = x_jezdnia_L + szer_obszar_poz
        for i in range(n_pasow):
            obszary.append(ObszarPoprzeczny('pas',
                x_start + i*szer_pasa, x_start + (i+1)*szer_pasa))

    elif obszar_pozostaly_na == 'prawo':
        for i in range(n_pasow):
            obszary.append(ObszarPoprzeczny('pas',
                x_jezdnia_L + i*szer_pasa, x_jezdnia_L + (i+1)*szer_pasa))
        if szer_obszar_poz > 1e-6:
            x_start = x_jezdnia_L + n_pasow*szer_pasa
            obszary.append(ObszarPoprzeczny('obszar_poz',
                x_start, x_start + szer_obszar_poz))

    elif obszar_pozostaly_na == 'srodek':
        # Pół obszaru pozostałego na początku, pół na końcu
        poz_polowa = szer_obszar_poz / 2.0
        if poz_polowa > 1e-6:
            obszary.append(ObszarPoprzeczny('obszar_poz',
                x_jezdnia_L, x_jezdnia_L + poz_polowa))
        x_start = x_jezdnia_L + poz_polowa
        for i in range(n_pasow):
            obszary.append(ObszarPoprzeczny('pas',
                x_start + i*szer_pasa, x_start + (i+1)*szer_pasa))
        if poz_polowa > 1e-6:
            x_end = x_start + n_pasow*szer_pasa
            obszary.append(ObszarPoprzeczny('obszar_poz',
                x_end, x_end + poz_polowa))

    else:
        raise ValueError(f"Nieznana wartość obszar_pozostaly_na: {obszar_pozostaly_na}")

    return obszary


# ============================================================
# WIZUALIZACJA
# ============================================================

# Kolory pasów wg numeru (Pas 1 = najsilniejszy = niebieski)
KOLORY_PASOW = {
    1: '#4472C4',   # niebieski (Pas 1, najsilniejszy)
    2: '#70AD47',   # zielony (Pas 2)
    3: '#C00000',   # czerwony (Pas 3)
}
KOLOR_OBSZARU_POZ = '#ED7D31'   # pomarańczowy


def rysuj_panel_przekroj(ax, obszary, x_dzwigary,
                          opis_max=None, tytul=''):
    """
    Rysuje przekrój poprzeczny płyty: pasy + obszar pozostały + dźwigary.
    Jeśli podano opis_max, dorysowuje też tandemy w najgorszej pozycji.
    """
    for o in obszary:
        if o.typ == 'pas' and o.nr_pasa is not None:
            kolor = KOLORY_PASOW.get(o.nr_pasa, '#888888')
            etyk = f'Pas {o.nr_pasa}'
        elif o.typ == 'pas':
            kolor = '#BBBBBB'
            etyk = 'Pas'
        else:
            kolor = KOLOR_OBSZARU_POZ
            etyk = 'obsz. poz.'

        ax.fill_between([o.x_lewy, o.x_prawy], -0.5, 0.5,
                        color=kolor, alpha=0.55,
                        edgecolor='black', linewidth=0.6)
        ax.text((o.x_lewy + o.x_prawy)/2, 0, etyk,
                ha='center', va='center', fontsize=8, weight='bold')

    # Dźwigary jako trójkąty u dołu
    for i, xd in enumerate(x_dzwigary):
        ax.plot(xd, -0.65, 'kv', markersize=12)
        ax.text(xd, -0.95, f'D{i+1}', ha='center', fontsize=9, weight='bold')

    # Tandemy w najgorszej pozycji
    if opis_max:
        for nazwa, inf in opis_max.items():
            if 'tandem_max' in inf:
                S_t, x_t = inf['tandem_max']
                if x_t is not None and abs(S_t) > 1e-6:
                    polowa = ROZSTAW_KOL_POPRZECZNY / 2.0
                    for x_kolo in [x_t - polowa, x_t + polowa]:
                        ax.annotate('', xy=(x_kolo, 0.45),
                                    xytext=(x_kolo, 1.15),
                                    arrowprops=dict(arrowstyle='->',
                                                     color='red', lw=1.8))

    ax.set_xlim(min(x_dzwigary)-0.5, max(x_dzwigary)+0.5)
    ax.set_ylim(-1.3, 1.5)
    ax.set_aspect('equal')
    ax.set_title(tytul, fontsize=10)
    ax.set_xlabel('x [m]', fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_yticks([])


def rysuj_porownanie_3_wariantow(geo, wyniki_3_warianty,
                                   sciezka_zapisu=None):
    """
    4-panelowa figura porównująca 3 warianty obszaru pozostałego.

    Argumenty:
        geo - słownik z kluczami: L_d, x_dzwigary, lw
        wyniki_3_warianty - słownik {'lewo': wyn, 'prawo': wyn, 'srodek': wyn}
                            gdzie wyn = {'obszary', 'wyniki_per_dzwigar'}
                            i wyniki_per_dzwigar = {'R1', 'R2', 'R3': maksimum_globalne}

    Układ paneli:
        A1 A2 A3   <- 3 przekroje (3 warianty, ułożenie dla max R2)
         B          <- 3 słupki obok siebie: porównanie max R1, R2, R3
         C          <- tabela: dla każdego wariantu i każdego dźwigara max/min
    """
    fig = plt.figure(figsize=(16, 11))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.5, 1.3],
                          hspace=0.50, wspace=0.30)

    warianty = ['lewo', 'prawo', 'srodek']
    etykiety_war = {'lewo': 'Wariant A: obszar pozostały po LEWEJ',
                    'prawo': 'Wariant B: obszar pozostały po PRAWEJ',
                    'srodek': 'Wariant C: obszar pozostały po OBU stronach'}

    # ============== RZĄD A: 3 przekroje poprzeczne ==============
    for i, war in enumerate(warianty):
        ax = fig.add_subplot(gs[0, i])
        # Wybierz dźwigar do pokazania (np. R2 - najgorszy)
        wyn_R2 = wyniki_3_warianty[war]['wyniki_per_dzwigar']['R2']
        opis_max = wyn_R2['najlepsza_max']['opis'] if wyn_R2['najlepsza_max'] else None

        # Pasy są w stanie wg ostatniej iteracji - ale dla wizualizacji
        # przekroju chcemy je narysować w numeracji najlepszej dla R2
        obszary = wyniki_3_warianty[war]['obszary']
        # Przywróć numerację z najlepszej max R2
        if wyn_R2['najlepsza_max']:
            indeksy_pasow = [k for k, o in enumerate(obszary) if o.typ == 'pas']
            for idx, numer in zip(indeksy_pasow,
                                    wyn_R2['najlepsza_max']['permutacja']):
                obszary[idx].ustaw_numer_pasa(numer)

        rysuj_panel_przekroj(ax, obszary, geo['x_dzwigary'],
                              opis_max=opis_max,
                              tytul=f'{etykiety_war[war]}\n(numeracja dla max R2)')

    # ============== RZĄD B: porównanie słupków max R ==============
    ax_B = fig.add_subplot(gs[1, :])
    dzwigary = ['R1', 'R2', 'R3']
    x_pos = np.arange(len(dzwigary))
    width = 0.25

    kolory_war = {'lewo': '#4472C4', 'prawo': '#70AD47', 'srodek': '#C00000'}
    odsuniecia = {'lewo': -width, 'prawo': 0, 'srodek': width}

    for war in warianty:
        S_maxy = [wyniki_3_warianty[war]['wyniki_per_dzwigar'][d]['S_max_global']
                  for d in dzwigary]
        bars = ax_B.bar(x_pos + odsuniecia[war], S_maxy, width,
                        label=f'wariant {war}',
                        color=kolory_war[war], edgecolor='black')
        for bar, v in zip(bars, S_maxy):
            h = bar.get_height()
            ax_B.text(bar.get_x() + bar.get_width()/2,
                      h + 8 if h>=0 else h-25,
                      f'{v:+.1f}', ha='center', fontsize=8)

    ax_B.axhline(0, color='black', linewidth=0.6)
    ax_B.set_xticks(x_pos)
    ax_B.set_xticklabels(dzwigary)
    ax_B.set_ylabel('Reakcja S_max [kN]')
    ax_B.set_title('B. Porównanie maksymalnych reakcji dla 3 wariantów obszaru pozostałego')
    ax_B.legend(loc='best', fontsize=9)
    ax_B.grid(True, alpha=0.3, axis='y')

    # ============== RZĄD C: tabela szczegółowa ==============
    ax_C = fig.add_subplot(gs[2, :])
    ax_C.axis('off')

    headers = ['Wariant', 'Dźwigar', 'S_max [kN]', 'Numeracja pasów\n(L→P)', 'S_min [kN]']
    rows = []
    for war in warianty:
        for d in dzwigary:
            wyn = wyniki_3_warianty[war]['wyniki_per_dzwigar'][d]
            nm = wyn['najlepsza_max']
            num_str = '-' if nm is None else \
                      ' / '.join(f'P{n}' for n in nm['numery_pasow'])
            rows.append([
                war,
                d,
                f"{wyn['S_max_global']:+.2f}",
                num_str,
                f"{wyn['S_min_global']:+.2f}",
            ])

    tab = ax_C.table(cellText=rows, colLabels=headers,
                     cellLoc='center', loc='center')
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    tab.scale(1, 1.4)

    # Pogrub maks. wartość R2 w tabeli
    max_R2 = max(wyniki_3_warianty[w]['wyniki_per_dzwigar']['R2']['S_max_global']
                  for w in warianty)
    for i_row, row in enumerate(rows, start=1):  # +1 bo nagłówek
        if row[1] == 'R2' and abs(float(row[2]) - max_R2) < 0.01:
            for col in range(len(headers)):
                tab[(i_row, col)].set_facecolor('#FFD966')

    ax_C.set_title('C. Pełne wyniki: 3 warianty × 3 dźwigary  '
                   '(pogrubione: globalny max R2)',
                   fontsize=11, pad=20)

    fig.suptitle('Krok 1: Płyta pomostu — porównanie wariantów obszaru pozostałego\n'
                 '(z permutacjami numeracji pasów wg PN-EN 1991-2)',
                 fontsize=13, weight='bold', y=0.99)

    if sciezka_zapisu:
        fig.savefig(sciezka_zapisu, dpi=110, bbox_inches='tight')

    return fig


# ============================================================
# TEST MODUŁU
# ============================================================

if __name__ == "__main__":
    print("="*70)
    print("TEST: Płyta poprzeczna — 3 warianty + permutacje pasów")
    print("="*70)

    # Geometria
    L_d = 4.0
    E = 2.1e11
    I = 0.001  # nieistotne dla LW reakcji (są bezwymiarowe)
    n_pkt = 100

    # Dla testu: jezdnia od 0 do 8 m → 2 pasy po 3 m + obszar pozost. 2 m
    # (3 dźwigary: D1=0, D2=4, D3=8)
    x_jezdnia_L, x_jezdnia_P = 0.0, 8.0
    x_dzwigary = [0.0, L_d, 2*L_d]

    print(f"\nGeometria:")
    print(f"  L_d = {L_d} m, jezdnia [{x_jezdnia_L}..{x_jezdnia_P}] m")
    print(f"  Dźwigary: D1={x_dzwigary[0]}, D2={x_dzwigary[1]}, D3={x_dzwigary[2]}")

    # Linie wpływu
    print(f"\nLiczę linie wpływu (MES)...")
    lw = oblicz_linie_wplywu(E, I, L_d, n_punktow=n_pkt)
    suma = lw['R1'] + lw['R2'] + lw['R3']
    print(f"  Walidacja: R1+R2+R3 ∈ [{suma.min():.6f}, {suma.max():.6f}]  ✓")

    geo = {'L_d': L_d, 'x_dzwigary': x_dzwigary, 'lw': lw}

    # ----------------------------------------------------------
    # Iteracja po 3 wariantach obszaru pozostałego
    # ----------------------------------------------------------
    wyniki_3_warianty = {}

    for war in ['lewo', 'prawo', 'srodek']:
        print(f"\n{'─'*70}")
        print(f"WARIANT: obszar pozostały na: {war.upper()}")
        print(f"{'─'*70}")

        obszary = buduj_pasy(x_jezdnia_L=x_jezdnia_L,
                              x_jezdnia_P=x_jezdnia_P,
                              szer_pasa=3.0,
                              obszar_pozostaly_na=war)

        print(f"Obszary (od L do P):")
        for o in obszary:
            print(f"  {o.typ:11s} [{o.x_lewy:5.2f} .. {o.x_prawy:5.2f}] m")

        wyniki_per_dzwigar = {}
        for d in ['R1', 'R2', 'R3']:
            wyn = maksimum_globalne(obszary, lw['XX'], lw[d], dx=0.05)
            wyniki_per_dzwigar[d] = wyn
            nm = wyn['najlepsza_max']
            num_str = '-' if nm is None else \
                      '/'.join(f'P{n}' for n in nm['numery_pasow'])
            print(f"  {d}: S_max = {wyn['S_max_global']:+8.2f} kN  "
                  f"(numeracja: {num_str:10s}), "
                  f"S_min = {wyn['S_min_global']:+8.2f} kN")

        wyniki_3_warianty[war] = {
            'obszary': obszary,
            'wyniki_per_dzwigar': wyniki_per_dzwigar,
        }

    # ----------------------------------------------------------
    # Podsumowanie — który wariant daje globalne maximum?
    # ----------------------------------------------------------
    print(f"\n{'='*70}")
    print("PODSUMOWANIE GLOBALNE")
    print(f"{'='*70}")
    for d in ['R1', 'R2', 'R3']:
        S_maxy = {war: wyniki_3_warianty[war]['wyniki_per_dzwigar'][d]['S_max_global']
                   for war in ['lewo', 'prawo', 'srodek']}
        war_najgorszy = max(S_maxy, key=S_maxy.get)
        print(f"  {d} max globalne = {S_maxy[war_najgorszy]:+8.2f} kN  "
              f"(wariant: {war_najgorszy})")

    # ----------------------------------------------------------
    # Wizualizacja
    # ----------------------------------------------------------
    print(f"\nRysuję porównanie...")
    fig = rysuj_porownanie_3_wariantow(
        geo, wyniki_3_warianty,
        sciezka_zapisu=sciezka_wyniku('plyta_3_warianty.png')
    )
    print("  Zapisano: plyta_3_warianty.png")
