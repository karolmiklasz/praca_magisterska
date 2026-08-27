"""
Moduł: poprzecznica.py
(krok 2 łańcucha obliczeń)

ANALIZA POPRZECZNICY MOSTU
==========================

Schemat statyczny (wg szkicu promotora, rys. 3):

       q_zastępcze [kN/m] — obciążenia ciągłe od reakcji z płyty
       ↓↓↓↓↓↓↓↓↓ ↓↓↓↓↓↓↓↓↓ ↓↓↓↓↓↓↓↓↓ ↓↓↓
   ════════════════════════════════════════
       ▲              ▲              ▲
      D1             D2             D3   ← te same dźwigary co w Kroku 1
       │←───  L_d  ──→│←───  L_d  ──→│

Poprzecznica = belka 2-przęsłowa na 3 dźwigarach (D1, D2, D3).
Te same dźwigary geometrycznie co podpory płyty poprzecznej.

OBCIĄŻENIA — STRATEGIA Z KONSULTACJI Z PROMOTOREM (Wariant 1)
-------------------------------------------------------------
Z Kroku 1 (plyta_poprzeczna.py) mamy dla każdej kombinacji:
    R1_max, R2_max, R3_max - maksymalne reakcje na dźwigarach [kN]

Te reakcje traktujemy jako "obciążenie zastępcze" rozłożone na pasie:
    q_zast = R_max / szer_pasa  [kN/m]

Tym q obciążamy poprzecznicę w obszarze pasa i liczymy MP, Q.

UWAGA: To jest podejście uproszczone, w którym tracimy informację
o tym, z którego konkretnie pasa pochodzi reakcja. Wartość R_max
jest sumaryczna (suma od wszystkich włączonych pasów dla najgorszej
kombinacji w Kroku 1). 

WIELKOŚĆ INTERESUJĄCA
---------------------
MP - moment nad podporą środkową (nad D2) - decydujący o zbrojeniu
      górnym poprzecznicy.

ALTERNATYWY I PERMUTACJE
------------------------
Tak samo jak w Kroku 1:
- Permutacje numeracji pasów (norma wymaga najgorszego ułożenia)
- Kombinacje włącz/wyłącz obszarów (2^N - 1)
- 3 warianty obszaru pozostałego (lewo/prawo/środek)
"""

import konsola_utf8  # noqa: F401  (UTF-8 na konsoli — Windows)
import numpy as np
import matplotlib.pyplot as plt
from itertools import product, permutations

from linie_wplywu_2p import oblicz_linie_wplywu
from sciezki import sciezka_wyniku
from krok1_plyta import (
    ObszarPoprzeczny, buduj_pasy, maksimum_globalne,
    SZER_PASA, UDL_LM1, Q_OSI_LM1, Q_kolo,
    ROZSTAW_KOL_POPRZECZNY, KOLORY_PASOW, KOLOR_OBSZARU_POZ,
    wszystkie_kombinacje_obszarow,
)


# ============================================================
# OBLICZENIE q_zastępczego DLA KAŻDEGO OBSZARU
# ============================================================

def policz_q_zastepcze_dla_obszarow(obszary, lw_plyty, dx=0.05):
    """
    Dla każdego obszaru z listy 'obszary' liczy obciążenie zastępcze q
    pochodzące z reakcji w Kroku 1 (analiza płyty poprzecznej).

    Strategia Wariant 1:
      - Dla każdego pasa z osobna włączamy GO TYLKO i liczymy max reakcję
        na dźwigarach (R1, R2, R3) korzystając z aktualnej numeracji pasów
      - q_pas = (R_max_lokalne) / szerokość pasa
      - Obszar pozostały: tylko UDL, bez tandemu

    Zwraca słownik {nazwa_obszaru: q_zast [kN/m]}.

    UWAGA: zakłada że pasy mają już ustawioną numerację.
    """
    x_lw = lw_plyty['XX']
    wyniki_q = {}

    # Wszystkie kombinacje pojedynczych obszarów aktywnych
    # (każdy obszar testowany OSOBNO)
    for idx, obszar in enumerate(obszary):
        # Włączamy tylko ten jeden obszar
        kombo = tuple(i == idx for i in range(len(obszary)))

        # Liczymy max ze wszystkich linii wpływu (R1, R2, R3)
        from krok1_plyta import efekt_kombinacji
        R_max_dla_obszaru = -np.inf
        for klucz_R in ['R1', 'R2', 'R3']:
            wyn = efekt_kombinacji(kombo, obszary, x_lw, lw_plyty[klucz_R], dx=dx)
            if wyn['S_max'] > R_max_dla_obszaru:
                R_max_dla_obszaru = wyn['S_max']

        # q zastępcze
        q_zast = R_max_dla_obszaru / obszar.szerokosc
        wyniki_q[obszar.nazwa()] = {
            'R_max': R_max_dla_obszaru,
            'q_zast': q_zast,
            'szer': obszar.szerokosc,
        }

    return wyniki_q


# ============================================================
# EFEKT q_zastępczego NA LINII WPŁYWU POPRZECZNICY
# ============================================================

def efekt_q_na_lw_poprzecznicy(obszar, q_zast, x_lw, y_lw):
    """
    Liczy efekt obciążenia ciągłego q_zast w obszarze na linii wpływu y_lw
    poprzecznicy.

        S = q_zast · ∫_{x_lewy}^{x_prawy} η(x) dx

    Argumenty:
        obszar - ObszarPoprzeczny (potrzebne x_lewy, x_prawy)
        q_zast - obciążenie zastępcze [kN/m]
        x_lw, y_lw - linia wpływu poprzecznicy

    Uwaga: linie wpływu MP, QPL, QPR z linie_wplywu.py mają jednostki:
      MP: [m]  (moment od siły jednostkowej)
      Q:  [-]  (siła tnąca od siły jednostkowej)
    Mnożenie razy q [kN/m] dla MP daje [kN·m / m · m] = [kN·m / m] po całce w [m]
    czyli ostatecznie [kN·m].
    """
    mask = (x_lw >= obszar.x_lewy) & (x_lw <= obszar.x_prawy)
    if not np.any(mask):
        return 0.0

    # Dodajemy brzegi z interpolacji
    x_seg = np.concatenate([[obszar.x_lewy], x_lw[mask], [obszar.x_prawy]])
    y_seg = np.concatenate([
        [np.interp(obszar.x_lewy, x_lw, y_lw)],
        y_lw[mask],
        [np.interp(obszar.x_prawy, x_lw, y_lw)],
    ])
    idx = np.argsort(x_seg)
    x_seg, y_seg = x_seg[idx], y_seg[idx]

    calka = np.trapezoid(y_seg, x_seg)
    return q_zast * calka


def efekt_kombinacji_poprzecznicy(kombo, obszary, q_zast_dict,
                                    x_lw, y_lw):
    """
    Dla jednej kombinacji włącz/wyłącz - liczy łączny efekt q na lw.

    Argumenty:
        kombo         - tuple booli, długość = len(obszary)
        obszary       - lista ObszarPoprzeczny
        q_zast_dict   - słownik {nazwa: {'q_zast'}} z policz_q_zastepcze_dla_obszarow
        x_lw, y_lw    - linia wpływu poprzecznicy

    Zwraca słownik:
        S      - efekt łączny
        opis   - słownik {nazwa: {'q_zast', 'wklad'}}
    """
    S = 0.0
    opis = {}
    for wlaczony, obszar in zip(kombo, obszary):
        if not wlaczony:
            continue
        nazwa = obszar.nazwa()
        q = q_zast_dict.get(nazwa, {}).get('q_zast', 0.0)
        wklad = efekt_q_na_lw_poprzecznicy(obszar, q, x_lw, y_lw)
        S += wklad
        opis[nazwa] = {
            'q_zast': q,
            'wklad': wklad,
            'x_lewy': obszar.x_lewy,
            'x_prawy': obszar.x_prawy,
        }
    return {'S': S, 'opis': opis}


# ============================================================
# MAKSIMUM GLOBALNE POPRZECZNICY
# ============================================================

def maksimum_globalne_poprzecznicy(obszary, lw_plyty, lw_poprzeczna,
                                     wielkosc='MP', dx=0.05):
    """
    Liczy globalne max/min wielkości (np. MP) w poprzecznicy,
    iterując po permutacjach numeracji pasów i kombinacjach obszarów.

    Argumenty:
        obszary        - lista ObszarPoprzeczny
        lw_plyty       - linie wpływu PŁYTY (potrzebne do q_zastępczego)
        lw_poprzeczna  - linie wpływu POPRZECZNICY (tu liczymy efekt)
        wielkosc       - klucz w lw_poprzeczna ('MP', 'QPL', 'QPR')
        dx             - krok dla tandemu w Kroku 1

    Uwaga ważna: lw_plyty i lw_poprzeczna to TEN SAM słownik linii wpływu
    (bo schemat statyczny płyty i poprzecznicy jest identyczny -
    belka 2-przęsłowa na 3 podporach). Funkcja przyjmuje je osobno
    dla jasności semantycznej.

    Zwraca słownik:
        S_max_global, S_min_global
        najlepsza_max - {'permutacja', 'kombo', 'q_zast_dict', 'opis', 'numery_pasow'}
        najlepsza_min - jw.
    """
    x_lw = lw_poprzeczna['XX']
    y_lw = lw_poprzeczna[wielkosc]

    indeksy_pasow = [i for i, o in enumerate(obszary) if o.typ == 'pas']
    n_pasow = len(indeksy_pasow)
    numery = list(range(1, n_pasow + 1))

    S_max_global = -np.inf
    S_min_global = +np.inf
    najlepsza_max = None
    najlepsza_min = None

    for permutacja in permutations(numery):
        # Przypisz numery pasów
        for idx_pasa, numer in zip(indeksy_pasow, permutacja):
            obszary[idx_pasa].ustaw_numer_pasa(numer)

        # 1) Policz q_zastępcze dla każdego obszaru (z Kroku 1)
        q_zast_dict = policz_q_zastepcze_dla_obszarow(obszary, lw_plyty, dx=dx)

        # 2) Iteruj po kombinacjach włącz/wyłącz
        for kombo in wszystkie_kombinacje_obszarow(obszary):
            wyn = efekt_kombinacji_poprzecznicy(kombo, obszary, q_zast_dict,
                                                  x_lw, y_lw)

            if wyn['S'] > S_max_global:
                S_max_global = wyn['S']
                najlepsza_max = {
                    'permutacja': permutacja,
                    'kombo': kombo,
                    'q_zast_dict': dict(q_zast_dict),  # kopia
                    'opis': wyn['opis'],
                    'numery_pasow': [obszary[i].nr_pasa for i in indeksy_pasow],
                }
            if wyn['S'] < S_min_global:
                S_min_global = wyn['S']
                najlepsza_min = {
                    'permutacja': permutacja,
                    'kombo': kombo,
                    'q_zast_dict': dict(q_zast_dict),
                    'opis': wyn['opis'],
                    'numery_pasow': [obszary[i].nr_pasa for i in indeksy_pasow],
                }

    # Przywróć numerację do najlepszej max (do wizualizacji)
    if najlepsza_max:
        for idx_pasa, numer in zip(indeksy_pasow, najlepsza_max['permutacja']):
            obszary[idx_pasa].ustaw_numer_pasa(numer)

    return {
        'S_max_global': S_max_global,
        'S_min_global': S_min_global,
        'najlepsza_max': najlepsza_max,
        'najlepsza_min': najlepsza_min,
        'wielkosc': wielkosc,
    }


# ============================================================
# WIZUALIZACJA
# ============================================================

def rysuj_poprzecznica(obszary, lw_poprzeczna, wyniki_MP,
                         L_d, x_dzwigary, sciezka_zapisu=None):
    """
    3-panelowa wizualizacja poprzecznicy:
      A: schemat statyczny - belka z obciążeniami zastępczymi q
         (kombinacja MIN - najgorszy moment ujemny nad D2)
      B: linia wpływu MP (moment nad D2)
      C: tabela: q_zastępcze dla każdego pasa + wkład do MP_min

    UWAGA: dla MP nad podporą środkową w belce 2-przęsłowej, linia wpływu
    jest ZAWSZE UJEMNA dla obciążeń skierowanych w dół. Czyli interesuje
    nas MP_min (największy co do wartości bezwzględnej moment ujemny),
    który jest decydujący o zbrojeniu górnym poprzecznicy.
    """
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.3, 1.5, 1.2], hspace=0.45)

    # Dla MP wybieramy najlepszą_min (najgorszy moment projektowy)
    nm = wyniki_MP['najlepsza_min']
    MP_decyzyjne = wyniki_MP['S_min_global']

    # ============== PANEL A: SCHEMAT Z OBCIĄŻENIAMI ==============
    ax_A = fig.add_subplot(gs[0])

    # Belka jako linia
    x_min_p = min(x_dzwigary) - 0.5
    x_max_p = max(x_dzwigary) + 0.5
    ax_A.plot([x_dzwigary[0], x_dzwigary[-1]], [0, 0],
              'k-', linewidth=3)

    # Dźwigary jako trójkąty
    for i, xd in enumerate(x_dzwigary):
        ax_A.plot(xd, -0.05, 'kv', markersize=18)
        ax_A.text(xd, -0.25, f'D{i+1}', ha='center', fontsize=11, weight='bold')

    if nm:
        kombo = nm['kombo']

        max_q = max((abs(v.get('q_zast', 0))
                      for v in nm['q_zast_dict'].values()), default=1.0)
        skala_q = 0.7 / max_q if max_q > 0 else 1.0

        for wlaczony, obszar in zip(kombo, obszary):
            if not wlaczony:
                continue
            nazwa = obszar.nazwa()
            q = nm['q_zast_dict'].get(nazwa, {}).get('q_zast', 0.0)
            h_strzalka = q * skala_q

            if obszar.typ == 'pas' and obszar.nr_pasa:
                kolor = KOLORY_PASOW.get(obszar.nr_pasa, '#888888')
            else:
                kolor = KOLOR_OBSZARU_POZ

            ax_A.fill_between([obszar.x_lewy, obszar.x_prawy], 0, h_strzalka,
                              color=kolor, alpha=0.4, edgecolor=kolor)

            n_kresek = max(3, int((obszar.x_prawy - obszar.x_lewy) / 0.3))
            for x_kr in np.linspace(obszar.x_lewy + 0.05,
                                       obszar.x_prawy - 0.05, n_kresek):
                ax_A.annotate('', xy=(x_kr, 0.02),
                              xytext=(x_kr, h_strzalka),
                              arrowprops=dict(arrowstyle='->',
                                              color=kolor, lw=1.2))

            ax_A.text((obszar.x_lewy + obszar.x_prawy)/2,
                       h_strzalka + 0.08,
                       f'q={q:.1f} kN/m\n{nazwa}',
                       ha='center', fontsize=8, weight='bold')

        ax_A.text(x_dzwigary[1], -0.45,
                  f'MP_min = {MP_decyzyjne:+.2f} kN·m\n'
                  f'(decyzyjny dla zbrojenia górnego nad D2)',
                  ha='center', fontsize=10,
                  bbox=dict(boxstyle='round', facecolor='#FFD966',
                            edgecolor='black'))

    ax_A.set_xlim(x_min_p, x_max_p)
    ax_A.set_ylim(-0.7, 1.3)
    ax_A.set_aspect('equal')
    ax_A.set_title('A. Poprzecznica — schemat z obciążeniami zastępczymi q  '
                   '(kombinacja MIN — najgorszy moment projektowy)',
                   fontsize=11)
    ax_A.set_xlabel('x [m]')
    ax_A.set_yticks([])
    ax_A.grid(True, alpha=0.3, axis='x')

    # ============== PANEL B: LINIA WPŁYWU MP ==============
    ax_B = fig.add_subplot(gs[1])
    ax_B.plot(lw_poprzeczna['XX'], lw_poprzeczna['MP'], 'b-', linewidth=1.5)
    ax_B.fill_between(lw_poprzeczna['XX'], lw_poprzeczna['MP'], 0,
                       alpha=0.15, color='blue')
    ax_B.axhline(0, color='black', linewidth=0.6)

    for i, xd in enumerate(x_dzwigary):
        ax_B.axvline(xd, color='gray', linestyle='--', linewidth=0.5)
        ax_B.text(xd, ax_B.get_ylim()[1]*0.05, f'D{i+1}',
                  ha='center', fontsize=9, color='gray')

    if nm:
        for wlaczony, obszar in zip(nm['kombo'], obszary):
            if not wlaczony:
                continue
            if obszar.typ == 'pas' and obszar.nr_pasa:
                kolor = KOLORY_PASOW.get(obszar.nr_pasa, '#888888')
            else:
                kolor = KOLOR_OBSZARU_POZ
            ax_B.axvspan(obszar.x_lewy, obszar.x_prawy,
                         alpha=0.15, color=kolor)

    ax_B.set_xlabel('x [m]')
    ax_B.set_ylabel('Rzędna η_MP [m]')
    ax_B.set_title('B. Linia wpływu momentu nad podporą środkową MP '
                   '(zacienione = obszary aktywne w kombinacji MIN)',
                   fontsize=11)
    ax_B.grid(True, alpha=0.3)

    # ============== PANEL C: TABELA WYNIKÓW ==============
    ax_C = fig.add_subplot(gs[2])
    ax_C.axis('off')

    headers = ['Obszar', 'Typ', 'Szer. [m]', 'R_max z Kroku 1 [kN]',
               'q_zast = R/szer [kN/m]', 'Włączony w MIN?', 'Wkład do MP_min [kN·m]']
    rows = []
    if nm:
        for wlaczony, obszar in zip(nm['kombo'], obszary):
            nazwa = obszar.nazwa()
            q_inf = nm['q_zast_dict'].get(nazwa, {})
            R_max = q_inf.get('R_max', 0.0)
            q_zast = q_inf.get('q_zast', 0.0)
            wklad = nm['opis'].get(nazwa, {}).get('wklad', 0.0) if wlaczony else 0.0
            rows.append([
                nazwa,
                obszar.typ,
                f'{obszar.szerokosc:.2f}',
                f'{R_max:+.2f}',
                f'{q_zast:+.2f}',
                '✓' if wlaczony else '—',
                f'{wklad:+.2f}' if wlaczony else '—',
            ])
        rows.append(['', '', '', '', '', 'SUMA MP_min:',
                     f'{MP_decyzyjne:+.2f}'])

    tab = ax_C.table(cellText=rows, colLabels=headers,
                     cellLoc='center', loc='center')
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    tab.scale(1, 1.4)
    if rows:
        for col in range(len(headers)):
            tab[(len(rows), col)].set_facecolor('#FFD966')
            tab[(len(rows), col)].set_text_props(weight='bold')

    ax_C.set_title('C. Wkład poszczególnych obszarów do MP_min '
                   '(decyzyjnego dla wymiarowania)',
                   fontsize=11, pad=15)

    perm_str = ' / '.join(f'P{n}' for n in nm['numery_pasow']) if nm else '—'
    fig.suptitle(f'Krok 2: Poprzecznica — analiza momentu nad D2 '
                 f'(numeracja pasów L→P: {perm_str})',
                 fontsize=13, weight='bold', y=0.99)

    if sciezka_zapisu:
        fig.savefig(sciezka_zapisu, dpi=110, bbox_inches='tight')

    return fig


# ============================================================
# TEST MODUŁU
# ============================================================

if __name__ == "__main__":
    print("="*70)
    print("KROK 2: Poprzecznica — analiza MP")
    print("="*70)

    # Geometria (taka sama jak w Kroku 1)
    L_d = 4.0
    E = 2.1e11
    I = 0.001
    n_pkt = 100

    x_jezdnia_L, x_jezdnia_P = 0.0, 8.0
    x_dzwigary = [0.0, L_d, 2*L_d]

    print(f"\nGeometria:")
    print(f"  L_d = {L_d} m, jezdnia [{x_jezdnia_L}..{x_jezdnia_P}] m")
    print(f"  Dźwigary: D1={x_dzwigary[0]}, D2={x_dzwigary[1]}, D3={x_dzwigary[2]}")

    # Linie wpływu - tu schemat statyczny poprzecznicy = schemat płyty
    # więc to ten sam słownik dla obu
    print(f"\nLiczę linie wpływu (MES, te same dla płyty i poprzecznicy)...")
    lw = oblicz_linie_wplywu(E, I, L_d, n_punktow=n_pkt)
    print(f"  Walidacja R1+R2+R3 = "
          f"[{(lw['R1']+lw['R2']+lw['R3']).min():.6f}, "
          f"{(lw['R1']+lw['R2']+lw['R3']).max():.6f}]  ✓")

    # ----------------------------------------------------------
    # Iteracja po 3 wariantach obszaru pozostałego
    # ----------------------------------------------------------
    wyniki_3w = {}
    for war in ['lewo', 'prawo', 'srodek']:
        print(f"\n{'─'*70}")
        print(f"WARIANT: obszar pozostały na {war.upper()}")
        print(f"{'─'*70}")

        obszary = buduj_pasy(x_jezdnia_L=x_jezdnia_L,
                              x_jezdnia_P=x_jezdnia_P,
                              szer_pasa=3.0,
                              obszar_pozostaly_na=war)

        # MP - moment nad podporą D2 (linia wpływu lw['MP'])
        wyn_MP = maksimum_globalne_poprzecznicy(
            obszary, lw_plyty=lw, lw_poprzeczna=lw,
            wielkosc='MP', dx=0.05
        )

        nm = wyn_MP['najlepsza_max']
        num_str = ' / '.join(f'P{n}' for n in nm['numery_pasow']) if nm else '-'
        print(f"  MP_max = {wyn_MP['S_max_global']:+8.2f} kN·m  "
              f"(numeracja: {num_str})")
        print(f"  MP_min = {wyn_MP['S_min_global']:+8.2f} kN·m")
        if nm:
            print(f"  Aktywne obszary i ich q:")
            for wlaczony, o in zip(nm['kombo'], obszary):
                if wlaczony:
                    q_inf = nm['q_zast_dict'].get(o.nazwa(), {})
                    print(f"    {o.nazwa():12s}: q = {q_inf.get('q_zast', 0):+.2f} kN/m "
                          f"(z R_max = {q_inf.get('R_max', 0):+.2f} kN, "
                          f"szer = {o.szerokosc:.2f} m)")

        wyniki_3w[war] = {'obszary': obszary, 'wyn_MP': wyn_MP}

    # ----------------------------------------------------------
    # Podsumowanie
    # ----------------------------------------------------------
    print(f"\n{'='*70}")
    print("PODSUMOWANIE — MP_min (decyzyjne) dla 3 wariantów")
    print(f"{'='*70}")
    print("Uwaga: linia wpływu MP jest ujemna - interesuje nas MP_min")
    print("(największy co do wartości bezwzględnej moment nad D2,")
    print("decydujący o zbrojeniu górnym poprzecznicy)\n")
    for war, w in wyniki_3w.items():
        print(f"  {war:8s}: MP_min = {w['wyn_MP']['S_min_global']:+8.2f} kN·m  "
              f"(MP_max = {w['wyn_MP']['S_max_global']:+8.2f} kN·m)")

    # Najgorszy = najmniejsze MP_min (największe |MP|)
    war_najgorszy = min(wyniki_3w, key=lambda w: wyniki_3w[w]['wyn_MP']['S_min_global'])
    print(f"\n  ★ Globalne MP_min = {wyniki_3w[war_najgorszy]['wyn_MP']['S_min_global']:+.2f} kN·m"
          f"  (wariant: {war_najgorszy})")

    # ----------------------------------------------------------
    # Wizualizacja najgorszego wariantu
    # ----------------------------------------------------------
    print(f"\nRysuję wizualizację dla wariantu '{war_najgorszy}' (najgorszy)...")
    fig = rysuj_poprzecznica(
        obszary=wyniki_3w[war_najgorszy]['obszary'],
        lw_poprzeczna=lw,
        wyniki_MP=wyniki_3w[war_najgorszy]['wyn_MP'],
        L_d=L_d, x_dzwigary=x_dzwigary,
        sciezka_zapisu=sciezka_wyniku('poprzecznica_test.png')
    )
    print("  Zapisano: poprzecznica_test.png")
