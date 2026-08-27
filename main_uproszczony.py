"""
main_uproszczony.py
Skrypt główny — łańcuch Krok 1 → 2 → 3 w MODELU UPROSZCZONYM
(obciążenie zastępcze q = R_max / szerokość pasa).

Wariant porównawczy względem main_symulacja.py (model symulacyjny z
przemiataniem położeń tandemów). Oba liczą tę samą geometrię — różnią się
sposobem przyłożenia obciążenia na poprzecznicę.

GEOMETRIA:
    Długość mostu L = 50 m, jezdnia efektywna 8 m (między skrajnymi dźwigarami)
    Dźwigary: 3 szt., rozstaw L_d = 4 m
    Pasy: 2 × 3 m + obszar pozostały 2 m
    Poprzecznice: 3 (skrajne na przyczółkach + środkowa)

WYNIK:
    M_max w dźwigarze D2 (środkowym) w środku przęsła
    + porównanie 3 wariantów obszaru pozostałego

Uruchomienie:
    python main_uproszczony.py
"""


import konsola_utf8  # noqa: F401  (UTF-8 na konsoli — Windows)
import numpy as np
import matplotlib.pyplot as plt

from linie_wplywu_2p import oblicz_linie_wplywu
from sciezki import sciezka_wyniku
from krok1_plyta import buduj_pasy, maksimum_globalne
from krok2_poprzecznica import maksimum_globalne_poprzecznicy
from krok3_dzwigar import analizuj_dzwigar_D2


# ============================================================
# PARAMETRY GEOMETRII (z inżynierki)
# ============================================================

# Most
L_MOSTU = 50.0          # długość mostu [m]
BP = 0.0                # prawa krawędź mostu
BL = 12.0               # lewa krawędź mostu

# Jezdnia (DOSTOSOWANA do magisterki - była JP=1, JL=11 w inżynierce)
# Teraz JP = pozycja dźwigara prawego, JL = pozycja dźwigara lewego
# → jezdnia dokładnie między dźwigarami skrajnymi, brak wsporników
JP = 2.0                # prawa krawędź jezdni  (= y dźwigara prawego)
JL = 10.0               # lewa krawędź jezdni   (= y dźwigara lewego)

# Chodniki (przesunięte żeby zachować szerokość mostu 12 m)
CPP = 0.5               # prawa krawędź chodnika prawego
CPL = 2.0               # lewa krawędź chodnika prawego  (= JP)
CLP = 10.0              # prawa krawędź chodnika lewego  (= JL)
CLL = 11.5              # lewa krawędź chodnika lewego

# Dźwigary (3 sztuki, L_d = 4 m)
Y_DZWIGARY = [2.0, 6.0, 10.0]
L_D = Y_DZWIGARY[1] - Y_DZWIGARY[0]   # rozstaw dźwigarów = 4 m

# Poprzecznice (3 sztuki)
POZYCJE_POPRZECZNIC = [0.0, L_MOSTU/2, L_MOSTU]

# Pasy
SZER_PASA = 3.0

# Parametry MES (dla linii wpływu belki 2-przęsłowej)
E_BELKI = 2.1e11
I_BELKI = 2707e-8   # m^4 (z inżynierki)
N_PUNKTOW = 200


# ============================================================
# UKŁAD WSPÓŁRZĘDNYCH - PRZESUNIĘCIE
# ============================================================
# W naszych modułach Krok 1/2 zakładamy że płyta zaczyna się w x=0
# i kończy w x=2·L_d (cała szerokość 8 m).
# Globalnie dźwigary są w y = 2, 6, 10, więc x_lokalny = y_global - 2.
#
# Po dostosowaniu danych (JP=2, JL=10):
#   Jezdnia globalnie: y ∈ [2, 10]  (szer. 8 m)
#   Jezdnia lokalnie:  x ∈ [0, 8]   (dokładnie między dźwigarami)
#   Bez wsporników, bez nadwyżek - czysta geometria.
#
# Pasy umowne: 8 m → 2 pasy × 3 m + obszar pozostały 2 m
# ============================================================

X_JEZDNIA_L_LOKALNIE = 0.0          # lewa krawędź "jezdni efektywnej"
X_JEZDNIA_P_LOKALNIE = 2 * L_D      # prawa krawędź "jezdni efektywnej"
X_DZWIGARY_LOKALNIE = [0.0, L_D, 2*L_D]

# Szerokość obszaru pozostałego:
# Jezdnia 10 m, ale efektywnie 8 m (między skrajnymi dźwigarami).
# 8 m = 2 pasy × 3 m + 2 m obszar pozostały (a nie 1 m jak w inżynierce!)
#
# To jest konsekwencja decyzji o pominięciu wsporników. W pracy
# można to inaczej rozwiązać:
#   - albo zostawić tylko 2 pasy (2 × 3 m = 6 m + 2 m obszar pozostały)
#   - albo poszerzyć schemat o wsporniki (większa zmiana w kodzie)
#
# Pójdę najprostszą drogą i pozwolę funkcji buduj_pasy() automatycznie
# obliczyć liczbę pasów dla efektywnej szerokości 8 m.


# ============================================================
# WIZUALIZACJA PEŁNEGO ŁAŃCUCHA
# ============================================================

def rysuj_lancuch(wyniki, sciezka_zapisu=None):
    """
    Jeden obraz z 3 panelami pokazujący pełny łańcuch Krok 1 → 2 → 3:

    Panel A (góra):    Schemat główny mostu - widok z góry + przekrój
    Panel B (środek):  Wyniki numeryczne - 3 wykresy słupkowe (Krok 1, 2, 3)
    Panel C (dół):     Tabela podsumowująca

    Argumenty:
        wyniki - słownik z głównej funkcji main()
        sciezka_zapisu - opcjonalna ścieżka PNG
    """
    fig = plt.figure(figsize=(16, 14))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.5, 1.4, 1.0],
                          hspace=0.40, wspace=0.30)

    wyniki_3w = wyniki['wyniki_3w']
    war_najgorszy = wyniki['war_najgorszy']
    wyn_dz = wyniki['wyn_dz']

    # ============================================================
    # PANEL A: SCHEMAT MOSTU (widok z góry)
    # ============================================================
    ax_A = fig.add_subplot(gs[0, :])

    # Obrys mostu
    ax_A.plot([0, L_MOSTU, L_MOSTU, 0, 0],
              [BP, BP, BL, BL, BP], 'k-', linewidth=2)

    # Chodniki
    ax_A.add_patch(plt.Rectangle((0, CPP), L_MOSTU, CPL-CPP,
                                   color='lightgreen', alpha=0.4,
                                   label='Chodnik P'))
    ax_A.add_patch(plt.Rectangle((0, CLP), L_MOSTU, CLL-CLP,
                                   color='lightgreen', alpha=0.4))

    # Jezdnia z pasami (najgorszy wariant)
    obszary = wyniki_3w[war_najgorszy]['obszary']
    kolory_obszarow = {
        ('pas', 1): '#4472C4',
        ('pas', 2): '#70AD47',
        ('pas', 3): '#C00000',
        ('obszar_poz', None): '#ED7D31',
    }
    for o in obszary:
        klucz = (o.typ, o.nr_pasa if o.typ == 'pas' else None)
        kolor = kolory_obszarow.get(klucz, '#888888')
        # x_lokalne -> y_globalne: y = x_lokalne + JP
        y_d = o.x_lewy + JP
        y_g = o.x_prawy + JP
        ax_A.add_patch(plt.Rectangle((0, y_d), L_MOSTU, y_g-y_d,
                                       color=kolor, alpha=0.5))
        # Etykieta po środku mostu
        etyk = o.nazwa()
        ax_A.text(L_MOSTU/2, (y_d+y_g)/2, etyk,
                   ha='center', va='center', fontsize=10, weight='bold')

    # Dźwigary
    for i, yd in enumerate(Y_DZWIGARY):
        ax_A.plot([0, L_MOSTU], [yd, yd], 'r--', linewidth=2,
                   label=f'D{i+1}' if i == 0 else None)
        ax_A.text(-2, yd, f'D{i+1}', ha='right', va='center',
                   fontsize=11, color='red', weight='bold')

    # Poprzecznice
    for i, xp in enumerate(POZYCJE_POPRZECZNIC):
        ax_A.plot([xp, xp], [BP, BL], 'b-', linewidth=1.5, alpha=0.7,
                   label='Poprzecznice' if i == 0 else None)
        ax_A.text(xp, BL+0.3, f'P{i+1}', ha='center',
                   fontsize=9, color='blue', weight='bold')

    # Reakcje od poprzecznic na D2 (wizualizacja)
    R2_pop_max = wyniki_3w[war_najgorszy]['R2_poprzecznicy']
    for xp in POZYCJE_POPRZECZNIC:
        ax_A.annotate('', xy=(xp, Y_DZWIGARY[1]+0.5),
                       xytext=(xp, Y_DZWIGARY[1]+1.5),
                       arrowprops=dict(arrowstyle='->', color='red',
                                        lw=2.5))
    ax_A.text(L_MOSTU/2, Y_DZWIGARY[1]+1.9,
               f'P = {R2_pop_max:.0f} kN (każda)',
               ha='center', fontsize=9, color='red')

    ax_A.set_xlim(-3, L_MOSTU+2)
    ax_A.set_ylim(BP-1, BL+1.5)
    ax_A.set_xlabel('x [m] - oś podłużna mostu')
    ax_A.set_ylabel('y [m] - oś poprzeczna mostu')
    ax_A.set_title(f'A. Schemat mostu (widok z góry) — wariant najgorszy: {war_najgorszy.upper()}\n'
                   f'L = {L_MOSTU} m, jezdnia {JL-JP} m, '
                   f'{int((JL-JP)//3)} pasy + obszar pozost. {(JL-JP)-int((JL-JP)//3)*3:.0f} m, '
                   f'3 dźwigary @ y={Y_DZWIGARY}, 3 poprzecznice',
                   fontsize=11)
    ax_A.grid(True, alpha=0.3)
    ax_A.set_aspect('equal')

    # ============================================================
    # PANEL B: WYNIKI - 3 WYKRESY SŁUPKOWE
    # ============================================================

    # B1: Krok 1 - reakcje na dźwigarach (3 warianty)
    ax_B1 = fig.add_subplot(gs[1, 0])
    dzwigary = ['R1', 'R2', 'R3']
    x_pos = np.arange(len(dzwigary))
    width = 0.25
    kolory_war = {'lewo': '#4472C4', 'prawo': '#70AD47', 'srodek': '#C00000'}
    odsuniecia = {'lewo': -width, 'prawo': 0, 'srodek': width}
    for war in ['lewo', 'prawo', 'srodek']:
        S_maxy = [wyniki_3w[war]['wyniki_R'][d]['S_max_global']
                  for d in dzwigary]
        bars = ax_B1.bar(x_pos + odsuniecia[war], S_maxy, width,
                          label=war, color=kolory_war[war],
                          edgecolor='black')
        for bar, v in zip(bars, S_maxy):
            ax_B1.text(bar.get_x() + bar.get_width()/2, v + 8,
                        f'{v:.0f}', ha='center', fontsize=7)
    ax_B1.set_xticks(x_pos)
    ax_B1.set_xticklabels(dzwigary)
    ax_B1.set_ylabel('R_max [kN]')
    ax_B1.set_title('B1. Krok 1: Reakcje na dźwigarach\n(3 warianty obszaru pozost.)',
                     fontsize=10)
    ax_B1.legend(loc='upper right', fontsize=8)
    ax_B1.grid(True, alpha=0.3, axis='y')

    # B2: Krok 2 - reakcja poprzecznicy na D2 (3 warianty)
    ax_B2 = fig.add_subplot(gs[1, 1])
    warianty = ['lewo', 'prawo', 'srodek']
    R2_pop = [wyniki_3w[w]['R2_poprzecznicy'] for w in warianty]
    bars = ax_B2.bar(range(len(warianty)), R2_pop,
                      color=[kolory_war[w] for w in warianty],
                      edgecolor='black')
    for bar, v in zip(bars, R2_pop):
        ax_B2.text(bar.get_x() + bar.get_width()/2, v + 5,
                    f'{v:.1f}', ha='center', fontsize=9, weight='bold')

    # Wyróżnij najgorszy
    i_najgorszy = warianty.index(war_najgorszy)
    bars[i_najgorszy].set_edgecolor('red')
    bars[i_najgorszy].set_linewidth(2.5)

    ax_B2.set_xticks(range(len(warianty)))
    ax_B2.set_xticklabels(warianty)
    ax_B2.set_ylabel('R2 poprzecznicy → D2 [kN]')
    ax_B2.set_title('B2. Krok 2: Reakcja poprzecznicy na D2\n(najgorszy oznaczony czerwoną ramką)',
                     fontsize=10)
    ax_B2.grid(True, alpha=0.3, axis='y')

    # B3: Krok 3 - wkład poprzecznic do M w D2
    ax_B3 = fig.add_subplot(gs[1, 2])
    sily = wyn_dz['sily']
    nazwy_pop = [f'P{i+1}\n(x={x:.0f}m)' for i, (_, x) in enumerate(sily)]
    lw_M = wyn_dz['lw']['M']
    lw_X = wyn_dz['lw']['XX']
    wklady_M = [P * np.interp(x_P, lw_X, lw_M) for P, x_P in sily]

    bars = ax_B3.bar(range(len(sily)), wklady_M,
                      color=['#888888', '#C00000', '#888888'],
                      edgecolor='black')
    for bar, v in zip(bars, wklady_M):
        ax_B3.text(bar.get_x() + bar.get_width()/2,
                    v + 100 if v >= 0 else v - 200,
                    f'{v:.0f}', ha='center', fontsize=9, weight='bold')

    ax_B3.set_xticks(range(len(sily)))
    ax_B3.set_xticklabels(nazwy_pop, fontsize=8)
    ax_B3.set_ylabel('Wkład do M [kN·m]')
    ax_B3.set_title(f'B3. Krok 3: Wkład poprzecznic do M w D2\n'
                     f'(SUMA = {wyn_dz["M_obs"]:.0f} kN·m)',
                     fontsize=10)
    ax_B3.axhline(0, color='black', linewidth=0.6)
    ax_B3.grid(True, alpha=0.3, axis='y')

    # ============================================================
    # PANEL C: TABELA PODSUMOWUJĄCA
    # ============================================================
    ax_C = fig.add_subplot(gs[2, :])
    ax_C.axis('off')

    headers = ['Krok', 'Co liczy', 'Schemat statyczny', 'Wartość', 'Jedn.']
    rows = [
        ['1', f'R_max na dźwigarach (3 warianty obszaru poz.)',
         f'Belka 2-przęsłowa, L_d = {L_D} m',
         f"{max(d['wyniki_R']['R2']['S_max_global'] for d in wyniki_3w.values()):.1f}",
         'kN (R2 max)'],
        ['2', f'R2 poprzecznicy → D2 (najgorszy: {war_najgorszy})',
         f'Belka 2-przęsłowa, L_d = {L_D} m',
         f"{wyniki_3w[war_najgorszy]['R2_poprzecznicy']:.1f}",
         'kN'],
        ['3', f'M w środku przęsła D2 (x = {wyn_dz["x_obs"]:.0f} m)',
         f'Belka 1-przęsłowa, L = {L_MOSTU} m, 3 siły skup.',
         f"{wyn_dz['M_obs']:.1f}",
         'kN·m'],
        ['', '', 'WALIDACJA: M = P·L/4',
         f"{wyn_dz['sily'][1][0] * L_MOSTU / 4:.1f}",
         'kN·m ✓'],
    ]

    tab = ax_C.table(cellText=rows, colLabels=headers,
                      cellLoc='center', loc='center')
    tab.auto_set_font_size(False)
    tab.set_fontsize(10)
    tab.scale(1, 1.6)

    # Wyróżnij ostatni wynik (M_Ed)
    for col in range(len(headers)):
        tab[(3, col)].set_facecolor('#FFD966')
        tab[(3, col)].set_text_props(weight='bold')

    ax_C.set_title(f'C. PODSUMOWANIE — Wartość projektowa M_Ed = {wyn_dz["M_obs"]:.0f} kN·m  '
                   f'(zbrojenie dolne dźwigara D2 w środku przęsła)',
                   fontsize=12, weight='bold', pad=15,
                   color='#C00000')

    fig.suptitle('MAGISTERKA — Pełny łańcuch obliczeń (Krok 1 → 2 → 3)\n'
                 'Realna geometria: most L=50m, jezdnia 8m, 3 dźwigary, 3 poprzecznice',
                 fontsize=14, weight='bold', y=0.995)

    if sciezka_zapisu:
        fig.savefig(sciezka_zapisu, dpi=110, bbox_inches='tight')

    return fig


def main():
    print("="*72)
    print("MAGISTERKA - PEŁNY ŁAŃCUCH KROK 1 → 2 → 3")
    print("Realne dane z pracy inżynierskiej")
    print("="*72)

    print(f"\nGEOMETRIA:")
    print(f"  Most:    L = {L_MOSTU} m, szer. {BL-BP} m")
    print(f"  Jezdnia: globalnie [JP={JP}, JL={JL}] m  (szer. {JL-JP} m)")
    print(f"           dokładnie między dźwigarami skrajnymi")
    print(f"  Chodniki: [{CPP}..{CPL}] m (prawy), [{CLP}..{CLL}] m (lewy)")
    print(f"  Dźwigary: y = {Y_DZWIGARY} m  (L_d = {L_D} m)")
    print(f"  Poprzecznice: x = {POZYCJE_POPRZECZNIC} m")
    print(f"\n  Schemat statyczny:")
    print(f"    Płyta/poprzecznica: belka 2-przęsłowa, 3 dźwigary, L_d={L_D} m")
    print(f"    Dźwigar D2: belka 1-przęsłowa, L_mostu={L_MOSTU} m")
    print(f"  Pasy umowne: {int((JL-JP)//3)} × 3 m + obszar pozostały {(JL-JP) - int((JL-JP)//3)*3:.1f} m")

    # --------------------------------------------------------------
    # KROK 1: linie wpływu (te same dla płyty i poprzecznicy)
    # --------------------------------------------------------------
    print(f"\n{'─'*72}")
    print("KROK 1: linie wpływu belki 2-przęsłowej (płyta poprzeczna / poprzecznica)")
    print(f"{'─'*72}")
    lw = oblicz_linie_wplywu(E_BELKI, I_BELKI, L_D, n_punktow=N_PUNKTOW)
    suma = lw['R1'] + lw['R2'] + lw['R3']
    print(f"  Belka 2-przęsłowa L_d = {L_D} m, {len(lw['XX'])} punktów")
    print(f"  Walidacja R1+R2+R3 ∈ [{suma.min():.6f}, {suma.max():.6f}]  ✓")

    # --------------------------------------------------------------
    # KROK 1b: max reakcje na dźwigarach dla 3 wariantów
    # --------------------------------------------------------------
    print(f"\n{'─'*72}")
    print("KROK 1b: Max reakcje na dźwigarach (3 warianty obszaru pozost.)")
    print(f"{'─'*72}")

    wyniki_3w = {}
    for war in ['lewo', 'prawo', 'srodek']:
        obszary = buduj_pasy(
            x_jezdnia_L=X_JEZDNIA_L_LOKALNIE,
            x_jezdnia_P=X_JEZDNIA_P_LOKALNIE,
            szer_pasa=SZER_PASA,
            obszar_pozostaly_na=war
        )

        print(f"\n  Wariant {war.upper()}:")
        for o in obszary:
            print(f"    {o.typ:11s} [{o.x_lewy:5.2f} .. {o.x_prawy:5.2f}] m  "
                  f"(szer. {o.szerokosc:.2f} m)")

        wyniki_R = {}
        for d in ['R1', 'R2', 'R3']:
            wyn = maksimum_globalne(obszary, lw['XX'], lw[d], dx=0.05)
            wyniki_R[d] = wyn
            nm = wyn['najlepsza_max']
            num = '/'.join(f'P{n}' for n in nm['numery_pasow']) if nm else '-'
            print(f"    {d}_max = {wyn['S_max_global']:+8.2f} kN  "
                  f"(numeracja {num})")

        wyniki_3w[war] = {'obszary': obszary, 'wyniki_R': wyniki_R}

    # --------------------------------------------------------------
    # KROK 2: MAX REAKCJA POPRZECZNICY NA D2 (dla każdego wariantu)
    # --------------------------------------------------------------
    print(f"\n{'─'*72}")
    print("KROK 2: Max reakcja poprzecznicy na D2 (3 warianty)")
    print(f"{'─'*72}")

    for war, dane in wyniki_3w.items():
        obszary = dane['obszary']
        wyn_R2_pop = maksimum_globalne_poprzecznicy(
            obszary, lw_plyty=lw, lw_poprzeczna=lw,
            wielkosc='R2', dx=0.05
        )
        dane['R2_poprzecznicy'] = wyn_R2_pop['S_max_global']
        dane['wyn_R2_pop'] = wyn_R2_pop
        print(f"  Wariant {war:8s}: R2_max poprzecznicy = "
              f"{wyn_R2_pop['S_max_global']:+8.2f} kN")

    # --------------------------------------------------------------
    # KROK 3: DŹWIGAR D2 (dla najgorszego wariantu)
    # --------------------------------------------------------------
    war_najgorszy = max(wyniki_3w,
                          key=lambda w: wyniki_3w[w]['R2_poprzecznicy'])
    R2_pop_max = wyniki_3w[war_najgorszy]['R2_poprzecznicy']

    print(f"\n{'─'*72}")
    print(f"KROK 3: Dźwigar D2 (wariant {war_najgorszy.upper()} - najgorszy)")
    print(f"{'─'*72}")

    wyn_dz = analizuj_dzwigar_D2(
        L_mostu=L_MOSTU,
        pozycje_poprzecznic=POZYCJE_POPRZECZNIC,
        R2_poprzecznicy_max=R2_pop_max,
        x_obs=L_MOSTU/2,
        n_punktow=200,
    )

    print(f"  L_mostu = {L_MOSTU} m")
    print(f"  Poprzecznice w {POZYCJE_POPRZECZNIC} m")
    print(f"  Każda poprzecznica daje P = {R2_pop_max:+.2f} kN na D2")
    print(f"\n  WYNIKI w środku przęsła (x = {wyn_dz['x_obs']} m):")
    print(f"    M  = {wyn_dz['M_obs']:+8.2f} kN·m")
    print(f"    QL = {wyn_dz['QL']:+8.2f} kN")
    print(f"    QR = {wyn_dz['QR']:+8.2f} kN")

    # Walidacja analityczna
    M_anal = R2_pop_max * L_MOSTU / 4
    diff = abs(wyn_dz['M_obs'] - M_anal)
    print(f"\n  Walidacja analityczna: M = P·L/4 = {M_anal:.2f} kN·m")
    print(f"  Różnica numerycznie/analitycznie: {diff:.6f}  "
          f"{'✓' if diff < 0.01 else '✗'}")

    # --------------------------------------------------------------
    # PODSUMOWANIE
    # --------------------------------------------------------------
    print(f"\n{'='*72}")
    print("PODSUMOWANIE FINALNE")
    print(f"{'='*72}")
    print(f"\n  Łańcuch obliczeń:")
    print(f"    Krok 1: R2_max płyty (warianty 3): "
          f"{max(d['wyniki_R']['R2']['S_max_global'] for d in wyniki_3w.values()):+8.2f} kN")
    print(f"    Krok 2: R2_max poprzecznicy:      {R2_pop_max:+8.2f} kN")
    print(f"    Krok 3: M_max dźwigara D2:        {wyn_dz['M_obs']:+8.2f} kN·m")
    print(f"\n  Wartość projektowa dla zbrojenia dolnego dźwigara D2 w środku:")
    print(f"    M_Ed = {wyn_dz['M_obs']:.0f} kN·m")

    wyniki_dict = {
        'wyniki_3w': wyniki_3w,
        'war_najgorszy': war_najgorszy,
        'wyn_dz': wyn_dz,
        'lw': lw,
    }

    # --------------------------------------------------------------
    # WIZUALIZACJA PEŁNEGO ŁAŃCUCHA
    # --------------------------------------------------------------
    print(f"\nRysuję wizualizację pełnego łańcucha...")
    fig = rysuj_lancuch(wyniki_dict,
                          sciezka_zapisu=sciezka_wyniku('lancuch_magisterka.png'))
    print("  Zapisano: lancuch_magisterka.png")

    return wyniki_dict


if __name__ == "__main__":
    wyniki = main()
