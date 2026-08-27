"""
Moduł: dzwigar.py
(krok 3 łańcucha obliczeń)

ANALIZA DŹWIGARA GŁÓWNEGO (1-przęsłowego)
==========================================

Schemat statyczny:

        P_P1     P_P2     P_P3       ← reakcje od poprzecznic
         ↓        ↓        ↓
    ════════════════════════════════
    ▲                                ▲
   PrzL                            PrzP
   x=0    x_P2=L/2                  x=L=50m
    │←──────── L_mostu ─────────→│

Dźwigar = belka 1-przęsłowa swobodnie podparta, L = 50 m.
3 poprzecznice:
    P1 (x = 0)    - skrajna lewa, NAD podporą - moment od niej = 0
    P2 (x = L/2)  - środkowa     - generuje maksymalny moment
    P3 (x = L)    - skrajna prawa, NAD podporą - moment od niej = 0

---------
Dla każdej poprzecznicy bierzemy reakcję na D2 z analizy Kroku 2
(maksimum_globalne_poprzecznicy z wielkosc='R2'). Wszystkie 3 poprzecznice
dostają to samo q_zastępcze z Kroku 1, więc ich reakcje na D2 są takie same.

W praktyce dla dźwigara D2 z 3 poprzecznicami:
    M_dźwigara(L/2) = P_P2 · L/4
gdzie P_P2 = R2_max_poprzecznicy.

WIELKOŚĆ INTERESUJĄCA
---------------------
M w środku przęsła (x = L/2) - moment maksymalny, decydujący o
zbrojeniu dolnym dźwigara w środku.

Q przy podporze - dla wymiarowania na ścinanie.

"""

import konsola_utf8  # noqa: F401  (UTF-8 na konsoli — Windows)
import numpy as np
import matplotlib.pyplot as plt

from linie_wplywu_2p import oblicz_linie_wplywu
from sciezki import sciezka_wyniku
from linie_wplywu_1p import linie_wplywu_belka_1p
from krok1_plyta import buduj_pasy
from krok2_poprzecznica import maksimum_globalne_poprzecznicy


# ============================================================
# EFEKT SIŁY SKUPIONEJ NA LW DŹWIGARA
# ============================================================

def efekt_sily_skupionej(P, x_P, x_lw, y_lw):
    """
    Efekt siły skupionej P w pozycji x_P na linii wpływu η(x).

    S = P · η(x_P)

    Jeśli x_P jest poza belką, zwraca 0 (siła nad podporą lub poza).
    """
    if x_P < x_lw[0] or x_P > x_lw[-1]:
        return 0.0
    eta = np.interp(x_P, x_lw, y_lw)
    return P * eta


def efekt_sil_skupionych(sily, x_lw, y_lw):
    """
    Łączny efekt N sił skupionych na linii wpływu.

    Argumenty:
        sily - lista par (P, x_P) - wartości i pozycje sił
        x_lw, y_lw - linia wpływu dźwigara

    Zwraca słownik:
        S - łączny efekt
        wklady - lista wkładów poszczególnych sił
    """
    wklady = []
    S = 0.0
    for P, x_P in sily:
        wklad = efekt_sily_skupionej(P, x_P, x_lw, y_lw)
        wklady.append({'P': P, 'x_P': x_P, 'wklad': wklad})
        S += wklad
    return {'S': S, 'wklady': wklady}


# ============================================================
# ANALIZA DŹWIGARA D2
# ============================================================

def analizuj_dzwigar_D2(L_mostu, pozycje_poprzecznic,
                          R2_poprzecznicy_max,
                          x_obs=None, n_punktow=200):
    """
    Liczy moment i siły tnące w dźwigarze D2 (środkowym) od reakcji
    poprzecznic.

    Argumenty:
        L_mostu               - długość mostu (= długość dźwigara) [m]
        pozycje_poprzecznic   - lista pozycji poprzecznic wzdłuż mostu [m]
        R2_poprzecznicy_max   - max reakcja poprzecznicy na D2 z Kroku 2 [kN]
                                (każda poprzecznica daje tę samą reakcję,
                                bo wszystkie mają to samo q_zastępcze)
        x_obs                 - punkt obserwacji momentu (domyślnie L/2)
        n_punktow             - rozdzielczość siatki linii wpływu

    Zwraca słownik:
        lw          - linie wpływu dźwigara
        sily        - lista par (P, x_P) - faktyczne siły obciążające dźwigar
        M_obs       - moment w x_obs (suma wkładów)
        wklady_M    - lista wkładów do M z poszczególnych poprzecznic
        QL, QR      - siły tnące tuż na lewo/prawo od x_obs
    """
    if x_obs is None:
        x_obs = L_mostu / 2

    # Linie wpływu dźwigara
    lw = linie_wplywu_belka_1p(L=L_mostu, x_obs=x_obs, n_punktow=n_punktow)

    # Siły od poprzecznic - każda daje tę samą reakcję
    sily = [(R2_poprzecznicy_max, x_P) for x_P in pozycje_poprzecznic]

    # Moment w punkcie x_obs
    wyn_M = efekt_sil_skupionych(sily, lw['XX'], lw['M'])

    # Siły tnące tuż na lewo i prawo od x_obs
    wyn_QL = efekt_sil_skupionych(sily, lw['XX'], lw['QL'])
    wyn_QR = efekt_sil_skupionych(sily, lw['XX'], lw['QR'])

    return {
        'lw': lw,
        'L_mostu': L_mostu,
        'x_obs': x_obs,
        'pozycje_poprzecznic': pozycje_poprzecznic,
        'R2_poprzecznicy': R2_poprzecznicy_max,
        'sily': sily,
        'M_obs': wyn_M['S'],
        'wklady_M': wyn_M['wklady'],
        'QL': wyn_QL['S'],
        'QR': wyn_QR['S'],
    }


# ============================================================
# WIZUALIZACJA
# ============================================================

def rysuj_dzwigar(wyn_dz, sciezka_zapisu=None):
    """
    4-panelowa wizualizacja dźwigara:
      A: schemat dźwigara z siłami i wykres momentu
      B: linia wpływu M w x_obs
      C: linie wpływu Q (lewa/prawa od x_obs)
      D: tabela: każda poprzecznica + jej wkład do M, QL, QR
    """
    fig = plt.figure(figsize=(14, 11))
    gs = fig.add_gridspec(4, 1, height_ratios=[1.3, 1.1, 1.1, 1.2],
                          hspace=0.45)

    lw = wyn_dz['lw']
    L = wyn_dz['L_mostu']
    x_obs = wyn_dz['x_obs']
    sily = wyn_dz['sily']

    # ============== PANEL A: SCHEMAT DŹWIGARA Z SIŁAMI ==============
    ax_A = fig.add_subplot(gs[0])

    # Belka
    ax_A.plot([0, L], [0, 0], 'k-', linewidth=3)

    # Podpory na przyczółkach
    for x_p, etyk in [(0, 'PrzL'), (L, 'PrzP')]:
        ax_A.plot(x_p, -0.08, 'kv', markersize=18)
        ax_A.text(x_p, -0.25, etyk, ha='center', fontsize=10, weight='bold')

    # Siły od poprzecznic
    P_max = max(abs(P) for P, _ in sily) if sily else 1.0
    skala = 0.6 / P_max if P_max > 0 else 1.0

    for i, (P, x_P) in enumerate(sily):
        h = abs(P) * skala
        # Strzałka w dół
        ax_A.annotate('', xy=(x_P, 0.05),
                      xytext=(x_P, 0.05 + h),
                      arrowprops=dict(arrowstyle='->',
                                       color='blue', lw=2.5))
        # Etykieta (powyżej strzałki)
        etyk_pop = f'P{i+1}'
        ax_A.text(x_P, 0.05 + h + 0.05,
                  f'{etyk_pop}: {P:.0f} kN\n@ x={x_P:.0f}m',
                  ha='center', fontsize=8,
                  bbox=dict(boxstyle='round', facecolor='lightblue',
                            edgecolor='blue'))

    # Punkt obserwacji M
    ax_A.axvline(x_obs, color='red', linestyle=':', linewidth=1, alpha=0.5)

    # Wartość momentu w boksie - pod belką
    ax_A.text(L/2, -0.55,
              f'M(x_obs={x_obs:.0f}m) = {wyn_dz["M_obs"]:.1f} kN·m   |   '
              f'QL = {wyn_dz["QL"]:.1f} kN   |   '
              f'QR = {wyn_dz["QR"]:.1f} kN',
              ha='center', fontsize=10, weight='bold',
              bbox=dict(boxstyle='round', facecolor='#FFD966',
                        edgecolor='black'))

    ax_A.set_xlim(-3, L+3)
    ax_A.set_ylim(-0.85, 1.4)
    # Bez aspect='equal' - belka 50m jest za długa do narysowania proporcjonalnie
    ax_A.set_title(f'A. Dźwigar D2 — schemat z siłami od poprzecznic '
                   f'(L = {L:.0f} m)', fontsize=11)
    ax_A.set_xlabel('x [m]')
    ax_A.set_yticks([])
    ax_A.grid(True, alpha=0.3, axis='x')

    # ============== PANEL B: LINIA WPŁYWU M ==============
    ax_B = fig.add_subplot(gs[1])
    ax_B.plot(lw['XX'], lw['M'], 'b-', linewidth=1.5, label='η_M')
    ax_B.fill_between(lw['XX'], lw['M'], 0, alpha=0.15, color='blue')
    ax_B.axhline(0, color='black', linewidth=0.6)

    # Markery sił
    for i, (P, x_P) in enumerate(sily):
        eta_M_P = np.interp(x_P, lw['XX'], lw['M'])
        ax_B.plot(x_P, eta_M_P, 'r^', markersize=10)
        ax_B.annotate(f'P{i+1}',
                      xy=(x_P, eta_M_P),
                      xytext=(x_P + 1, eta_M_P + 1),
                      fontsize=9, color='red')

    # x_obs
    ax_B.axvline(x_obs, color='red', linestyle=':', linewidth=1, alpha=0.5)

    ax_B.set_xlabel('Pozycja siły jednostkowej [m]')
    ax_B.set_ylabel('Rzędna η_M [m]')
    ax_B.set_title(f'B. Linia wpływu momentu w punkcie x_obs = {x_obs} m  '
                   f'(max η_M = {lw["M"].max():.2f} m)',
                   fontsize=11)
    ax_B.grid(True, alpha=0.3)

    # ============== PANEL C: LINIE WPŁYWU Q ==============
    ax_C = fig.add_subplot(gs[2])
    ax_C.plot(lw['XX'], lw['QL'], 'g-', linewidth=1.5,
              label='η_QL (lewa od x_obs)')
    ax_C.plot(lw['XX'], lw['QR'], 'r-', linewidth=1.5,
              label='η_QR (prawa od x_obs)')
    ax_C.axhline(0, color='black', linewidth=0.6)
    ax_C.axvline(x_obs, color='gray', linestyle=':', linewidth=1)

    # Markery sił
    for i, (P, x_P) in enumerate(sily):
        eta_QL = np.interp(x_P, lw['XX'], lw['QL'])
        eta_QR = np.interp(x_P, lw['XX'], lw['QR'])
        ax_C.plot(x_P, eta_QL, 'g^', markersize=8)
        ax_C.plot(x_P, eta_QR, 'rv', markersize=8)

    ax_C.set_xlabel('Pozycja siły jednostkowej [m]')
    ax_C.set_ylabel('Rzędna η_Q [-]')
    ax_C.set_title('C. Linie wpływu sił tnących Q na lewo i prawo od x_obs',
                   fontsize=11)
    ax_C.legend(loc='best', fontsize=9)
    ax_C.grid(True, alpha=0.3)

    # ============== PANEL D: TABELA WKŁADÓW ==============
    ax_D = fig.add_subplot(gs[3])
    ax_D.axis('off')

    headers = ['Poprzecznica', 'x [m]', 'P [kN]', 'η_M w x',
               'Wkład do M [kN·m]', 'Wkład do QL [kN]', 'Wkład do QR [kN]']
    rows = []
    for i, (P, x_P) in enumerate(sily):
        eta_M = np.interp(x_P, lw['XX'], lw['M'])
        eta_QL = np.interp(x_P, lw['XX'], lw['QL'])
        eta_QR = np.interp(x_P, lw['XX'], lw['QR'])
        rows.append([
            f'P{i+1}',
            f'{x_P:.1f}',
            f'{P:+.2f}',
            f'{eta_M:+.4f}',
            f'{P * eta_M:+.2f}',
            f'{P * eta_QL:+.2f}',
            f'{P * eta_QR:+.2f}',
        ])
    rows.append(['', '', '', 'SUMA:',
                 f'{wyn_dz["M_obs"]:+.2f}',
                 f'{wyn_dz["QL"]:+.2f}',
                 f'{wyn_dz["QR"]:+.2f}'])

    tab = ax_D.table(cellText=rows, colLabels=headers,
                     cellLoc='center', loc='center')
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    tab.scale(1, 1.5)

    for col in range(len(headers)):
        tab[(len(rows), col)].set_facecolor('#FFD966')
        tab[(len(rows), col)].set_text_props(weight='bold')

    ax_D.set_title('D. Wkład poszczególnych poprzecznic do M, QL, QR',
                   fontsize=11, pad=15)

    fig.suptitle('Krok 3: Dźwigar D2 — analiza M i Q  '
                 '(belka 1-przęsłowa, siły skupione od poprzecznic)',
                 fontsize=13, weight='bold', y=0.995)

    if sciezka_zapisu:
        fig.savefig(sciezka_zapisu, dpi=110, bbox_inches='tight')

    return fig


# ============================================================
# TEST MODUŁU - PEŁNY ŁAŃCUCH KROK 1 → 2 → 3
# ============================================================

if __name__ == "__main__":
    print("="*70)
    print("KROK 3: Dźwigar D2 — pełny łańcuch obliczeń")
    print("="*70)

    # ----------------------------------------------------------
    # GEOMETRIA
    # ----------------------------------------------------------
    # Płyta poprzeczna i poprzecznica: belka 2-przęsłowa, L_d = 4 m
    L_d = 4.0
    E = 2.1e11
    I = 0.001

    # Dźwigar: belka 1-przęsłowa, L_mostu = 50 m
    L_mostu = 50.0

    # 3 poprzecznice: skrajne (x=0, x=L) + środkowa (x=L/2)
    pozycje_poprzecznic = [0.0, L_mostu/2, L_mostu]

    print(f"\nGeometria:")
    print(f"  Płyta poprzeczna: 2 przęsła × {L_d} m (jezdnia 8 m, 2 pasy)")
    print(f"  Dźwigar D2: belka 1-przęsłowa, L = {L_mostu} m")
    print(f"  Poprzecznice w pozycjach: {pozycje_poprzecznic}")

    # ----------------------------------------------------------
    # KROK 1: LINIE WPŁYWU PŁYTY POPRZECZNEJ
    # ----------------------------------------------------------
    print(f"\n┌─ Krok 1: Linie wpływu płyty i poprzecznicy ─┐")
    lw_2p = oblicz_linie_wplywu(E, I, L_d, n_punktow=100)
    print(f"│  Belka 2-przęsłowa, {len(lw_2p['XX'])} punktów  ✓")

    # ----------------------------------------------------------
    # KROK 2: MAX REAKCJA POPRZECZNICY NA D2
    # ----------------------------------------------------------
    print(f"\n┌─ Krok 2: Max reakcja poprzecznicy na D2 ─┐")

    # Liczymy dla wariantu SRODEK (najgorszego z Kroku 1)
    obszary = buduj_pasy(x_jezdnia_L=0.0, x_jezdnia_P=8.0,
                          szer_pasa=3.0, obszar_pozostaly_na='srodek')

    # R2 - reakcja poprzecznicy na D2
    wyn_R2 = maksimum_globalne_poprzecznicy(
        obszary, lw_plyty=lw_2p, lw_poprzeczna=lw_2p,
        wielkosc='R2', dx=0.05
    )

    R2_poprzecznicy = wyn_R2['S_max_global']
    print(f"│  R2_max poprzecznicy = {R2_poprzecznicy:+.2f} kN")
    print(f"│  (najgorsza kombinacja obciążeń poprzecznicy)")

    nm = wyn_R2['najlepsza_max']
    if nm:
        print(f"│  Aktywne obszary:")
        for w, o in zip(nm['kombo'], obszary):
            if w:
                q = nm['q_zast_dict'].get(o.nazwa(), {}).get('q_zast', 0)
                print(f"│    {o.nazwa():12s}: q = {q:+.2f} kN/m")

    # ----------------------------------------------------------
    # KROK 3: DŹWIGAR D2
    # ----------------------------------------------------------
    print(f"\n┌─ Krok 3: Dźwigar D2 ─┐")

    wyn_dz = analizuj_dzwigar_D2(
        L_mostu=L_mostu,
        pozycje_poprzecznic=pozycje_poprzecznic,
        R2_poprzecznicy_max=R2_poprzecznicy,
        x_obs=L_mostu/2,
        n_punktow=200,
    )

    print(f"│  Każda poprzecznica daje siłę P = {R2_poprzecznicy:.2f} kN na D2")
    print(f"│  Siły obciążające dźwigar:")
    for i, (P, x_P) in enumerate(wyn_dz['sily']):
        eta_M = np.interp(x_P, wyn_dz['lw']['XX'], wyn_dz['lw']['M'])
        print(f"│    P{i+1}: P = {P:+.2f} kN  @ x = {x_P:5.1f} m  →  "
              f"η_M = {eta_M:+.4f} m  →  wkład M = {P*eta_M:+.2f} kN·m")

    print(f"│")
    print(f"│  WYNIKI w x_obs = {wyn_dz['x_obs']} m:")
    print(f"│    M  = {wyn_dz['M_obs']:+.2f} kN·m")
    print(f"│    QL = {wyn_dz['QL']:+.2f} kN  (tuż na lewo od x_obs)")
    print(f"│    QR = {wyn_dz['QR']:+.2f} kN  (tuż na prawo od x_obs)")

    # ----------------------------------------------------------
    # WALIDACJA ANALITYCZNA
    # ----------------------------------------------------------
    print(f"\n┌─ Walidacja analityczna ─┐")
    # Dla 3 poprzecznic w (0, L/2, L) na belce 1-przęsłowej:
    # Tylko środkowa daje moment: M_max = P · L/4
    M_anal = R2_poprzecznicy * L_mostu / 4
    print(f"│  Analitycznie M = P · L/4 = {R2_poprzecznicy:.2f} · {L_mostu}/4")
    print(f"│             = {M_anal:.2f} kN·m")
    print(f"│  Numerycznie M = {wyn_dz['M_obs']:.2f} kN·m")
    diff = abs(wyn_dz['M_obs'] - M_anal)
    print(f"│  Różnica: {diff:.6f} kN·m  "
          f"{'✓' if diff < 0.01 else '✗ BŁĄD!'}")

    # ----------------------------------------------------------
    # WIZUALIZACJA
    # ----------------------------------------------------------
    print(f"\nRysuję wizualizację...")
    fig = rysuj_dzwigar(wyn_dz,
                         sciezka_zapisu=sciezka_wyniku('dzwigar_test.png'))
    print("  Zapisano: dzwigar_test.png")
