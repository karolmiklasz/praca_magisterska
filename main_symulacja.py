"""
Moduł: main_symulacja.py
Pełny łańcuch SYMULACYJNY + porównanie z modelem
uproszczonym (q = R_max/szer) z main.py.

ŁAŃCUCH:
    linie wpływu poprzecznicy (2-przęsłowa, L_d)
        │
        ├── Krok 2 (symulacja): MP_min, MP_max poprzecznicy   [krok2_symulacja]
        │      + wykres momentu M(x) poprzecznicy                      [wykres_momentu_poprzecznicy]
        │
        └── R2_max poprzecznicy → Krok 3 (symulacja):          [krok3_symulacja]
               M_max dźwigara D2 = R2_max · L/4

Geometria spójna z main_symulacja.py:
    most L = 50 m, jezdnia efektywna 8 m (2 pasy + obszar pozostały),
    dźwigary co L_d = 4 m, poprzecznice w x = 0, 25, 50 m.

Uruchomienie:
    python main_symulacja.py
"""

import konsola_utf8  # noqa: F401  (UTF-8 na konsoli — Windows)
import numpy as np

from linie_wplywu_2p import oblicz_linie_wplywu
from sciezki import sciezka_wyniku
from krok1_plyta import buduj_pasy
from krok2_symulacja import (
    obwiednia_deterministyczna, symuluj_mc, rysuj_symulacja,
)
from krok3_symulacja import symuluj_dzwigar, rysuj_dzwigar_symulacja
from wykres_momentu_poprzecznicy import rysuj_wykres_momentu
# model uproszczony (do porównania)
from krok2_poprzecznica import maksimum_globalne_poprzecznicy


# ============================================================
# PARAMETRY
# ============================================================
L_MOSTU = 50.0
POZYCJE_POPRZECZNIC = [0.0, L_MOSTU / 2, L_MOSTU]
L_D = 4.0
E_BELKI, I_BELKI, N_PKT = 2.1e11, 0.001, 800
X_JEZDNIA_L, X_JEZDNIA_P = 0.0, 8.0
X_DZWIGARY = [0.0, L_D, 2 * L_D]
WARIANTY = ['lewo', 'prawo', 'srodek']
N_MC = 3000


def _global_po_wariantach(lw, wielkosc, kierunek):
    """
    Iteruje po wariantach obszaru pozostałego i zwraca skrajną wartość
    (kierunek='min' lub 'max') wraz z obszarami i obwiednią dla niej.
    """
    najlepszy = (np.inf if kierunek == 'min' else -np.inf, None, None, None)
    for war in WARIANTY:
        obszary = buduj_pasy(x_jezdnia_L=X_JEZDNIA_L, x_jezdnia_P=X_JEZDNIA_P,
                             szer_pasa=3.0, obszar_pozostaly_na=war)
        obw = obwiednia_deterministyczna(obszary, lw['XX'], lw[wielkosc], dx=0.05)
        wart = obw['S_min_global'] if kierunek == 'min' else obw['S_max_global']
        lepszy = (wart < najlepszy[0]) if kierunek == 'min' else (wart > najlepszy[0])
        if lepszy:
            najlepszy = (wart, war, obszary, obw)
    return najlepszy


def main():
    print("=" * 74)
    print("ŁAŃCUCH SYMULACYJNY (Krok 2 → wykres momentu → Krok 3) + porównanie")
    print("=" * 74)
    print(f"Most L = {L_MOSTU} m, jezdnia {X_JEZDNIA_P-X_JEZDNIA_L} m, "
          f"dźwigary co {L_D} m, poprzecznice w {POZYCJE_POPRZECZNIC} m")

    lw = oblicz_linie_wplywu(E_BELKI, I_BELKI, L_D, n_punktow=N_PKT)
    suma = lw['R1'] + lw['R2'] + lw['R3']
    print(f"Linie wpływu: walidacja R1+R2+R3 ∈ "
          f"[{suma.min():.6f}, {suma.max():.6f}] ✓\n")

    # --------------------------------------------------------
    # KROK 2 (symulacja): MP poprzecznicy
    # --------------------------------------------------------
    print("── KROK 2 (symulacja): moment poprzecznicy MP ──")
    MP_min, war_min, obszary_min, obw_MP = _global_po_wariantach(lw, 'MP', 'min')
    print(f"  MP_min (decyzyjny) = {MP_min:+8.2f} kN·m  (wariant {war_min})")

    # --------------------------------------------------------
    # KROK 2: R2 poprzecznicy (siła na dźwigar)
    # --------------------------------------------------------
    R2_max, war_R2, obszary_R2, obw_R2 = _global_po_wariantach(lw, 'R2', 'max')
    print(f"  R2_max poprzecznicy = {R2_max:+8.2f} kN     (wariant {war_R2})")

    # --------------------------------------------------------
    # KROK 3 (symulacja): dźwigar
    # --------------------------------------------------------
    print("\n── KROK 3 (symulacja): dźwigar D2 ──")
    wyn_dz = symuluj_dzwigar(
        L_mostu=L_MOSTU, pozycje_poprzecznic=POZYCJE_POPRZECZNIC,
        obszary=obszary_R2, lw_poprzeczna=lw, n_mc=N_MC, seed=1)
    print(f"  M_max dźwigara = R2_max · L/4 = {R2_max:.2f} · {wyn_dz['eta_M_obs']:.2f}"
          f" = {wyn_dz['M_max']:.1f} kN·m")
    print(f"  Q_max przy podporze = {wyn_dz['Q_max']:.1f} kN")

    # --------------------------------------------------------
    # PORÓWNANIE z modelem uproszczonym (q = R_max/szer)
    # --------------------------------------------------------
    print("\n── PORÓWNANIE: model uproszczony (q=R_max/szer) ↔ symulacja ──")
    # stary model: MP poprzecznicy i R2 poprzecznicy z maksimum_globalne_poprzecznicy
    old_MP_min = np.inf
    old_R2_max = -np.inf
    for war in WARIANTY:
        obszary = buduj_pasy(X_JEZDNIA_L, X_JEZDNIA_P, 3.0, war)
        wMP = maksimum_globalne_poprzecznicy(obszary, lw, lw, wielkosc='MP', dx=0.05)
        wR2 = maksimum_globalne_poprzecznicy(obszary, lw, lw, wielkosc='R2', dx=0.05)
        old_MP_min = min(old_MP_min, wMP['S_min_global'])
        old_R2_max = max(old_R2_max, wR2['S_max_global'])
    old_M_dz = old_R2_max * (L_MOSTU / 4)

    naglowek = f"  {'Wielkość':28s}{'uproszczony':>14s}{'symulacja':>14s}{'różnica':>12s}"
    print(naglowek)
    print("  " + "-" * (len(naglowek) - 2))
    for opis, stare, nowe, jed in [
        ('MP_min poprzecznicy', old_MP_min, MP_min, 'kN·m'),
        ('R2_max poprzecznicy', old_R2_max, R2_max, 'kN'),
        ('M_max dźwigara D2', old_M_dz, wyn_dz['M_max'], 'kN·m'),
    ]:
        roznica = 100 * (nowe - stare) / stare if stare != 0 else float('nan')
        print(f"  {opis:28s}{stare:>14.1f}{nowe:>14.1f}{roznica:>+11.1f}%   [{jed}]")

    # --------------------------------------------------------
    # FIGURY
    # --------------------------------------------------------
    print("\nGeneruję figury...")
    probki_MP = symuluj_mc(obszary_min, lw['XX'], lw['MP'], n_mc=N_MC, seed=1)
    obw_MP_v = obwiednia_deterministyczna(obszary_min, lw['XX'], lw['MP'], dx=0.05)
    rysuj_symulacja(obszary_min, lw, 'MP', obw_MP_v, probki_MP,
                    L_d=L_D, x_dzwigary=X_DZWIGARY,
                    sciezka_zapisu=sciezka_wyniku('poprzecznica_symulacja.png'))
    print("  poprzecznica_symulacja.png")

    rysuj_wykres_momentu(obszary_min, lw, obw_MP_v['najlepszy_min'], X_DZWIGARY,
                 M_lw_D2=MP_min,
                 sciezka_zapisu=sciezka_wyniku('poprzecznica_moment.png'))
    print("  poprzecznica_moment.png")

    rysuj_dzwigar_symulacja(wyn_dz, sciezka_zapisu=sciezka_wyniku('dzwigar_symulacja.png'))
    print("  dzwigar_symulacja.png")

    # --------------------------------------------------------
    # PODSUMOWANIE
    # --------------------------------------------------------
    print(f"\n{'='*74}")
    print("WARTOŚCI PROJEKTOWE (model symulacyjny)")
    print(f"{'='*74}")
    print(f"  Poprzecznica:  M_Ed (hogging nad D2) = {MP_min:+.1f} kN·m")
    print(f"  Dźwigar D2:    M_Ed (przęsło)        = {wyn_dz['M_max']:+.1f} kN·m")
    print(f"                 V_Ed (podpora)        = {wyn_dz['Q_max']:+.1f} kN")

    return {
        'MP_min': MP_min, 'R2_max': R2_max,
        'M_dzwigar': wyn_dz['M_max'], 'Q_dzwigar': wyn_dz['Q_max'],
        'porownanie': {'old_MP_min': old_MP_min, 'old_R2_max': old_R2_max,
                       'old_M_dz': old_M_dz},
    }


if __name__ == "__main__":
    main()
