"""
Moduł: krok3_symulacja.py
(rozszerzenie Kroku 3)

SYMULACJA DŹWIGARA GŁÓWNEGO D2 — propagacja rozkładu R2
========================================================

ŁAŃCUCH SYMULACJI (Krok 2 → Krok 3)
-----------------------------------
Każda realizacja ruchu na POPRZECZNICY daje reakcję R2 na podporze
środkowej D2 (siłę przekazaną na dźwigar). 

DŹWIGAR = belka 1-przęsłowa, L = L_mostu, 3 poprzecznice w x = 0, L/2, L.
Linia wpływu momentu w środku przęsła:
    η_M(x) = x·(L-x)/L,   η_M(0)=η_M(L)=0,   η_M(L/2)=L/4
Dlatego do momentu w środku wkład daje TYLKO poprzecznica środkowa:
    M(L/2) = R2_środkowej · η_M(L/2) = R2_środkowej · L/4
Poprzecznice skrajne leżą nad podporami (η_M = 0) — nie obciążają momentu.

Siła tnąca przy podporze od pojedynczej siły środkowej:  Q = R2 / 2.
"""

import konsola_utf8  # noqa: F401  (UTF-8 na konsoli — Windows)
import numpy as np
import matplotlib.pyplot as plt

from linie_wplywu_2p import oblicz_linie_wplywu
from sciezki import sciezka_wyniku
from krok1_plyta import buduj_pasy
from linie_wplywu_1p import linie_wplywu_belka_1p
from krok2_symulacja import obwiednia_deterministyczna, symuluj_mc


# ============================================================
# SYMULACJA DŹWIGARA
# ============================================================

def symuluj_dzwigar(L_mostu, pozycje_poprzecznic, obszary, lw_poprzeczna,
                    x_obs=None, n_punktow_dz=200, n_mc=3000, dx=0.05, seed=1):
    """
    Symulacja momentu w środku przęsła dźwigara D2 przez propagację rozkładu
    reakcji R2 poprzecznicy (z Kroku 2) na 1-przęsłową linię wpływu dźwigara.

    Argumenty:
        L_mostu             - długość dźwigara [m]
        pozycje_poprzecznic - lista pozycji poprzecznic wzdłuż mostu [m]
        obszary             - lista ObszarPoprzeczny (przekrój poprzeczny)
        lw_poprzeczna       - linie wpływu poprzecznicy (słownik z 'R2')
        x_obs               - punkt obserwacji momentu (domyślnie L/2)
        n_mc                - liczba losowań Monte Carlo
        dx                  - krok tandemu w obwiedni deterministycznej

    Zwraca słownik:
        lw_dz, x_obs, eta_M_obs
        R2_max, R2_probki          - reakcja poprzecznicy (z Kroku 2)
        M_max, M_probki            - moment dźwigara (= R2 · η_M_obs)
        Q_max                      - siła tnąca przy podporze (= R2_max / 2)
        wklady_pozycje             - η_M w pozycjach poprzecznic (pokazuje, że
                                     skrajne dają 0)
    """
    if x_obs is None:
        x_obs = L_mostu / 2.0

    # 1) Rozkład R2 poprzecznicy = siła przekazana na dźwigar (z Kroku 2)
    obw_R2 = obwiednia_deterministyczna(
        obszary, lw_poprzeczna['XX'], lw_poprzeczna['R2'], dx=dx)
    R2_max = obw_R2['S_max_global']
    R2_probki = symuluj_mc(
        obszary, lw_poprzeczna['XX'], lw_poprzeczna['R2'], n_mc=n_mc, seed=seed)

    # 2) Linia wpływu dźwigara (1-przęsłowa)
    lw_dz = linie_wplywu_belka_1p(L=L_mostu, x_obs=x_obs, n_punktow=n_punktow_dz)
    eta_M_obs = float(np.interp(x_obs, lw_dz['XX'], lw_dz['M']))   # = L/4 dla środka

    # 3) Wkład każdej poprzecznicy = η_M w jej pozycji (skrajne = 0)
    wklady_pozycje = [
        (xp, float(np.interp(xp, lw_dz['XX'], lw_dz['M'])))
        for xp in pozycje_poprzecznic
    ]
    eta_decyzyjne = max(eta for _, eta in wklady_pozycje)   # poprzecznica środkowa

    # 4) Propagacja rozkładu: M = R2 · η_M(środek)
    M_probki = R2_probki * eta_decyzyjne
    M_max = R2_max * eta_decyzyjne
    Q_max = R2_max / 2.0     # 1-przęsłowa, siła w środku → reakcja = P/2

    return {
        'lw_dz': lw_dz, 'x_obs': x_obs, 'eta_M_obs': eta_M_obs,
        'R2_max': R2_max, 'R2_probki': R2_probki,
        'M_max': M_max, 'M_probki': M_probki, 'Q_max': Q_max,
        'wklady_pozycje': wklady_pozycje, 'L_mostu': L_mostu,
        'pozycje_poprzecznic': pozycje_poprzecznic,
    }


# ============================================================
# WIZUALIZACJA
# ============================================================

def rysuj_dzwigar_symulacja(wyn, sciezka_zapisu=None):
    """
    3 panele:
      A: dźwigar 1-przęsłowy — linia wpływu M (trójkąt) + pozycje poprzecznic
         (widać, że skrajne leżą w η=0, środkowa decyduje)
      B: histogram M(L/2) z {n_mc} symulacji + linia M_max
      C: tabela M_max, Q_max, R2_max
    """
    lw_dz = wyn['lw_dz']
    L = wyn['L_mostu']
    x_obs = wyn['x_obs']
    M_probki = wyn['M_probki']

    fig = plt.figure(figsize=(14, 11))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.3, 1.3, 0.8], hspace=0.45)

    # ---------- PANEL A: linia wpływu M dźwigara + poprzecznice ----------
    ax = fig.add_subplot(gs[0])
    ax.plot(lw_dz['XX'], lw_dz['M'], 'b-', lw=1.6, label='η_M(x) dźwigara')
    ax.fill_between(lw_dz['XX'], lw_dz['M'], 0, alpha=0.12, color='blue')
    ax.axhline(0, color='black', lw=0.6)
    eta_max = max(e for _, e in wyn['wklady_pozycje'])
    for x_p, eta in wyn['wklady_pozycje']:
        decyzyjna = (eta == eta_max)
        kolor = '#C00000' if decyzyjna else 'gray'
        ax.plot(x_p, eta, 'o', color=kolor, ms=8)
        if decyzyjna:
            ax.annotate(f'R2 = {wyn["R2_max"]:.0f} kN',
                        xy=(x_p, eta), xytext=(x_p + L * 0.07, eta),
                        ha='left', va='center', fontsize=8, color=kolor, weight='bold',
                        arrowprops=dict(arrowstyle='->', color=kolor, lw=1.8))
        else:
            ax.annotate(f'R2 = {wyn["R2_max"]:.0f} kN',
                        xy=(x_p, eta), xytext=(x_p, eta + L * 0.05),
                        ha='center', fontsize=8, color=kolor, weight='bold',
                        arrowprops=dict(arrowstyle='->', color=kolor, lw=1.8))
        ax.text(x_p, -L * 0.02, f'poprzecznica\nx={x_p:.0f} m\nη_M={eta:.1f} m',
                ha='center', va='top', fontsize=7.5, color=kolor)
    ax.set_title('A. Dźwigar 1-przęsłowy — linia wpływu momentu w środku '
                 '(skrajne poprzecznice w η=0, środkowa decyduje)', fontsize=11)
    ax.set_xlabel('x [m] (wzdłuż mostu)')
    ax.set_ylabel('η_M [m]')
    ax.grid(True, alpha=0.3)
    ax.margins(y=0.14)

    # ---------- PANEL B: histogram M ----------
    axh = fig.add_subplot(gs[1])
    axh.hist(M_probki, bins=60, color='#A9D18E', edgecolor='#385723', alpha=0.85)
    axh.axvline(wyn['M_max'], color='#C00000', lw=2,
                label=f"M_max (ścisłe) = {wyn['M_max']:+.0f} kN·m")
    axh.axvline(M_probki.max(), color='#C00000', ls='--', lw=1,
                label=f"max(MC) = {M_probki.max():+.0f}")
    axh.axvline(M_probki.min(), color='#385723', ls='--', lw=1,
                label=f"min(MC) = {M_probki.min():+.0f}")
    axh.set_title(f'B. Rozkład M(L/2) dźwigara z {len(M_probki)} symulacji '
                  f'(M_min nie występuje — belka 1-przęsłowa, η_M ≥ 0)',
                  fontsize=11)
    axh.set_xlabel('M(L/2) [kN·m]')
    axh.set_ylabel('Liczność')
    axh.legend(fontsize=8, loc='upper left')
    axh.grid(True, alpha=0.3, axis='y')

    # ---------- PANEL C: tabela ----------
    axc = fig.add_subplot(gs[2])
    axc.axis('off')
    rows = [
        ['R2_max poprzecznicy (z Kroku 2)', f"{wyn['R2_max']:+.2f}", 'kN'],
        ['η_M(L/2) = L/4', f"{wyn['eta_M_obs']:.2f}", 'm'],
        ['M_max dźwigara = R2_max · L/4', f"{wyn['M_max']:+.1f}", 'kN·m'],
        ['Q_max przy podporze = R2_max / 2', f"{wyn['Q_max']:+.1f}", 'kN'],
        ['min / max z MC',
         f"{M_probki.min():+.1f} / {M_probki.max():+.1f}", 'kN·m'],
    ]
    tab = axc.table(cellText=rows,
                    colLabels=['Wielkość', 'Wartość', 'Jedn.'],
                    cellLoc='left', loc='center')
    tab.auto_set_font_size(False)
    tab.set_fontsize(9.5)
    tab.scale(1, 1.5)
    for col in range(3):
        tab[(3, col)].set_facecolor('#FFD966')
        tab[(3, col)].set_text_props(weight='bold')
    axc.set_title('C. Wynik — wartość projektowa M_Ed dźwigara D2', fontsize=11, pad=12)

    fig.suptitle('Krok 3 (symulacja): moment dźwigara D2 — propagacja rozkładu R2 '
                 'poprzecznicy na belkę 1-przęsłową',
                 fontsize=13, weight='bold', y=0.995)

    if sciezka_zapisu:
        fig.savefig(sciezka_zapisu, dpi=110, bbox_inches='tight')
    return fig


# ============================================================
# TEST MODUŁU
# ============================================================

if __name__ == "__main__":
    print("=" * 72)
    print("KROK 3 — SYMULACJA: moment dźwigara D2 (propagacja R2)")
    print("=" * 72)

    # Geometria (spójna z main_symulacja.py)
    L_mostu = 50.0
    pozycje_poprzecznic = [0.0, L_mostu / 2, L_mostu]
    L_d, E, I, n_pkt = 4.0, 2.1e11, 0.001, 150
    x_jezdnia_L, x_jezdnia_P = 0.0, 8.0

    lw_pop = oblicz_linie_wplywu(E, I, L_d, n_punktow=n_pkt)

    # wybór wariantu obszaru pozostałego dającego największe R2
    najlepszy = (-np.inf, None, None)
    for war in ['lewo', 'prawo', 'srodek']:
        obszary = buduj_pasy(x_jezdnia_L=x_jezdnia_L, x_jezdnia_P=x_jezdnia_P,
                             szer_pasa=3.0, obszar_pozostaly_na=war)
        obw = obwiednia_deterministyczna(obszary, lw_pop['XX'], lw_pop['R2'], dx=0.05)
        print(f"  wariant {war:6s}: R2_max poprzecznicy = {obw['S_max_global']:+8.2f} kN")
        if obw['S_max_global'] > najlepszy[0]:
            najlepszy = (obw['S_max_global'], war, obszary)

    war, obszary = najlepszy[1], najlepszy[2]
    print(f"\n★ Najgorszy wariant: {war} (R2_max = {najlepszy[0]:+.2f} kN)\n")

    wyn = symuluj_dzwigar(
        L_mostu=L_mostu, pozycje_poprzecznic=pozycje_poprzecznic,
        obszary=obszary, lw_poprzeczna=lw_pop, n_mc=3000, seed=1)

    print(f"  η_M(L/2) = L/4 = {wyn['eta_M_obs']:.2f} m")
    print(f"  M_max dźwigara = R2_max · L/4 = {wyn['R2_max']:.2f} · {wyn['eta_M_obs']:.2f}"
          f" = {wyn['M_max']:.1f} kN·m")
    print(f"  Q_max przy podporze = {wyn['Q_max']:.1f} kN")
    print(f"  MC: M ∈ [{wyn['M_probki'].min():.1f}, {wyn['M_probki'].max():.1f}] kN·m")

    # walidacja: max(MC) nie przekracza M_max ścisłego
    assert wyn['M_probki'].max() <= wyn['M_max'] + 1e-6, "MC powyżej M_max!"
    print("  Spójność: max(MC) ≤ M_max ścisłego ✓")

    # walidacja analityczna: tylko środkowa poprzecznica daje wkład
    eta_skrajne = [eta for x, eta in wyn['wklady_pozycje'] if x in (0.0, L_mostu)]
    assert all(abs(e) < 1e-9 for e in eta_skrajne), "Skrajne poprzecznice powinny dać η=0!"
    print("  Walidacja: skrajne poprzecznice η_M = 0 (nie obciążają momentu) ✓")

    fig = rysuj_dzwigar_symulacja(
        wyn, sciezka_zapisu=sciezka_wyniku('dzwigar_symulacja.png'))
    print(f"\nZapisano: dzwigar_symulacja.png")
