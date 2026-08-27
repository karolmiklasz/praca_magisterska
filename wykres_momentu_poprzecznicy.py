"""
Moduł: wykres_momentu_poprzecznicy.py

WYKRES MOMENTU ZGINAJĄCEGO M(x) WZDŁUŻ POPRZECZNICY
====================================================
METODA
------
1. Bierzemy najgorszy układ obciążeń MIN z silnika symulacji Kroku 2
   (które pasy obciążone, położenia środków tandemów).
2. Odtwarzamy fizyczne obciążenia: koła tandemów (siły skupione) + UDL pasów.
3. Reakcje R1, R2, R3 liczymy z linii wpływu (superpozycja) — zwalidowany aparat.
4. M(x) liczymy z CZYSTEJ STATYKI: moment = suma momentów wszystkich sił
   pionowych na lewo od przekroju (reakcje "w górę", obciążenia "w dół").
   Konwencja: M > 0 = rozciąga włókna dolne (sag), M < 0 = górne.

WALIDACJA KRZYŻOWA
------------------
M(x = D2) policzone ze statyki MUSI równać się MP z linii wpływu
(dwie niezależne ścieżki obliczeniowe). Sprawdzamy to assertem.
"""

import konsola_utf8  # noqa: F401  (UTF-8 na konsoli — Windows)
import numpy as np
import matplotlib.pyplot as plt

from linie_wplywu_2p import oblicz_linie_wplywu
from sciezki import sciezka_wyniku
from krok1_plyta import buduj_pasy, ROZSTAW_KOL_POPRZECZNY, KOLORY_PASOW, KOLOR_OBSZARU_POZ
from krok2_symulacja import obwiednia_deterministyczna


# ============================================================
# ODTWORZENIE OBCIĄŻEŃ Z KONFIGURACJI MIN
# ============================================================

def obciazenia_z_konfiguracji(obszary, rekord):
    """
    Z rekordu (najlepszy_min / najlepszy_max obwiedni) odtwarza fizyczne
    obciążenia poprzecznicy.

    Zwraca:
        sily_punktowe - lista (P_dol [kN], x [m])  - koła tandemów (w dół, +)
        udl_segmenty  - lista (w [kN/m], x_lewy, x_prawy)  - UDL pasów/obszaru
    """
    polowa = ROZSTAW_KOL_POPRZECZNY / 2.0
    sily_punktowe = []
    udl_segmenty = []

    for i, o in enumerate(obszary):
        wlaczony = rekord['wlaczone'][i]
        if not wlaczony:
            continue
        # UDL na obszarze (zawsze, gdy włączony)
        if o.q_udl:
            udl_segmenty.append((o.q_udl, o.x_lewy, o.x_prawy))
        # Koła tandemu (tylko pas z tandemem, jeśli zapisano położenie)
        if o.ma_tandem and i in rekord['pozycje']:
            x_c = rekord['pozycje'][i]
            sily_punktowe.append((o.q_kolo, x_c - polowa))
            sily_punktowe.append((o.q_kolo, x_c + polowa))

    return sily_punktowe, udl_segmenty


# ============================================================
# REAKCJE Z LINII WPŁYWU
# ============================================================

def reakcje_z_lw(sily_punktowe, udl_segmenty, lw):
    """
    Liczy R1, R2, R3 z linii wpływu reakcji (superpozycja).
        R = Σ P·η_R(x_P)  +  Σ w·∫η_R dx
    """
    x_lw = lw['XX']
    R = {}
    for klucz in ('R1', 'R2', 'R3'):
        y = lw[klucz]
        s = 0.0
        for P, xP in sily_punktowe:
            s += P * np.interp(xP, x_lw, y)
        for w, a, b in udl_segmenty:
            mask = (x_lw >= a) & (x_lw <= b)
            xs = np.concatenate([[a], x_lw[mask], [b]])
            ys = np.concatenate([[np.interp(a, x_lw, y)], y[mask], [np.interp(b, x_lw, y)]])
            idx = np.argsort(xs)
            s += w * np.trapezoid(ys[idx], xs[idx])
        R[klucz] = s
    return R


# ============================================================
# WYKRES MOMENTU M(x) ZE STATYKI
# ============================================================

def moment_zginajacy(x_grid, x_podpory, reakcje, sily_punktowe, udl_segmenty):
    """
    Moment zginający M(x) = suma momentów sił pionowych na LEWO od przekroju x.
    Siły w górę (reakcje) dają +, w dół (obciążenia) dają − (konwencja: M>0 = sag).

    x_podpory - [x_D1, x_D2, x_D3]
    reakcje   - {'R1','R2','R3'} [kN] (w górę dodatnie)
    """
    R_lista = [(reakcje['R1'], x_podpory[0]),
               (reakcje['R2'], x_podpory[1]),
               (reakcje['R3'], x_podpory[2])]

    M = np.zeros_like(x_grid)
    for k, x in enumerate(x_grid):
        m = 0.0
        # reakcje (w górę): +R·(x - a)
        for R, a in R_lista:
            if a <= x:
                m += R * (x - a)
        # siły skupione (w dół): −P·(x - a)
        for P, a in sily_punktowe:
            if a <= x:
                m -= P * (x - a)
        # UDL (w dół): −∫_a^{min(b,x)} w·(x - s) ds
        for w, a, b in udl_segmenty:
            if x <= a:
                continue
            c = min(b, x)
            dl = c - a
            ramie = x - 0.5 * (a + c)
            m -= w * dl * ramie
        M[k] = m
    return M


# ============================================================
# WIZUALIZACJA
# ============================================================

def rysuj_wykres_momentu(obszary, lw, rekord, x_podpory, M_lw_D2,
                 sciezka_zapisu=None, etykieta='MIN'):
    sily_punktowe, udl_segmenty = obciazenia_z_konfiguracji(obszary, rekord)
    reakcje = reakcje_z_lw(sily_punktowe, udl_segmenty, lw)

    x_grid = np.unique(np.concatenate([
        np.linspace(x_podpory[0], x_podpory[-1], 2000),
        np.array(x_podpory, dtype=float),
    ]))
    M = moment_zginajacy(x_grid, x_podpory, reakcje, sily_punktowe, udl_segmenty)

    # walidacja krzyżowa: M(D2) ze statyki == MP z linii wpływu
    M_D2_statyka = float(np.interp(x_podpory[1], x_grid, M))
    blad = abs(M_D2_statyka - M_lw_D2)

    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.3], hspace=0.35)

    # ---------- PANEL A: schemat obciążeń ----------
    ax = fig.add_subplot(gs[0])
    ax.plot([x_podpory[0], x_podpory[-1]], [0, 0], 'k-', lw=3)
    for i, xd in enumerate(x_podpory):
        ax.plot(xd, -0.05, 'kv', ms=16)
        ax.text(xd, -0.18, f'D{i+1}\nR{i+1}={reakcje[f"R{i+1}"]:.0f} kN',
                ha='center', va='top', fontsize=8, weight='bold')
    Pmax = max((P for P, _ in sily_punktowe), default=1.0)
    for P, x in sily_punktowe:
        h = 0.25 + 0.5 * P / Pmax
        ax.annotate('', xy=(x, 0.03), xytext=(x, h),
                    arrowprops=dict(arrowstyle='->', color='#C00000', lw=2))
        ax.text(x, h + 0.03, f'{P:.0f}', ha='center', fontsize=7, color='#C00000')
    for w, a, b in udl_segmenty:
        ax.add_patch(plt.Rectangle((a, 0.03), b - a, 0.12, color='#ED7D31', alpha=0.5))
        ax.text((a + b) / 2, 0.20, f'q={w:.1f} kN/m', ha='center', fontsize=7, color='#9C5200')
    ax.set_ylim(-0.5, 1.1)
    ax.set_xlim(x_podpory[0] - 0.5, x_podpory[-1] + 0.5)
    ax.set_title(f'A. Poprzecznica — układ obciążeń (najgorszy {etykieta}): '
                 f'koła tandemów + UDL', fontsize=11)
    ax.set_yticks([])
    ax.grid(True, alpha=0.3, axis='x')

    # ---------- PANEL B: wykres momentu M(x) ----------
    axm = fig.add_subplot(gs[1])
    # konwencja inżynierska: oś M w dół (dodatni moment = rozciąga dół)
    axm.plot(x_grid, M, 'b-', lw=1.8)
    axm.fill_between(x_grid, M, 0, where=(M >= 0), alpha=0.2, color='green',
                     label='M > 0 (rozciąga dół — zbrojenie dolne)')
    axm.fill_between(x_grid, M, 0, where=(M < 0), alpha=0.2, color='red',
                     label='M < 0 (hogging — zbrojenie górne)')
    axm.axhline(0, color='black', lw=0.6)
    for i, xd in enumerate(x_podpory):
        axm.axvline(xd, color='gray', ls='--', lw=0.6)
        axm.text(xd, axm.get_ylim()[0] * 0.95, f'D{i+1}', ha='center', fontsize=9, color='gray')

    M_D2 = float(np.interp(x_podpory[1], x_grid, M))
    axm.plot(x_podpory[1], M_D2, 'ro', ms=8)
    axm.annotate(f'M(D2) = {M_D2:+.1f} kN·m\n(z LW: {M_lw_D2:+.1f}, Δ={blad:.2e})',
                 xy=(x_podpory[1], M_D2),
                 xytext=(x_podpory[1] + 0.3, M_D2 - abs(M).max() * 0.25),
                 fontsize=9, color='#C00000', weight='bold',
                 arrowprops=dict(arrowstyle='->', color='#C00000'))
    M_max_p = M.max()
    x_max_p = x_grid[np.argmax(M)]
    if M_max_p > 1e-6:
        axm.plot(x_max_p, M_max_p, 'go', ms=8)
        axm.annotate(f'M_przęsło = {M_max_p:+.1f} kN·m',
                     xy=(x_max_p, M_max_p),
                     xytext=(x_max_p, M_max_p + abs(M).max() * 0.18),
                     fontsize=9, color='green', weight='bold', ha='center',
                     arrowprops=dict(arrowstyle='->', color='green'))
    axm.invert_yaxis()  # moment dodatni w dół (konwencja budowlana)
    axm.set_title('B. Wykres momentu zginającego M(x) poprzecznicy '
                  '(oś M skierowana w dół — konwencja budowlana)', fontsize=11)
    axm.set_xlabel('x [m] (w poprzek poprzecznicy)')
    axm.set_ylabel('M [kN·m]')
    axm.legend(fontsize=8, loc='lower right')
    axm.grid(True, alpha=0.3)

    fig.suptitle('Poprzecznica — wykres momentu zginającego '
                 '(statyka, walidowana linią wpływu nad D2)',
                 fontsize=13, weight='bold', y=0.98)

    if sciezka_zapisu:
        fig.savefig(sciezka_zapisu, dpi=110, bbox_inches='tight')

    return fig, {'M_D2_statyka': M_D2_statyka, 'M_lw_D2': M_lw_D2,
                 'blad': blad, 'reakcje': reakcje,
                 'M_przeslowy_max': M_max_p}


# ============================================================
# TEST MODUŁU
# ============================================================

if __name__ == "__main__":
    print("=" * 72)
    print("WYKRES MOMENTU ZGINAJĄCEGO POPRZECZNICY")
    print("=" * 72)

    L_d, E, I, n_pkt = 4.0, 2.1e11, 0.001, 800
    x_jezdnia_L, x_jezdnia_P = 0.0, 8.0
    x_podpory = [0.0, L_d, 2 * L_d]

    lw = oblicz_linie_wplywu(E, I, L_d, n_punktow=n_pkt)

    # znajdź wariant z globalnym MP_min
    glob = (+np.inf, None, None, None)
    for war in ['lewo', 'prawo', 'srodek']:
        obszary = buduj_pasy(x_jezdnia_L=x_jezdnia_L, x_jezdnia_P=x_jezdnia_P,
                             szer_pasa=3.0, obszar_pozostaly_na=war)
        obw = obwiednia_deterministyczna(obszary, lw['XX'], lw['MP'], dx=0.05)
        print(f"  wariant {war:6s}: MP_min = {obw['S_min_global']:+8.2f} kN·m")
        if obw['S_min_global'] < glob[0]:
            glob = (obw['S_min_global'], war, obszary, obw)

    MP_min, war, obszary, obw = glob
    print(f"\n★ Globalne MP_min = {MP_min:+.2f} kN·m (wariant {war})")

    fig, info = rysuj_wykres_momentu(
        obszary, lw, obw['najlepszy_min'], x_podpory, M_lw_D2=MP_min,
        sciezka_zapisu=sciezka_wyniku('poprzecznica_moment.png'))

    print(f"\n  Reakcje: R1={info['reakcje']['R1']:+.1f}  "
          f"R2={info['reakcje']['R2']:+.1f}  R3={info['reakcje']['R3']:+.1f} kN")
    print(f"  M(D2) ze statyki   = {info['M_D2_statyka']:+.3f} kN·m")
    print(f"  MP   z linii wpływu = {info['M_lw_D2']:+.3f} kN·m")
    print(f"  Błąd walidacji krzyżowej = {info['blad']:.3e}")
    tol = max(0.01 * abs(info['M_lw_D2']), 0.3)
    assert info['blad'] < tol, "Wykres momentu nie zgadza się z linią wpływu!"
    print(f"  Walidacja krzyżowa statyka ↔ linia wpływu ✓ (tol={tol:.2f})")
    print(f"  Moment przęsłowy max = {info['M_przeslowy_max']:+.1f} kN·m")
    print(f"\nZapisano: poprzecznica_moment.png")
