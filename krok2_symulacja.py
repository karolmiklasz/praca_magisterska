"""
Moduł: krok2_symulacja.py
(rozszerzenie Kroku 2)

SYMULACJA POŁOŻEŃ TANDEMÓW NA POPRZECZNICY — M_max i M_min
-------------------------------------
Efekt całkowity = suma niezależnych wkładów pasów (superpozycja). Dlatego
ŚCISŁA obwiednia jest deterministyczna:
    M_max = Σ_pas  max(0, wkład_pasa_max)
    M_min = Σ_pas  min(0, wkład_pasa_min)
gdzie "0" odpowiada możliwości NIEobciążenia danego pasa (wariant włącz/wyłącz).
Symulacja Monte Carlo (losowe położenia) jest tu ilustracją rozrzutu —
wszystkie losowane układy muszą mieścić się wewnątrz obwiedni deterministycznej.

Iterujemy dodatkowo po:
    - permutacjach numeracji pasów (norma: najgorsze ułożenie),
    - wariancie obszaru pozostałego (lewo / prawo / środek) — w pętli wywołującej.
"""

import konsola_utf8  # noqa: F401  (UTF-8 na konsoli — Windows)
import numpy as np
import matplotlib.pyplot as plt
from itertools import permutations

from linie_wplywu_2p import oblicz_linie_wplywu
from sciezki import sciezka_wyniku
from krok1_plyta import (
    buduj_pasy,
    efekt_tandemu_dla_srodka,
    max_min_tandemu_w_pasie,
    efekt_udl_obszaru,
    ROZSTAW_KOL_POPRZECZNY,
    KOLORY_PASOW,
    KOLOR_OBSZARU_POZ,
)


# ============================================================
# POMOCNICZE: wektorowy odczyt linii wpływu i wkład pasa
# ============================================================

def _eta_vec(s, x_lw, y_lw):
    """Rzędna linii wpływu w punktach s (wektor). Poza belką = 0."""
    s = np.asarray(s, dtype=float)
    v = np.interp(s, x_lw, y_lw)
    v[(s < x_lw[0]) | (s > x_lw[-1])] = 0.0
    return v


def wklad_tandemu_po_siatce(obszar, x_lw, y_lw, dx):
    """
    Zwraca (x_centra, wklady) — wektor położeń środka tandemu w obrębie pasa
    i odpowiadający im wektor wkładów tandemu do wielkości (np. MP).

    wklad(x_c) = q_kolo * [ η(x_c - 1.0) + η(x_c + 1.0) ]   (2 koła, rozstaw 2 m)

    Jeśli pas nie ma tandemu lub jest za wąski -> (pusty, pusty).
    """
    if not obszar.ma_tandem:
        return np.array([]), np.array([])
    zakres = obszar.zakres_srodka_tandemu()
    if zakres is None:
        return np.array([]), np.array([])

    x_min, x_max = zakres
    x_centra = np.arange(x_min, x_max + dx / 2, dx)
    polowa = ROZSTAW_KOL_POPRZECZNY / 2.0
    wklady = obszar.q_kolo * (
        _eta_vec(x_centra - polowa, x_lw, y_lw)
        + _eta_vec(x_centra + polowa, x_lw, y_lw)
    )
    return x_centra, wklady


# ============================================================
# OBWIEDNIA DETERMINISTYCZNA (ścisła)
# ============================================================

def obwiednia_deterministyczna(obszary, x_lw, y_lw, dx=0.05):
    """
    Liczy ścisłe M_max i M_min wykorzystując liniowość (superpozycję):
    globalne ekstremum = suma niezależnych ekstremów wkładów pasów,
    z opcją niewłączania pasa (wkład 0).

    Iteruje po permutacjach numeracji pasów. UDL pasa jest doliczany
    razem z tandemem (pas włączony = tandem + UDL pasa).

    Zwraca słownik:
        S_max_global, S_min_global
        najlepszy_max / najlepszy_min - {'numery_pasow', 'pozycje', 'wlaczone'}
            pozycje  - {indeks_pasa: x_srodek_tandemu} dla pasów włączonych
            wlaczone - lista booli (które obszary obciążone)
    """
    indeksy_pasow = [i for i, o in enumerate(obszary) if o.typ == 'pas']
    numery = list(range(1, len(indeksy_pasow) + 1))

    S_max_global, S_min_global = -np.inf, +np.inf
    najlepszy_max = najlepszy_min = None

    for perm in permutations(numery):
        for idx, nr in zip(indeksy_pasow, perm):
            obszary[idx].ustaw_numer_pasa(nr)

        M_max = M_min = 0.0
        poz_max, poz_min = {}, {}
        wl_max, wl_min = [], []

        for i, o in enumerate(obszary):
            udl = efekt_udl_obszaru(o, x_lw, y_lw)

            if o.ma_tandem:
                St_max, x_tmax, St_min, x_tmin = max_min_tandemu_w_pasie(
                    o, x_lw, y_lw, dx=dx)
                wkl_max, wkl_min = udl + St_max, udl + St_min
            else:
                wkl_max = wkl_min = udl
                x_tmax = x_tmin = None

            # wariant włącz/wyłącz: pas może NIE być obciążony (wkład 0)
            if wkl_max > 0.0:
                M_max += wkl_max
                wl_max.append(True)
                if x_tmax is not None:
                    poz_max[i] = x_tmax
            else:
                wl_max.append(False)

            if wkl_min < 0.0:
                M_min += wkl_min
                wl_min.append(True)
                if x_tmin is not None:
                    poz_min[i] = x_tmin
            else:
                wl_min.append(False)

        if M_max > S_max_global:
            S_max_global = M_max
            najlepszy_max = {
                'numery_pasow': [obszary[i].nr_pasa for i in indeksy_pasow],
                'permutacja': perm, 'pozycje': dict(poz_max),
                'wlaczone': list(wl_max),
            }
        if M_min < S_min_global:
            S_min_global = M_min
            najlepszy_min = {
                'numery_pasow': [obszary[i].nr_pasa for i in indeksy_pasow],
                'permutacja': perm, 'pozycje': dict(poz_min),
                'wlaczone': list(wl_min),
            }

    # przywróć numerację z najlepszego min (zwykle decyzyjny dla MP)
    if najlepszy_min:
        for idx, nr in zip(indeksy_pasow, najlepszy_min['permutacja']):
            obszary[idx].ustaw_numer_pasa(nr)

    return {
        'S_max_global': S_max_global,
        'S_min_global': S_min_global,
        'najlepszy_max': najlepszy_max,
        'najlepszy_min': najlepszy_min,
    }


# ============================================================
# SYMULACJA MONTE CARLO (ilustracja rozrzutu)
# ============================================================

def symuluj_mc(obszary, x_lw, y_lw, n_mc=2000, seed=0,
               p_pas_obciazony=1.0, p_obszar_poz=1.0):
    """
    Losowa symulacja położeń tandemów. W każdej próbce:
      - losowa permutacja numeracji pasów,
      - każdy pas obciążony z prawdop. p_pas_obciazony (domyślnie zawsze),
      - losowe położenie środka tandemu w obrębie pasa,
      - obszar pozostały (UDL) włączony z prawdop. p_obszar_poz.

    Zwraca tablicę próbek wielkości (np. MP) o długości n_mc.
    Służy do histogramu rozrzutu — ekstrema są w obwiedni deterministycznej.
    """
    rng = np.random.default_rng(seed)
    indeksy_pasow = [i for i, o in enumerate(obszary) if o.typ == 'pas']
    numery = list(range(1, len(indeksy_pasow) + 1))
    polowa = ROZSTAW_KOL_POPRZECZNY / 2.0

    # UDL obszaru pozostałego nie zależy od numeracji — policz raz
    udl_poz = sum(
        efekt_udl_obszaru(o, x_lw, y_lw)
        for o in obszary if o.typ != 'pas'
    )

    probki = np.empty(n_mc)
    for k in range(n_mc):
        perm = rng.permutation(numery)
        for idx, nr in zip(indeksy_pasow, perm):
            obszary[idx].ustaw_numer_pasa(int(nr))

        total = udl_poz if (rng.random() < p_obszar_poz) else 0.0

        for i in indeksy_pasow:
            o = obszary[i]
            if rng.random() >= p_pas_obciazony:
                continue
            total += efekt_udl_obszaru(o, x_lw, y_lw)
            zakres = o.zakres_srodka_tandemu()
            if zakres is not None:
                x_c = rng.uniform(zakres[0], zakres[1])
                total += o.q_kolo * (
                    np.interp(x_c - polowa, x_lw, y_lw)
                    + np.interp(x_c + polowa, x_lw, y_lw)
                )
        probki[k] = total

    return probki


# ============================================================
# WIZUALIZACJA SYMULACJI
# ============================================================

def rysuj_symulacja(obszary, lw, wielkosc, obw, probki,
                    L_d, x_dzwigary, sciezka_zapisu=None):
    """
    3 panele:
      A: linia wpływu poprzecznicy + położenia kół tandemów dla układu MIN
         (pokazuje DLACZEGO moment jest ujemny — koła w strefie ujemnej η)
      B: histogram próbek MC z liniami M_max i M_min (obwiednia ścisła)
      C: tabela M_max / M_min + konfiguracja
    """
    x_lw, y_lw = lw['XX'], lw[wielkosc]
    nm = obw['najlepszy_min']
    nmx = obw['najlepszy_max']
    polowa = ROZSTAW_KOL_POPRZECZNY / 2.0

    fig = plt.figure(figsize=(14, 11))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.4, 1.3, 0.9], hspace=0.45)

    # ---------- PANEL A: linia wpływu + koła układu MIN ----------
    ax = fig.add_subplot(gs[0])
    ax.plot(x_lw, y_lw, 'b-', lw=1.6)
    ax.fill_between(x_lw, y_lw, 0, alpha=0.12, color='blue')
    ax.axhline(0, color='black', lw=0.6)
    for i, xd in enumerate(x_dzwigary):
        ax.axvline(xd, color='gray', ls='--', lw=0.6)
        ax.text(xd, ax.get_ylim()[1] * 0.92, f'D{i+1}',
                ha='center', fontsize=9, color='gray')

    if nm:
        h = 0.18 * (abs(y_lw).max() + 1e-9)   # wysokość strzałki
        for i in nm['pozycje']:
            o = obszary[i]
            x_c = nm['pozycje'][i]
            kolor = KOLORY_PASOW.get(o.nr_pasa, '#888888')
            for xk in (x_c - polowa, x_c + polowa):
                eta = float(np.interp(xk, x_lw, y_lw))
                ax.annotate('', xy=(xk, eta), xytext=(xk, eta + h),
                            arrowprops=dict(arrowstyle='->', color=kolor, lw=2))
                ax.plot(xk, eta, 'o', color=kolor, ms=5)
            eta_c = float(np.interp(x_c, x_lw, y_lw))
            ax.text(x_c, min(eta_c, eta) - 0.03,
                    f'P{o.nr_pasa} ({o.q_kolo:.0f} kN/koło)',
                    ha='center', va='top', fontsize=8, color=kolor, weight='bold')
    ax.margins(y=0.18)

    ax.set_title(f'A. Linia wpływu poprzecznicy ({wielkosc}) + położenie kół '
                 f'tandemów dla układu M_min (decyzyjny)', fontsize=11)
    ax.set_xlabel('x [m] (w poprzek poprzecznicy)')
    ax.set_ylabel(f'Rzędna η_{wielkosc}')
    ax.grid(True, alpha=0.3)

    # ---------- PANEL B: histogram MC ----------
    axh = fig.add_subplot(gs[1])
    axh.hist(probki, bins=60, color='#9DC3E6', edgecolor='#2E5C8A', alpha=0.85)
    axh.axvline(obw['S_min_global'], color='#C00000', lw=2,
                label=f"M_min (ścisłe) = {obw['S_min_global']:+.1f}")
    axh.axvline(obw['S_max_global'], color='#2E7D32', lw=2,
                label=f"M_max (ścisłe) = {obw['S_max_global']:+.1f}")
    axh.axvline(probki.min(), color='#C00000', ls='--', lw=1,
                label=f"min(MC) = {probki.min():+.1f}")
    axh.axvline(probki.max(), color='#2E7D32', ls='--', lw=1,
                label=f"max(MC) = {probki.max():+.1f}")
    axh.set_title(f'B. Rozkład {wielkosc} z {len(probki)} symulacji Monte Carlo '
                  f'(linie ciągłe = ścisła obwiednia deterministyczna)',
                  fontsize=11)
    axh.set_xlabel(f'{wielkosc} [kN·m]' if wielkosc == 'MP' else f'{wielkosc} [kN]')
    axh.set_ylabel('Liczność')
    axh.legend(fontsize=8, loc='upper center')
    axh.grid(True, alpha=0.3, axis='y')

    # ---------- PANEL C: tabela ----------
    axc = fig.add_subplot(gs[2])
    axc.axis('off')
    jed = 'kN·m' if wielkosc == 'MP' else 'kN'

    def opis_konfig(rec):
        if not rec:
            return '—'
        num = '/'.join(f'P{n}' for n in rec['numery_pasow'])
        if rec['pozycje']:
            poz = ', '.join(f'x={x:.2f}' for x in rec['pozycje'].values())
            poz = 'środki tandemów: ' + poz + ' m'
        else:
            poz = 'tylko UDL'
        return f'numeracja {num}; {poz}'

    rows = [
        ['M_max', f"{obw['S_max_global']:+.2f}", jed, opis_konfig(nmx)],
        ['M_min (decyzyjny)', f"{obw['S_min_global']:+.2f}", jed, opis_konfig(nm)],
        ['min / max z MC',
         f"{probki.min():+.2f} / {probki.max():+.2f}", jed,
         f'{len(probki)} losowań, wszystkie wewnątrz obwiedni ✓'],
    ]
    tab = axc.table(cellText=rows,
                    colLabels=['Wielkość', 'Wartość', 'Jedn.', 'Konfiguracja'],
                    cellLoc='left', loc='center')
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    tab.scale(1, 1.5)
    for col in range(4):
        tab[(2, col)].set_facecolor('#FFD966')
        tab[(2, col)].set_text_props(weight='bold')
    axc.set_title(f'C. Wynik symulacji — {wielkosc} poprzecznicy', fontsize=11, pad=12)

    fig.suptitle(f'Krok 2 (symulacja): {wielkosc} poprzecznicy — M_max i M_min '
                 f'z przemiatania położeń tandemów',
                 fontsize=13, weight='bold', y=0.995)

    if sciezka_zapisu:
        fig.savefig(sciezka_zapisu, dpi=110, bbox_inches='tight')
    return fig


# ============================================================
# TEST MODUŁU
# ============================================================

if __name__ == "__main__":
    print("=" * 72)
    print("KROK 2 — SYMULACJA: M_max i M_min poprzecznicy")
    print("=" * 72)

    L_d, E, I, n_pkt = 4.0, 2.1e11, 0.001, 150
    x_jezdnia_L, x_jezdnia_P = 0.0, 8.0
    x_dzwigary = [0.0, L_d, 2 * L_d]

    lw = oblicz_linie_wplywu(E, I, L_d, n_punktow=n_pkt)
    print(f"Belka 2-przęsłowa L_d = {L_d} m, podpory {x_dzwigary}")
    print(f"Walidacja R1+R2+R3 ∈ [{(lw['R1']+lw['R2']+lw['R3']).min():.6f}, "
          f"{(lw['R1']+lw['R2']+lw['R3']).max():.6f}]  ✓\n")

    WIELKOSC = 'MP'   # moment nad D2 (decyzyjny dla zbrojenia górnego)

    # iteracja po 3 wariantach obszaru pozostałego
    glob_min = (+np.inf, None, None, None)
    glob_max = (-np.inf, None, None, None)
    for war in ['lewo', 'prawo', 'srodek']:
        obszary = buduj_pasy(x_jezdnia_L=x_jezdnia_L, x_jezdnia_P=x_jezdnia_P,
                             szer_pasa=3.0, obszar_pozostaly_na=war)
        obw = obwiednia_deterministyczna(obszary, lw['XX'], lw[WIELKOSC], dx=0.05)
        probki = symuluj_mc(obszary, lw['XX'], lw[WIELKOSC], n_mc=3000, seed=1)

        print(f"── wariant {war.upper():6s}: "
              f"{WIELKOSC}_max = {obw['S_max_global']:+8.2f}  "
              f"{WIELKOSC}_min = {obw['S_min_global']:+8.2f}  "
              f"| MC∈[{probki.min():+.2f}, {probki.max():+.2f}]")

        if obw['S_min_global'] < glob_min[0]:
            glob_min = (obw['S_min_global'], war, obszary, (obw, probki))
        if obw['S_max_global'] > glob_max[0]:
            glob_max = (obw['S_max_global'], war, obszary, (obw, probki))

    print(f"\n★ Globalne {WIELKOSC}_min = {glob_min[0]:+.2f} kN·m  (wariant {glob_min[1]})")
    print(f"★ Globalne {WIELKOSC}_max = {glob_max[0]:+.2f} kN·m  (wariant {glob_max[1]})")

    # weryfikacja: czy MC mieści się w obwiedni (spójność)
    obw_min, probki_min = glob_min[3]
    assert probki_min.min() >= obw_min['S_min_global'] - 1e-6, "MC poniżej obwiedni!"
    assert probki_min.max() <= obw_min['S_max_global'] + 1e-6, "MC powyżej obwiedni!"
    print("  Spójność: wszystkie próbki MC w obwiedni deterministycznej ✓")

    # wizualizacja dla wariantu z globalnym min
    war_min, obszary_min = glob_min[1], glob_min[2]
    # przelicz obwiednię+MC raz jeszcze na właściwych obszarach (stan numeracji)
    obw_v = obwiednia_deterministyczna(obszary_min, lw['XX'], lw[WIELKOSC], dx=0.05)
    probki_v = symuluj_mc(obszary_min, lw['XX'], lw[WIELKOSC], n_mc=3000, seed=1)
    fig = rysuj_symulacja(obszary_min, lw, WIELKOSC, obw_v, probki_v,
                          L_d=L_d, x_dzwigary=x_dzwigary,
                          sciezka_zapisu=sciezka_wyniku('poprzecznica_symulacja.png'))
    print(f"\nZapisano: poprzecznica_symulacja.png (wariant {war_min})")
