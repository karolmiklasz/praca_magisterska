"""
Moduł: tandem.py

Przesuw obciążenia tandemowego (2 osie) po linii wpływu, z obsługą
wjazdu i wyjazdu z belki.

Definicje (zgodnie z PN-EN 1991-2, model LM1):
    P1, P2 - siły osiowe (np. 300 kN każda dla pasa nr 1)
    a      - rozstaw osi (1.2 m wg normy)

Konwencja położenia:
    x = pozycja OSI PRZEDNIEJ (P1) względem początku belki (x=0)
    Oś tylna (P2) jest w pozycji (x - a)

Etapy ruchu tandemu po belce o długości L_belki (zgodnie z rys. promotora):
    Etap 1°: x ∈ [0, a]              - tylko oś przednia na belce (wjazd)
    Etap 2°: x ∈ [a, L_belki]        - obie osie na belce
    Etap 3°: x ∈ [L_belki, L_belki+a]- oś tylna jeszcze na belce (wyjazd)
    (Poza tym zakresem - tandem poza belką, efekt = 0)

Efekt od tandemu na linii wpływu η(s):
    S(x) = P1·η(x) + P2·η(x - a)

gdzie η(s) = 0 dla s ∉ [0, L_belki] (siła poza belką nic nie obciąża).

"""

import konsola_utf8  # noqa: F401  (UTF-8 na konsoli — Windows)
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# DEFINICJA TANDEMU
# ============================================================

class Tandem:
    """
    Tandem 2-osiowy zgodnie z PN-EN 1991-2.

    Atrybuty:
        P1 - siła osi przedniej [kN]
        P2 - siła osi tylnej [kN]
        a  - rozstaw osi [m]
        nazwa - opis (np. "Pas 1", do legendy wykresu)
    """
    def __init__(self, P1, P2, a, nazwa=""):
        self.P1 = P1
        self.P2 = P2
        self.a = a
        self.nazwa = nazwa

    def __repr__(self):
        return f"Tandem({self.P1}+{self.P2} kN, a={self.a} m, {self.nazwa})"


# ============================================================
# INTERPOLACJA LINII WPŁYWU Z OBSŁUGĄ POZA-BELKI
# ============================================================

def eta(s, x_lw, y_lw):
    """
    Wartość rzędnej linii wpływu w punkcie s.
    Zwraca 0 jeśli s jest poza belką (kluczowe dla wjazdu/wyjazdu).

    Argumenty:
        s     - punkt zapytania [m] (skalar lub tablica)
        x_lw  - tablica pozycji linii wpływu (rosnąca, 0..L_belki)
        y_lw  - tablica wartości linii wpływu (ta sama długość co x_lw)
    """
    s = np.asarray(s)
    L_belki = x_lw[-1]

    # Maska: punkty na belce
    na_belce = (s >= 0) & (s <= L_belki)

    # Inicjalizacja zerami
    wynik = np.zeros_like(s, dtype=float)

    # Interpolacja tylko dla punktów na belce
    if np.any(na_belce):
        wynik[na_belce] = np.interp(s[na_belce], x_lw, y_lw)

    return wynik


# ============================================================
# PRZESUW TANDEMU PO LINII WPŁYWU
# ============================================================

def przesun_tandem(x_lw, y_lw, tandem, dx=0.01, margines=None):
    """
    Przesuwa tandem po belce i liczy efekt łączny w każdej pozycji.

    Argumenty:
        x_lw     - pozycje linii wpływu (od 0 do L_belki)
        y_lw     - wartości linii wpływu
        tandem   - obiekt klasy Tandem
        dx       - krok przesuwu [m]
        margines - jak daleko poza belkę przesuwać (domyślnie a, czyli
                   do całkowitego wyjazdu osi tylnej)

    Zwraca:
        x_poz - tablica pozycji osi przedniej [m]
        S     - tablica wartości efektu łącznego [jednostka * kN]
    """
    L_belki = x_lw[-1]
    if margines is None:
        margines = tandem.a

    # Zakres pozycji osi przedniej:
    # od x = 0 (oś przednia tuż przy lewej krawędzi)
    # do x = L_belki + a (oś tylna tuż za prawą krawędzią)
    x_poz = np.arange(0.0, L_belki + margines + dx, dx)

    # Pozycje osi
    x_przod = x_poz                # oś przednia
    x_tyl   = x_poz - tandem.a     # oś tylna (a metrów za przednią)

    # Rzędne linii wpływu pod każdą osią (z obsługą poza-belki = 0)
    eta_przod = eta(x_przod, x_lw, y_lw)
    eta_tyl   = eta(x_tyl,   x_lw, y_lw)

    # Efekt łączny
    S = tandem.P1 * eta_przod + tandem.P2 * eta_tyl

    return x_poz, S


# ============================================================
# EKSTREMA EFEKTU
# ============================================================

def znajdz_ekstrema(x_poz, S, tandem):
    """
    Znajduje maksimum i minimum efektu tandemu wraz z pozycjami obu osi.

    Zwraca słownik:
        S_max, x_max_przod, x_max_tyl
        S_min, x_min_przod, x_min_tyl
    """
    idx_max = np.argmax(S)
    idx_min = np.argmin(S)

    return {
        'S_max':        S[idx_max],
        'x_max_przod':  x_poz[idx_max],
        'x_max_tyl':    x_poz[idx_max] - tandem.a,
        'S_min':        S[idx_min],
        'x_min_przod':  x_poz[idx_min],
        'x_min_tyl':    x_poz[idx_min] - tandem.a,
    }


# ============================================================
# WYKRES - LINIA WPŁYWU + EFEKT OD TANDEMU
# ============================================================

def rysuj_efekt_tandemu(x_lw, y_lw, x_poz, S, tandem, ekstrema,
                         nazwa_lw="Linia wpływu", jednostka="m·kN",
                         tytul=None):
    """
    Rysuje dwa panele:
    - górny: linia wpływu z zaznaczonymi pozycjami osi dla S_min
    - dolny: efekt łączny od tandemu w funkcji pozycji osi przedniej
    """
    L_belki = x_lw[-1]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8))

    if tytul is None:
        tytul = (f"Efekt tandemu {tandem.P1}+{tandem.P2} kN, "
                 f"a = {tandem.a} m  na linii {nazwa_lw}")
    fig.suptitle(tytul, fontsize=12)

    # --- Panel 1: linia wpływu ---
    ax1.plot(x_lw, y_lw, 'b-', linewidth=1.3, label=nazwa_lw)
    ax1.fill_between(x_lw, y_lw, 0, alpha=0.15, color='blue')
    ax1.axhline(0, color='black', linewidth=0.6)
    ax1.axvline(0,        color='gray', linewidth=0.4, linestyle='--')
    ax1.axvline(L_belki/2, color='gray', linewidth=0.4, linestyle='--')
    ax1.axvline(L_belki,   color='gray', linewidth=0.4, linestyle='--')

    # Zaznaczenie pozycji osi tandemu dla ekstremum minimum (najczęściej decydujące)
    x1, x2 = ekstrema['x_min_przod'], ekstrema['x_min_tyl']
    eta1 = eta(np.array([x1]), x_lw, y_lw)[0]
    eta2 = eta(np.array([x2]), x_lw, y_lw)[0]
    ax1.plot([x1, x1], [0, eta1], 'r-', linewidth=2)
    ax1.plot(x1, eta1, 'ro', markersize=8, label=f"Oś przednia P1={tandem.P1} kN")
    if 0 <= x2 <= L_belki:
        ax1.plot([x2, x2], [0, eta2], 'g-', linewidth=2)
        ax1.plot(x2, eta2, 'go', markersize=8, label=f"Oś tylna P2={tandem.P2} kN")
    else:
        ax1.text(x2, 0.05*np.max(np.abs(y_lw)),
                 "(oś tylna poza belką)", color='green', ha='center')

    ax1.set_xlabel("Pozycja na belce [m]")
    ax1.set_ylabel("Rzędna η")
    ax1.set_title(f"Linia wpływu i położenie tandemu dla S_min = {ekstrema['S_min']:.2f} {jednostka}")
    ax1.legend(loc='best', fontsize=9)
    ax1.grid(True, alpha=0.3)

    # --- Panel 2: efekt łączny ---
    ax2.plot(x_poz, S, 'b-', linewidth=1.3)
    ax2.fill_between(x_poz, S, 0, alpha=0.15, color='blue')
    ax2.axhline(0, color='black', linewidth=0.6)
    ax2.axvline(0,        color='gray', linewidth=0.4, linestyle='--', label='początek belki')
    ax2.axvline(L_belki,  color='gray', linewidth=0.4, linestyle='--', label='koniec belki')

    # Zaznaczenie ekstremów
    ax2.plot(ekstrema['x_max_przod'], ekstrema['S_max'],
             'r^', markersize=10, label=f"S_max = {ekstrema['S_max']:.2f}")
    ax2.plot(ekstrema['x_min_przod'], ekstrema['S_min'],
             'rv', markersize=10, label=f"S_min = {ekstrema['S_min']:.2f}")

    # Strefy (wjazd / na belce / wyjazd)
    ax2.axvspan(0, tandem.a, alpha=0.08, color='orange', label='wjazd (1°)')
    ax2.axvspan(L_belki, L_belki + tandem.a, alpha=0.08, color='red', label='wyjazd (3°)')

    ax2.set_xlabel("Pozycja osi przedniej x [m]")
    ax2.set_ylabel(f"Efekt łączny S [{jednostka}]")
    ax2.set_title("Efekt łączny od tandemu w funkcji pozycji")
    ax2.legend(loc='best', fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


# ============================================================
# ANALIZA WIELU LINII WPŁYWU NARAZ
# ============================================================

# Konfiguracja linii wpływu - jednostki i opisy do wykresów/tabel
KONFIG_LW = {
    'R1':  {'jednostka_eta': '-',     'jednostka_S': 'kN',   'opis': 'Reakcja R1 (lewa podpora)'},
    'R2':  {'jednostka_eta': '-',     'jednostka_S': 'kN',   'opis': 'Reakcja R2 (środkowa podpora)'},
    'R3':  {'jednostka_eta': '-',     'jednostka_S': 'kN',   'opis': 'Reakcja R3 (prawa podpora)'},
    'MP':  {'jednostka_eta': 'm',     'jednostka_S': 'm·kN', 'opis': 'Moment nad podporą środkową'},
    'QPL': {'jednostka_eta': '-',     'jednostka_S': 'kN',   'opis': 'Siła tnąca tuż na lewo od podpory środkowej'},
    'QPR': {'jednostka_eta': '-',     'jednostka_S': 'kN',   'opis': 'Siła tnąca tuż na prawo od podpory środkowej'},
}


def analizuj_wszystkie(lw, tandem, dx=0.01):
    """
    Dla każdej linii wpływu w słowniku lw liczy efekt od tandemu i ekstrema.

    Argumenty:
        lw     - słownik z linie_wplywu.oblicz_linie_wplywu (zawiera 'XX' i klucze 6 linii)
        tandem - obiekt klasy Tandem
        dx     - krok przesuwu

    Zwraca:
        slownik o strukturze:
            wyniki[klucz_lw] = {'x_poz': ..., 'S': ..., 'ekstrema': {...}}
    """
    x_lw = lw['XX']
    wyniki = {}

    for klucz in KONFIG_LW.keys():
        if klucz not in lw:
            continue
        y_lw = lw[klucz]
        x_poz, S = przesun_tandem(x_lw, y_lw, tandem, dx=dx)
        ekstrema = znajdz_ekstrema(x_poz, S, tandem)
        wyniki[klucz] = {
            'x_poz': x_poz,
            'S': S,
            'ekstrema': ekstrema,
            'y_lw': y_lw,
            'x_lw': x_lw,
        }

    return wyniki


def drukuj_tabele_wynikow(wyniki, tandem):
    """Drukuje tabelę zbiorczą ekstremów efektu tandemu dla wszystkich linii wpływu."""
    print(f"\n{'='*80}")
    print(f"PODSUMOWANIE: efekt tandemu {tandem.P1}+{tandem.P2} kN, a={tandem.a} m")
    print(f"{'='*80}")
    print(f"{'LW':<5} {'jedn.':<6} {'S_max':>10} {'oś_przód_max':>13} {'S_min':>10} {'oś_przód_min':>13}")
    print("-"*80)

    for klucz, dane in wyniki.items():
        ekst = dane['ekstrema']
        jedn = KONFIG_LW[klucz]['jednostka_S']
        print(f"{klucz:<5} {jedn:<6} "
              f"{ekst['S_max']:>+10.2f} {ekst['x_max_przod']:>13.3f} "
              f"{ekst['S_min']:>+10.2f} {ekst['x_min_przod']:>13.3f}")
    print("="*80 + "\n")


def rysuj_wszystkie(wyniki, tandem, L_belki):
    """
    Rysuje wszystkie 6 linii wpływu z efektem tandemu w siatce 6×2:
    - lewa kolumna: linia wpływu z zaznaczonymi pozycjami osi (dla S_min lub S_max - to większe co do |.|)
    - prawa kolumna: efekt łączny S(x)
    """
    n = len(wyniki)
    fig, axes = plt.subplots(n, 2, figsize=(14, 3.0 * n))
    fig.suptitle(f"Tandem {tandem.P1}+{tandem.P2} kN, a={tandem.a} m  na 6 liniach wpływu",
                 fontsize=13)

    for i, (klucz, dane) in enumerate(wyniki.items()):
        ax_lw = axes[i, 0]
        ax_S  = axes[i, 1]

        x_lw = dane['x_lw']
        y_lw = dane['y_lw']
        x_poz = dane['x_poz']
        S = dane['S']
        ekst = dane['ekstrema']
        jedn_eta = KONFIG_LW[klucz]['jednostka_eta']
        jedn_S = KONFIG_LW[klucz]['jednostka_S']
        opis = KONFIG_LW[klucz]['opis']

        # Wybór ekstremum do zaznaczenia: większe co do modułu
        if abs(ekst['S_max']) >= abs(ekst['S_min']):
            x_p_zazn = ekst['x_max_przod']
            x_t_zazn = ekst['x_max_tyl']
            S_zazn = ekst['S_max']
            etykieta_eks = f"S_max = {S_zazn:+.2f} {jedn_S}"
        else:
            x_p_zazn = ekst['x_min_przod']
            x_t_zazn = ekst['x_min_tyl']
            S_zazn = ekst['S_min']
            etykieta_eks = f"S_min = {S_zazn:+.2f} {jedn_S}"

        # --- Panel lewy: linia wpływu ---
        ax_lw.plot(x_lw, y_lw, 'b-', linewidth=1.2)
        ax_lw.fill_between(x_lw, y_lw, 0, alpha=0.15, color='blue')
        ax_lw.axhline(0, color='black', linewidth=0.5)
        ax_lw.axvline(0,         color='gray', linewidth=0.4, linestyle='--')
        ax_lw.axvline(L_belki/2, color='gray', linewidth=0.4, linestyle='--')
        ax_lw.axvline(L_belki,   color='gray', linewidth=0.4, linestyle='--')

        # Pozycje osi dla zaznaczonego ekstremum
        eta_p = eta(np.array([x_p_zazn]), x_lw, y_lw)[0]
        eta_t = eta(np.array([x_t_zazn]), x_lw, y_lw)[0]
        ax_lw.plot([x_p_zazn, x_p_zazn], [0, eta_p], 'r-', linewidth=1.5)
        ax_lw.plot(x_p_zazn, eta_p, 'ro', markersize=6)
        if 0 <= x_t_zazn <= L_belki:
            ax_lw.plot([x_t_zazn, x_t_zazn], [0, eta_t], 'g-', linewidth=1.5)
            ax_lw.plot(x_t_zazn, eta_t, 'go', markersize=6)

        ax_lw.set_title(f"{klucz}: {opis}", fontsize=10)
        ax_lw.set_xlabel("x [m]")
        ax_lw.set_ylabel(f"η [{jedn_eta}]")
        ax_lw.grid(True, alpha=0.3)

        # --- Panel prawy: efekt łączny ---
        ax_S.plot(x_poz, S, 'b-', linewidth=1.2)
        ax_S.fill_between(x_poz, S, 0, alpha=0.15, color='blue')
        ax_S.axhline(0, color='black', linewidth=0.5)
        ax_S.axvline(0,        color='gray', linewidth=0.4, linestyle='--')
        ax_S.axvline(L_belki,  color='gray', linewidth=0.4, linestyle='--')

        # Strefy wjazdu/wyjazdu
        ax_S.axvspan(0, tandem.a, alpha=0.08, color='orange')
        ax_S.axvspan(L_belki, L_belki + tandem.a, alpha=0.08, color='red')

        # Ekstrema
        ax_S.plot(ekst['x_max_przod'], ekst['S_max'], 'r^', markersize=8)
        ax_S.plot(ekst['x_min_przod'], ekst['S_min'], 'rv', markersize=8)

        ax_S.set_title(f"S_max={ekst['S_max']:+.1f}  /  S_min={ekst['S_min']:+.1f}  [{jedn_S}]",
                       fontsize=10)
        ax_S.set_xlabel("Pozycja osi przedniej x [m]")
        ax_S.set_ylabel(f"S [{jedn_S}]")
        ax_S.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


# ============================================================
# TEST MODUŁU
# ============================================================

if __name__ == "__main__":
    # Test na sztucznej linii wpływu (dachówkowy kształt)
    # żeby pokazać działanie modułu bez konieczności importowania linie_wplywu

    print("Test modułu tandem.py")
    print("=" * 50)

    L_belki = 9.0
    x_lw = np.linspace(0, L_belki, 200)
    # Sztuczna linia wpływu - dwa ujemne garby (jak MP)
    y_lw = -np.sin(np.pi * x_lw / (L_belki/2)) * 0.4
    y_lw = np.where(x_lw <= L_belki/2,
                     -np.sin(np.pi * x_lw / (L_belki/2)) * 0.4,
                     -np.sin(np.pi * (x_lw - L_belki/2) / (L_belki/2)) * 0.4)

    tandem = Tandem(P1=300, P2=300, a=1.2, nazwa="Pas 1")
    print(f"Tandem: {tandem}")

    x_poz, S = przesun_tandem(x_lw, y_lw, tandem, dx=0.01)
    ekstrema = znajdz_ekstrema(x_poz, S, tandem)

    print(f"\nEkstrema efektu:")
    print(f"  S_max = {ekstrema['S_max']:.3f}")
    print(f"    osie w x = {ekstrema['x_max_przod']:.3f} (przód), "
          f"{ekstrema['x_max_tyl']:.3f} (tył)")
    print(f"  S_min = {ekstrema['S_min']:.3f}")
    print(f"    osie w x = {ekstrema['x_min_przod']:.3f} (przód), "
          f"{ekstrema['x_min_tyl']:.3f} (tył)")

    fig = rysuj_efekt_tandemu(x_lw, y_lw, x_poz, S, tandem, ekstrema,
                                nazwa_lw="LW testowa")
    plt.show()
