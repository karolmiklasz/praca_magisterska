"""
demo_linie_wplywu.py — demonstracja rdzenia: 6 linii wpływu + tandem.

Pokazuje działanie aparatu obliczeniowego (wspólnego dla całej pracy):
    - linie_wplywu_2p.py  (rdzeń MES — belka 2-przęsłowa)
    - tandem.py           (przesuw tandemu z wjazdem/wyjazdem)

Wyznacza wszystkie 6 linii wpływu (R1, R2, R3, MP, QPL, QPR) belki
dwuprzęsłowej i analizuje na nich efekt tandemu LM1 (PN-EN 1991-2),
wraz z wykresem zbiorczym.

Ten sam aparat (linie wpływu + przesuw obciążenia) jest podstawą łańcucha
obliczeń przekroju mostu: płyta → poprzecznica → dźwigar
(patrz: krok1_plyta.py, krok2_poprzecznica.py, krok3_dzwigar.py oraz
warianty symulacyjne krok2_symulacja.py, krok3_symulacja.py).

Uruchomienie:
    python demo_linie_wplywu.py
"""

import konsola_utf8  # noqa: F401  (UTF-8 na konsoli — Windows)
import matplotlib.pyplot as plt

from sciezki import sciezka_wyniku
from linie_wplywu_2p import oblicz_linie_wplywu
from tandem import (
    Tandem,
    analizuj_wszystkie,
    drukuj_tabele_wynikow,
    rysuj_wszystkie,
)


def main():
    # --------------------------------------------------------
    # Parametry belki
    # --------------------------------------------------------
    E = 2.1e11        # [Pa]
    I = 2707e-8       # [m^4]
    L = 8          # [m] - długość pojedynczego przęsła
    n_punktow = 200

    # --------------------------------------------------------
    # Parametry tandemu (LM1, PN-EN 1991-2, pas nr 1)
    # --------------------------------------------------------
    tandem = Tandem(P1=200.0, P2=200.0, a=1.2, nazwa="LM1 pas 2")

    print("="*80)
    print("ANALIZA: tandem na 6 liniach wpływu")
    print("="*80)
    print(f"Belka: 2 przęsła po L = {L} m, podpory sztywne, długość całkowita = {2*L} m")
    print(f"Tandem: {tandem}")
    print()

    # --------------------------------------------------------
    # Krok 1: liczymy linie wpływu
    # --------------------------------------------------------
    print("Krok 1: liczę linie wpływu (MES)...")
    lw = oblicz_linie_wplywu(E, I, L, n_punktow=n_punktow)
    print(f"  Gotowe. Każda linia wpływu zawiera {len(lw['XX'])} punktów.")

    # --------------------------------------------------------
    # Krok 2: analiza tandemu na każdej z 6 linii wpływu
    # --------------------------------------------------------
    print("\nKrok 2: analizuję tandem na każdej linii wpływu...")
    wyniki = analizuj_wszystkie(lw, tandem, dx=0.01)
    print(f"  Gotowe. Przeanalizowano {len(wyniki)} linii wpływu.")

    # --------------------------------------------------------
    # Krok 3: tabela wyników
    # --------------------------------------------------------
    drukuj_tabele_wynikow(wyniki, tandem)

    # --------------------------------------------------------
    # Krok 4: wykres zbiorczy
    # --------------------------------------------------------
    print("Krok 4: rysuję wykres zbiorczy...")
    fig = rysuj_wszystkie(wyniki, tandem, L_belki=2*L)

    sciezka = sciezka_wyniku('tandem_wszystkie_LW.png')
    fig.savefig(sciezka, dpi=110, bbox_inches='tight')
    print(f"  Wykres zapisany do: {sciezka}\n")

    plt.show()


if __name__ == "__main__":
    main()
