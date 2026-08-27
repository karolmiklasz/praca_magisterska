"""
Moduł: linie_wplywu_1p.py
Linie wpływu belki 1-przęsłowej swobodnie podpartej (analityczne).

Schemat:
    1               .              2
    ●═══════════════════════════════●
    │←────────── L ─────────────→│
    x=0           x_obs           x=L

Liczone linie wpływu dla siły jednostkowej P = 1 przesuwającej się
po belce w pozycji x ∈ [0, L]:

    R_lewa(x)   - reakcja podpory lewej (linia wpływu od siły jednostkowej)
                  R_lewa = (L - x) / L
    R_prawa(x)  - reakcja podpory prawej
                  R_prawa = x / L
    M(x_obs, x) - moment zginający w punkcie obserwacji x_obs
                  Dla siły P=1 w pozycji x:
                    x < x_obs:  M = (1 - x_obs/L) · x   (wzór dla siły z lewej)
                    x ≥ x_obs:  M = (1 - x/L) · x_obs   (wzór dla siły z prawej)
                  W punkcie obserwacji x_obs = L/2:
                    M_max = L/4 (gdy x = L/2 - siła w środku)
    Q_L(x)      - siła tnąca tuż na lewo od punktu obserwacji
    Q_R(x)      - siła tnąca tuż na prawo od punktu obserwacji
"""

import konsola_utf8  # noqa: F401  (UTF-8 na konsoli — Windows)
import numpy as np


def linie_wplywu_belka_1p(L, x_obs, n_punktow=200):
    """
    Liczy linie wpływu dla belki 1-przęsłowej o długości L,
    z punktem obserwacji x_obs (zwykle L/2 dla max momentu).

    Argumenty:
        L         - długość belki [m]
        x_obs     - pozycja punktu obserwacji [m] (0 < x_obs < L)
        n_punktow - liczba punktów wzdłuż belki

    Zwraca słownik (zgodny z konwencją z linie_wplywu.py):
        XX         - pozycje siły jednostkowej [m]
        R1         - linia wpływu reakcji lewej
        R2         - linia wpływu reakcji prawej
                     (nazwa R2 dla zgodności z innymi modułami; w 1-przęśle
                      mamy tylko 2 reakcje, ale używamy R1 = lewa, R2 = prawa)
        M          - linia wpływu momentu w punkcie x_obs
                     ZAWSZE DODATNIA (rozciąga dolne włókna)
        QL         - linia wpływu siły tnącej na lewo od x_obs
        QR         - linia wpływu siły tnącej na prawo od x_obs
        x_obs      - punkt obserwacji (dla referencji)
    """
    if not (0 < x_obs < L):
        raise ValueError(f"x_obs musi być w (0, L) = (0, {L}), dostałem {x_obs}")

    # Siatka z wymuszonym punktem x_obs (żeby max momentu był dokładnie tam)
    XX = np.sort(np.unique(np.concatenate([
        np.linspace(0.0, L, n_punktow),
        [x_obs]
    ])))

    # Reakcje
    R1 = (L - XX) / L          # lewa reakcja (=1 przy x=0, =0 przy x=L)
    R2 = XX / L                # prawa reakcja (=0 przy x=0, =1 przy x=L)

    # Moment w punkcie x_obs
    # Wzór: gdy siła P=1 jest w x, moment w x_obs to:
    #   x < x_obs: M = R2 * (L - x_obs) = (x/L) * (L - x_obs)
    #   x > x_obs: M = R1 * x_obs       = ((L-x)/L) * x_obs
    # Sprawdzenie: w x = x_obs:
    #   z lewej:  (x_obs/L) * (L - x_obs)
    #   z prawej: ((L-x_obs)/L) * x_obs  - to samo OK
    M = np.where(
        XX <= x_obs,
        (XX / L) * (L - x_obs),     # siła po lewej od obserwacji
        ((L - XX) / L) * x_obs       # siła po prawej od obserwacji
    )

    # Siła tnąca tuż na lewo od x_obs
    # gdy P=1 jest w x:
    #   x < x_obs:  Q_L = -R2 = -x/L  (ujemna, bo siła jest po lewej obserwacji)
    #   x > x_obs:  Q_L =  R1 = (L-x)/L  (dodatnia)
    # W punkcie x = x_obs Q_L ma nieciągłość -> bierzemy granicę z lewej (-x_obs/L)
    QL = np.where(
        XX < x_obs,
        -XX / L,
        (L - XX) / L
    )

    # Siła tnąca tuż na prawo od x_obs
    # gdy P=1 jest w x:
    #   x < x_obs:  Q_R = -R2 = -x/L  (ujemna)
    #   x > x_obs:  Q_R =  R1 = (L-x)/L  (dodatnia)
    # W punkcie x = x_obs Q_R bierze granicę z prawej (= (L-x_obs)/L)
    QR = np.where(
        XX <= x_obs,
        -XX / L,
        (L - XX) / L
    )

    return {
        'XX': XX,
        'R1': R1,
        'R2': R2,
        'M': M,
        'QL': QL,
        'QR': QR,
        'L': L,
        'x_obs': x_obs,
    }


# ============================================================
# WALIDACJA ANALITYCZNA
# ============================================================

def waliduj_1p(lw, tol=1e-9):
    """
    Walidacja przez warunki fizyczne:
      - R1 + R2 = 1 dla każdego x (równowaga pionowa od P=1)
      - R1·0 + R2·L = 1·x → R2 = x/L  (równowaga momentów)
      - Linia wpływu M w x_obs powinna mieć max = x_obs·(L-x_obs)/L,
        gdy x = x_obs
      - Dla x_obs = L/2: M_max = L/4
    """
    XX = lw['XX']
    L = lw['L']
    x_obs = lw['x_obs']

    # 1) ΣF
    err_F = np.abs(lw['R1'] + lw['R2'] - 1).max()
    assert err_F < tol, f"ΣF = 0 naruszone: max err = {err_F}"

    # 2) ΣM (sprawdzenie R2 = x/L)
    err_M_R = np.abs(lw['R2'] - XX/L).max()
    assert err_M_R < tol, f"Wzór R2 = x/L naruszony: max err = {err_M_R}"

    # 3) Max momentu
    M_max_num = lw['M'].max()
    M_max_anal = x_obs * (L - x_obs) / L
    err_M = abs(M_max_num - M_max_anal)
    assert err_M < tol, f"Max M: numerycznie {M_max_num}, analitycznie {M_max_anal}"

    return True


if __name__ == "__main__":
    print("Test modułu linie_wplywu_1p.py")
    print("="*50)

    L = 50.0
    x_obs = L / 2

    lw = linie_wplywu_belka_1p(L=L, x_obs=x_obs, n_punktow=100)
    print(f"L = {L} m, x_obs = {x_obs} m")
    print(f"\nLinie wpływu w punkcie x_obs:")
    print(f"  M(x = x_obs) = {np.interp(x_obs, lw['XX'], lw['M']):.4f} m")
    print(f"  (analitycznie x_obs·(L-x_obs)/L = {x_obs*(L-x_obs)/L:.4f} m)")
    print(f"\nWalidacja...")
    waliduj_1p(lw)
    print("  Wszystkie testy ✓")
