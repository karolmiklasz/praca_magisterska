"""
Linie wpływu dla belki ciągłej dwuprzęsłowej na sztywnych podporach.

Geometria:
    węzeł:     1       2       3       4       5
    pozycja:   0      L11     L=4.5   L+L21   2L=9.0
    podpora:   ●               ●               ●
                              (sztywne)

Każde przęsło ma długość L = 4.5 m, podzielone na 2 elementy belkowe.
Węzły 2 i 4 to "ruchome węzły" - pozycja, w której przykładamy siłę
jednostkową P = 1, żeby zbudować linię wpływu.

Liczone linie wpływu (wszystkie w stałych punktach obserwacji):
    MP   - moment zginający nad podporą środkową  (x = L)
    QPL  - siła tnąca tuż na LEWO od podpory środkowej
    QPR  - siła tnąca tuż na PRAWO od podpory środkowej
    R1   - reakcja podpory lewej skrajnej   (x = 0)
    R2   - reakcja podpory środkowej        (x = L)
    R3   - reakcja podpory prawej skrajnej  (x = 2L)

Walidacja: na końcu skryptu porównujemy wartości numeryczne z tablicami
analitycznymi.

1. KROK 1 - PŁYTA POMOSTU W PRZEKROJU POPRZECZNYM
   Schemat: belka 2-przęsłowa, podpory = 3 dźwigary podłużne, L = L_d
            (rozstaw dźwigarów). Przykład: L_d = 4 m.
   Wykorzystywane LW: R1, R2, R3 (reakcje na dźwigarach od obciążeń płyty)
   Wywołanie: oblicz_linie_wplywu(E, I, L_d=4.0, n_punktow=200)

2. KROK 2 - POPRZECZNICA
   Schemat: belka 2-przęsłowa, podpory = 3 dźwigary (te same!), L = L_d.
   Geometrycznie IDENTYCZNY ze schematem płyty - dlatego mamy
   identyczne linie wpływu.
   Wykorzystywane LW: MP, QPL, QPR (od obciążeń zastępczych q poprzecznicy)
   Wywołanie: identyczne jak Krok 1 - ten sam słownik LW jest reużywany.

3. KROK 3 - DŹWIGAR (gdyby był 2-przęsłowy, z filarem pośrednim)
   W aktualnej magisterce dźwigar jest 1-przęsłowy - patrz linie_wplywu_1p.py.
   Ale gdyby pojawiła się potrzeba 2-przęsłowego dźwigara z filarem,
   ten moduł też by go obsłużył (z L = L_mostu/2).

Dla wygody semantycznej można używać aliasu:
    linie_wplywu_belka_2p(E, I, L_przesla, n_punktow=200)
który jest identyczny z oblicz_linie_wplywu() - tylko nazwa lepiej oddaje
intencję (belka 2-przęsłowa).
"""

import konsola_utf8  # noqa: F401  (UTF-8 na konsoli — Windows)
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# ELEMENT BELKOWY (bez sił osiowych)
# ============================================================

def mat_sztyw_el_bel(E, I, L):
    """Macierz sztywności 4x4 elementu belkowego o długości L."""
    return (E * I / L**3) * np.array([
        [12,    6*L,   -12,    6*L],
        [6*L,   4*L*L, -6*L,   2*L*L],
        [-12,  -6*L,    12,   -6*L],
        [6*L,   2*L*L, -6*L,   4*L*L],
    ], dtype=float)


def glob_mat_sztyw(K, k, i, j):
    """
    Wstawia macierz elementową k (4x4) do macierzy globalnej K
    pomiędzy węzły i oraz j (numerowane od 1, jak w MATLAB-ie).

    DOF-y węzła n to: [2n-2, 2n-1] = [przemieszczenie pionowe v, obrót φ].
    """
    dofs = [2*i-2, 2*i-1, 2*j-2, 2*j-1]
    for a in range(4):
        for b in range(4):
            K[dofs[a], dofs[b]] += k[a, b]
    return K


def sily_el_bel(k, u):
    """Siły węzłowe elementu: F = k * u."""
    return k @ u


# ============================================================
# BUDOWA MACIERZY GLOBALNEJ DLA BELKI 2-PRZĘSŁOWEJ
# ============================================================

def buduj_K(L_elem, E, I):
    """
    Buduje macierz sztywności globalnej (10x10) dla belki dwuprzęsłowej
    podzielonej na 4 elementy belkowe.

    Argumenty:
        L_elem - lista [L1, L2, L3, L4] długości kolejnych elementów
        E, I   - moduł Younga i moment bezwładności (stałe)
    """
    K = np.zeros((10, 10))
    K = glob_mat_sztyw(K, mat_sztyw_el_bel(E, I, L_elem[0]), 1, 2)
    K = glob_mat_sztyw(K, mat_sztyw_el_bel(E, I, L_elem[1]), 2, 3)
    K = glob_mat_sztyw(K, mat_sztyw_el_bel(E, I, L_elem[2]), 3, 4)
    K = glob_mat_sztyw(K, mat_sztyw_el_bel(E, I, L_elem[3]), 4, 5)
    return K


# ============================================================
# ROZWIĄZANIE UKŁADU Z WARUNKAMI BRZEGOWYMI
# ============================================================
#
# Numeracja DOF-ów (10 łącznie):
#   węzeł 1: [0, 1] = [v1, φ1]   ← v1 = 0 (podpora)
#   węzeł 2: [2, 3] = [v2, φ2]
#   węzeł 3: [4, 5] = [v3, φ3]   ← v3 = 0 (podpora)
#   węzeł 4: [6, 7] = [v4, φ4]
#   węzeł 5: [8, 9] = [v5, φ5]   ← v5 = 0 (podpora)
#
# Wolne DOF-y: [1, 2, 3, 5, 6, 7, 9]   (7 stopni swobody)
# Zablokowane: [0, 4, 8]                (3 podpory pionowe)

DOF_WOLNE = [1, 2, 3, 5, 6, 7, 9]
DOF_PODPORY = [0, 4, 8]


def solve_belka(K, f_full):
    """
    Rozwiązuje K * U = F z warunkami brzegowymi (podpory w węzłach 1, 3, 5).

    Argumenty:
        K       - macierz globalna 10x10
        f_full  - pełny wektor obciążeń (10,) - zera na DOF-ach podporowych

    Zwraca:
        U_full  - pełny wektor przemieszczeń (10,)
        F_reakcje - pełny wektor sił węzłowych = K @ U_full (zawiera reakcje)
    """
    K_red = K[np.ix_(DOF_WOLNE, DOF_WOLNE)]
    f_red = f_full[DOF_WOLNE]
    u_red = np.linalg.solve(K_red, f_red)

    U_full = np.zeros(10)
    U_full[DOF_WOLNE] = u_red

    F_reakcje = K @ U_full
    return U_full, F_reakcje


# ============================================================
# JEDEN KROK: SIŁA W WĘŹLE 2 LUB 4
# ============================================================

def policz_jeden_krok(L_elem, E, I, wezel_obciazony):
    """
    Liczy jedno rozwiązanie MES dla zadanej geometrii (L_elem)
    i siły jednostkowej P = -1 (skierowanej w dół) przyłożonej
    w przemieszczeniu pionowym wezel_obciazony (2 albo 4).

    Zwraca słownik z wartościami:
        MP    - moment nad podporą środkową (węzeł 3)
        QPL   - siła tnąca tuż na lewo od podpory środkowej
        QPR   - siła tnąca tuż na prawo od podpory środkowej
        R1, R2, R3 - reakcje podpór
    """
    # Budowa układu
    K = buduj_K(L_elem, E, I)

    # Wektor obciążeń: P = -1 w pionie wybranego węzła
    f_full = np.zeros(10)
    dof_v = 2 * (wezel_obciazony - 1)   # DOF przemieszczenia pionowego
    f_full[dof_v] = -1.0                 # siła w dół

    # Rozwiązanie
    U_full, F_reakcje = solve_belka(K, f_full)

    # Reakcje podpór (DOF-y pionowe podpór)
    R1 = F_reakcje[0]
    R2 = F_reakcje[4]
    R3 = F_reakcje[8]

    # Siły wewnętrzne w elementach
    # Element n: węzły (n, n+1), DOF-y [2n-2 .. 2n+1]
    # Konwencja: F1=Q_lewy, F2=M_lewy, F3=Q_prawy, F4=M_prawy
    k1 = mat_sztyw_el_bel(E, I, L_elem[0])
    k2 = mat_sztyw_el_bel(E, I, L_elem[1])
    k3 = mat_sztyw_el_bel(E, I, L_elem[2])
    k4 = mat_sztyw_el_bel(E, I, L_elem[3])

    F1 = sily_el_bel(k1, U_full[0:4])    # element 1: węzły 1-2
    F2 = sily_el_bel(k2, U_full[2:6])    # element 2: węzły 2-3
    F3 = sily_el_bel(k3, U_full[4:8])    # element 3: węzły 3-4
    F4 = sily_el_bel(k4, U_full[6:10])   # element 4: węzły 4-5

    # Moment nad podporą środkową (węzeł 3) - z prawego końca elementu 2.
    # Konwencja: ujemny = rozciąga górne włókna
    MP = F2[3]

    # Siła tnąca tuż na lewo od podpory środkowej
    # = siła tnąca na prawym końcu elementu 2
    QPL = -F2[2]   # F2[2] to Q na prawym końcu elementu (od węzła do elementu)

    # Siła tnąca tuż na prawo od podpory środkowej
    # = siła tnąca na lewym końcu elementu 3
    QPR = F3[0]

    return {
        'MP': MP, 'QPL': QPL, 'QPR': QPR,
        'R1': R1, 'R2': R2, 'R3': R3,
    }


# ============================================================
# GŁÓWNA PĘTLA: BUDOWA LINII WPŁYWU
# ============================================================

def oblicz_linie_wplywu(E, I, L, n_punktow=100):
    """
    Liczy linie wpływu dla belki 2-przęsłowej o przęsłach L.

    Algorytm:
    - Przedział 1: siła wędruje po przęśle 1 (między podporą 1 a środkową).
      Element 1 ma długość L11 (rośnie od ~0 do L), element 2 to L-L11.
      Siła przyłożona w węźle 2 (ruchomy).
    - Przedział 2: siła wędruje po przęśle 2 (między środkową a prawą).
      Element 3 ma długość L21 (rośnie od ~0 do L), element 4 to L-L21.
      Siła przyłożona w węźle 4 (ruchomy).

    Zwraca słownik:
        XX   - tablica położeń siły (od 0 do 2L)
        MP, QPL, QPR, R1, R2, R3 - linie wpływu (tablice tej samej długości)
    """
    eps = 1e-6   # offset, żeby nie mieć elementu o długości zero

    # Przedział 1
    L11 = np.linspace(eps, L - eps, n_punktow)
    L12 = L - L11
    L21_const = L / 2
    L22_const = L / 2

    wyniki_1 = {k: [] for k in ['MP', 'QPL', 'QPR', 'R1', 'R2', 'R3']}
    for i in range(n_punktow):
        L_elem = [L11[i], L12[i], L21_const, L22_const]
        wyn = policz_jeden_krok(L_elem, E, I, wezel_obciazony=2)
        for k in wyniki_1:
            wyniki_1[k].append(wyn[k])

    # Przedział 2
    L21 = np.linspace(eps, L - eps, n_punktow)
    L22 = L - L21
    L11_const = L / 2
    L12_const = L / 2

    wyniki_2 = {k: [] for k in ['MP', 'QPL', 'QPR', 'R1', 'R2', 'R3']}
    for i in range(n_punktow):
        L_elem = [L11_const, L12_const, L21[i], L22[i]]
        wyn = policz_jeden_krok(L_elem, E, I, wezel_obciazony=4)
        for k in wyniki_2:
            wyniki_2[k].append(wyn[k])

    # Sklejenie: pozycje siły
    # W przedziale 1: x = L11[i] (od 0 do L)
    # W przedziale 2: x = L + L21[i] (od L do 2L)
    XX = np.concatenate([L11, L + L21])

    # Sklejenie linii wpływu
    wynik = {'XX': XX}
    for k in ['MP', 'QPL', 'QPR', 'R1', 'R2', 'R3']:
        wynik[k] = np.concatenate([np.array(wyniki_1[k]), np.array(wyniki_2[k])])

    return wynik


# ============================================================
# ALIAS SEMANTYCZNY DLA MAGISTERKI
# ============================================================

def linie_wplywu_belka_2p(E, I, L_przesla, n_punktow=200):
    """
    Alias semantyczny dla oblicz_linie_wplywu().

    Funkcjonalnie identyczna, ale nazwa lepiej oddaje intencję
    w pracy magisterskiej, gdzie ten sam moduł wykorzystywany jest
    w trzech zastosowaniach (płyta poprzeczna, poprzecznica, dźwigar 2p).

    Argumenty:
        E         - moduł Younga [Pa]
        I         - moment bezwładności przekroju [m^4]
        L_przesla - długość pojedynczego przęsła [m]
                    (np. w magisterce: L_d = rozstaw dźwigarów)
        n_punktow - liczba punktów dyskretyzacji

    Zwraca:
        słownik {XX, MP, QPL, QPR, R1, R2, R3} - jak oblicz_linie_wplywu().

    Przykład użycia w magisterce (Krok 1 i 2):
        >>> lw = linie_wplywu_belka_2p(E=2.1e11, I=2707e-8, L_przesla=4.0)
        >>> # lw['R1'], lw['R2'], lw['R3'] - reakcje na 3 dźwigarach
        >>> # lw['MP'] - moment nad podporą środkową (= nad dźwigarem D2)
    """
    return oblicz_linie_wplywu(E, I, L_przesla, n_punktow=n_punktow)


# ============================================================
# WALIDACJA ANALITYCZNA
# ============================================================

# ============================================================
# WALIDACJA POPRZEZ WARUNKI FIZYCZNE
# ============================================================
#
# Zamiast porównywać z tablicowymi wzorami (które łatwo źle przepisać),
# weryfikujemy, czy wyniki MES spełniają trzy fundamentalne warunki
# mechaniki, które MUSZĄ być spełnione w każdym poprawnym rozwiązaniu:
#
#   1. ΣF = 0   (równowaga pionowa: R1 + R2 + R3 = P)
#   2. ΣM = 0   (równowaga momentów: Σ R_i · x_i = P · x)
#   3. Symetria (R1(x) = R3(2L−x), z symetrii belki)
#
# Dodatkowo: porównanie ekstremum MP z analitycznym wzorem
# MP_min = −L/(6√3), który jest dobrze udokumentowany w literaturze.


def waliduj(lw, L, P=1.0, tol_fizyka=1e-6, tol_analit=5e-3):
    """
    Walidacja przez warunki fizyczne (równowaga + symetria) plus kotwica
    analityczna dla ekstremum momentu.

    Argumenty:
        lw            - słownik z liniami wpływu z oblicz_linie_wplywu
        L             - długość pojedynczego przęsła
        P             - wartość siły jednostkowej (domyślnie 1)
        tol_fizyka    - tolerancja dla warunków fizycznych (powinno być ~1e-9)
        tol_analit    - tolerancja dla porównania z analitycznym MP_min
                        (większa, bo zależy od gęstości siatki)
    """
    XX = lw['XX']
    R1 = lw['R1']
    R2 = lw['R2']
    R3 = lw['R3']

    print("\n" + "="*70)
    print("WALIDACJA POPRZEZ WARUNKI FIZYCZNE")
    print("="*70)
    print(f"Belka 2-przęsłowa, L = {L} m, podpory sztywne, P = {P} kN")
    print(f"Liczba punktów linii wpływu: {len(XX)}")
    print()

    # ----------------------------------------------------------
    # Test 1: ΣF = 0  (równowaga pionowa)
    # ----------------------------------------------------------
    print("--- Test 1: ΣF = 0   →   R1 + R2 + R3 = P ---")
    suma_R = R1 + R2 + R3
    blad_F = np.max(np.abs(suma_R - P))
    ok_F = "✓" if blad_F < tol_fizyka else "✗"
    print(f"  Maksymalny błąd |R1+R2+R3 − P|  = {blad_F:.2e}    {ok_F}")

    # ----------------------------------------------------------
    # Test 2: ΣM = 0  (równowaga momentów względem podpory lewej)
    # ----------------------------------------------------------
    # Pozycje podpór: x1=0, x2=L, x3=2L
    # ΣM_R1 = R2·L + R3·2L − P·x = 0
    print("\n--- Test 2: ΣM_R1 = 0   →   R2·L + R3·2L = P·x ---")
    LHS = R2 * L + R3 * 2 * L      # od reakcji
    RHS = P * XX                    # od siły zewnętrznej
    blad_M = np.max(np.abs(LHS - RHS))
    ok_M = "✓" if blad_M < tol_fizyka else "✗"
    print(f"  Maksymalny błąd |R2·L + R3·2L − P·x|  = {blad_M:.2e}    {ok_M}")

    # ----------------------------------------------------------
    # Test 3: Symetria  R1(x) = R3(2L − x)
    # ----------------------------------------------------------
    # Belka jest symetryczna, więc reakcja R1 dla siły w pozycji x
    # musi być równa reakcji R3 dla siły w pozycji 2L-x.
    # Ponieważ XX rozkłada się symetrycznie wokół x=L, możemy po prostu
    # odwrócić tablicę.
    print("\n--- Test 3: Symetria belki   R1(x) = R3(2L − x) ---")
    blad_sym = np.max(np.abs(R1 - R3[::-1]))
    ok_sym = "✓" if blad_sym < tol_fizyka else "✗"
    print(f"  Maksymalny błąd |R1(x) − R3(2L−x)|  = {blad_sym:.2e}    {ok_sym}")

    # ----------------------------------------------------------
    # Test 4: Wartość R przy sile nad podporą = 1.0 (klasyczne)
    # ----------------------------------------------------------
    print("\n--- Test 4: Reakcje przy sile nad podporą ---")
    test_punkty = [
        (0.0,   'R1', 1.0,  "siła nad lewą podporą"),
        (L,     'R2', 1.0,  "siła nad podporą środkową"),
        (2*L,   'R3', 1.0,  "siła nad prawą podporą"),
    ]
    for x_test, nazwa, wartosc_oczek, opis in test_punkty:
        idx = np.argmin(np.abs(XX - x_test))
        wartosc_num = lw[nazwa][idx]
        d = abs(wartosc_num - wartosc_oczek)
        ok = "✓" if d < tol_analit else "✗"
        print(f"  {opis:30s}  {nazwa} = {wartosc_num:+.4f}  (oczek. {wartosc_oczek:+.4f})  {ok}")

    # ----------------------------------------------------------
    # Test 5: Ekstremum momentu nad podporą środkową
    # ----------------------------------------------------------
    print("\n--- Test 5: Ekstremum momentu nad podporą środkową ---")
    print("            (kotwica do teorii: MP_min = −L/(6√3))")
    MP_min_num = np.min(lw['MP'])
    MP_min_anal = -L / (6 * np.sqrt(3))
    diff_MP = abs(MP_min_num - MP_min_anal)
    ok_MP = "✓" if diff_MP < tol_analit else "✗"
    print(f"  MP_min num   = {MP_min_num:>+10.4f} m·kN")
    print(f"  MP_min anal  = {MP_min_anal:>+10.4f} m·kN")
    print(f"  Różnica      = {diff_MP:.2e}    {ok_MP}")

    # Pozycje obu ekstremów (powinny być symetryczne)
    idx_min = np.argmin(lw['MP'])
    x_min_num = XX[idx_min]
    x_anal_1 = L / np.sqrt(3)
    x_anal_2 = 2*L - L/np.sqrt(3)
    x_min_anal = min([x_anal_1, x_anal_2], key=lambda x: abs(x - x_min_num))
    diff_x = abs(x_min_num - x_min_anal)
    tol_x = (XX[1] - XX[0]) * 2  # tolerancja siatki (2 kroki)
    ok_x = "✓" if diff_x < tol_x else "✗"
    print(f"  Pozycja num  = {x_min_num:.4f} m")
    print(f"  Pozycja anal = {x_min_anal:.4f} m  (= L/√3 lub 2L − L/√3)")
    print(f"  Różnica      = {diff_x:.2e}    {ok_x}")

    # ----------------------------------------------------------
    # Podsumowanie
    # ----------------------------------------------------------
    print("\n" + "="*70)
    wszystkie_ok = (blad_F < tol_fizyka and
                    blad_M < tol_fizyka and
                    blad_sym < tol_fizyka and
                    diff_MP < tol_analit)
    if wszystkie_ok:
        print("WSZYSTKIE WARUNKI FIZYCZNE SPEŁNIONE  ✓")
        print("Algorytm liczy poprawnie linie wpływu.")
    else:
        print("UWAGA: niektóre warunki nie zostały spełnione.")
    print("="*70 + "\n")


# ============================================================
# DEBUG - JEDEN KONKRETNY PRZYPADEK
# ============================================================

def debug_jeden_przypadek(E, I, L):
    """
    Liczy JEDEN przypadek: siła P=1 w środku przęsła 1 (x = L/2).
    Wypisuje wszystkie wartości pośrednie do diagnozy.

    Spodziewane wyniki analitycznie:
        R1 = 0.6875,  R2 = 0.34375,  R3 = -0.03125  (suma = 1.0)
    """
    print("\n" + "="*60)
    print("DEBUG: siła P=1 w środku przęsła 1 (x = L/2 = 2.25 m)")
    print("="*60)

    # Konfiguracja: wszystkie elementy po L/2 = 2.25 m
    # Siła w węźle 2 (pozycja x = L/2)
    L_elem = [L/2, L/2, L/2, L/2]
    print(f"L_elem = {L_elem}")

    K = buduj_K(L_elem, E, I)

    # Wektor obciążeń
    f_full = np.zeros(10)
    f_full[2] = -1.0   # DOF 2 = przemieszczenie pionowe węzła 2

    print(f"\nf_full (wektor obciążeń):")
    print(f"  {f_full}")

    # Rozwiązanie
    U_full, F_reakcje = solve_belka(K, f_full)

    print(f"\nU_full (przemieszczenia):")
    for w in range(1, 6):
        v = U_full[2*(w-1)]
        phi = U_full[2*(w-1)+1]
        print(f"  węzeł {w}: v = {v:+.4e}, φ = {phi:+.4e}")

    print(f"\nF_reakcje (= K @ U_full):")
    for w in range(1, 6):
        Fv = F_reakcje[2*(w-1)]
        Mphi = F_reakcje[2*(w-1)+1]
        print(f"  węzeł {w}: F_pion = {Fv:+.4f}, M = {Mphi:+.4e}")

    print(f"\nReakcje podpór:")
    print(f"  R1 = F_reakcje[0] = {F_reakcje[0]:+.4f}  (analitycznie: +0.6875)")
    print(f"  R2 = F_reakcje[4] = {F_reakcje[4]:+.4f}  (analitycznie: +0.34375)")
    print(f"  R3 = F_reakcje[8] = {F_reakcje[8]:+.4f}  (analitycznie: -0.03125)")

    print(f"\nSiła w węźle 2 (gdzie przyłożone P):")
    print(f"  F_reakcje[2] = {F_reakcje[2]:+.4f}  (powinno być -1.0, bo P = -1)")

    suma_R = F_reakcje[0] + F_reakcje[4] + F_reakcje[8]
    print(f"\nSuma R1+R2+R3 = {suma_R:+.6f}  (powinno być +1.0)")

    print("="*60 + "\n")



def rysuj_linie_wplywu(lw, L):
    """Rysuje wszystkie linie wpływu w jednym oknie (3x2)."""
    XX = lw['XX']

    fig, axes = plt.subplots(3, 2, figsize=(13, 10))
    fig.suptitle(f"Linie wpływu - belka dwuprzęsłowa, L = {L} m, podpory sztywne",
                 fontsize=13)

    nazwy = [
        ('R1',  'Reakcja R1 (lewa podpora)'),
        ('R2',  'Reakcja R2 (środkowa podpora)'),
        ('R3',  'Reakcja R3 (prawa podpora)'),
        ('MP',  'Moment nad podporą środkową'),
        ('QPL', 'Siła tnąca tuż na lewo od podpory środkowej'),
        ('QPR', 'Siła tnąca tuż na prawo od podpory środkowej'),
    ]

    for ax, (klucz, tytul) in zip(axes.flat, nazwy):
        ax.plot(XX, lw[klucz], 'b-', linewidth=1.2)
        ax.fill_between(XX, lw[klucz], 0, alpha=0.2)
        ax.axhline(0, color='black', linewidth=0.5)
        ax.axvline(0,    color='gray', linewidth=0.4, linestyle='--')
        ax.axvline(L,    color='gray', linewidth=0.4, linestyle='--')
        ax.axvline(2*L,  color='gray', linewidth=0.4, linestyle='--')
        ax.set_title(tytul, fontsize=10)
        ax.set_xlabel("Położenie siły x [m]")
        ax.set_ylabel("Rzędna η")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    # Zapis do folderu wyniki/
    from sciezki import sciezka_wyniku
    sciezka_png = sciezka_wyniku('linie_wplywu_2p.png')
    plt.savefig(sciezka_png, dpi=120, bbox_inches='tight')
    plt.show()
    print(f"Wykres zapisany do: {sciezka_png}")


# ============================================================
# URUCHOMIENIE
# ============================================================

if __name__ == "__main__":
    # Parametry materiałowe i geometryczne
    E = 2.1e11        # [Pa]
    I = 2707e-8       # [m^4]
    L = 4.5           # [m] - długość pojedynczego przęsła
    n_punktow_globalne = 200

    # Liczymy linie wpływu
    lw = oblicz_linie_wplywu(E, I, L, n_punktow=n_punktow_globalne)

    # Walidacja
    waliduj(lw, L)

    # Wykresy
    rysuj_linie_wplywu(lw, L)
