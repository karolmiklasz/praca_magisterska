"""
sciezki.py — pomocnik ścieżek do zapisu wyników.

Wszystkie moduły zapisują wykresy PNG do folderu `wyniki/` obok skryptów,
korzystając z funkcji sciezka_wyniku('nazwa.png').
"""
import os


def sciezka_wyniku(nazwa_pliku):
    """Zwraca ścieżkę do pliku w folderze wyniki/ (tworzy folder, jeśli brak)."""
    katalog = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'wyniki')
    os.makedirs(katalog, exist_ok=True)
    return os.path.join(katalog, nazwa_pliku)
