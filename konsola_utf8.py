"""
konsola_utf8.py — wymusza kodowanie UTF-8 na standardowym wyjściu.

Na Windows domyślne kodowanie konsoli to często cp1250, które nie zawiera
znaków używanych w komunikatach programu (→, √, ★, ✓, ramki ┌─┐ itp.),
przez co pojawia się błąd UnicodeEncodeError.

Wystarczy zaimportować ten moduł na początku skryptu:
    import konsola_utf8
Import sam (jako efekt uboczny) przełącza stdout/stderr na UTF-8.
"""
import sys

for _strumien in (sys.stdout, sys.stderr):
    try:
        _strumien.reconfigure(encoding='utf-8')
    except Exception:
        # starsze wersje Pythona lub nietypowe środowiska — pomijamy
        pass
