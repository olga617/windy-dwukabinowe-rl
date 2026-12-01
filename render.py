"""
Rysowanie budynku, wind i pasażerów jako obraz SVG z uwzględnieniem dynamicznych parametrów.

Funkcja building_svg(env) zwraca kompletny dokument SVG (tekst), który app.py
wyświetla przez st.image. Rysunek powstaje od nowa w każdej klatce na podstawie
bieżącego stanu środowiska, więc moduł nie przechowuje żadnego stanu.

Układ współrzędnych SVG: oś Y rośnie w dół, dlatego piętro o indeksie 0
(poziom -0.5) jest na dole rysunku, a najwyższe piętro na górze.
Wymiary (wysokość piętra, szerokość budynku i kabiny) pochodzą z config.py.
"""
from config import (FLOOR_H, BUILDING_X, BUILDING_W, EL_W)
from rules import get_floor_name

# Kolory
BG = "#0d0f15"
WALL = "#141926"
LOBBY = "#231c37"
FLOOR_LINE = "#1e2432"
FLOOR_TXT = "#414e69"
LOBBY_TXT = "#785aaa"
SHAFT = "#101420"
SHAFT_BORDER = "#283248"
LOWER = "#236cd2"
LOWER_IDLE = "#164182"
UPPER = "#19af6c"
UPPER_IDLE = "#0e583a"
DOOR = "#becde1"
WAIT = (255, 158, 35)
RED = (215, 50, 50)
GREEN = "#32d264"
ORANGE = "#ff9e23"
GRAY = "#6e7d91"
DIM = "#58667f"
WHITE = "#ffffff"

# Układ
MARGIN_TOP = 50
MAX_WAITING_SHOWN = 8
MAX_DRAWN = 6


def rgb_hex(rgb):
    return "#%02x%02x%02x" % rgb


def _fy(idx, num_floors):
    """Y dolnej krawędzi piętra idx w zależności od liczby pięter."""
    return MARGIN_TOP + (num_floors - idx) * FLOOR_H


def _wait_color(wait_time):
    ratio = min(1.0, wait_time / 500)
    r = int(WAIT[0] * (1 - ratio) + RED[0] * ratio)
    g = int(WAIT[1] * (1 - ratio) + RED[1] * ratio)
    b = int(WAIT[2] * (1 - ratio) + RED[2] * ratio)
    return f"rgb({r},{g},{b})"


def _text(x, y, txt, size=11, fill=DIM, anchor="start", weight="normal"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{txt}</text>')


def _passenger_dot(cx, cy, label, r=7):
    return (f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{WHITE}"/>'
            f'<text x="{cx}" y="{cy + 3}" font-size="8" fill="{BG}" '
            f'text-anchor="middle">{label}</text>')


def _cabin(x, y_top, color, doors_open, deck, tag, capacity, num_floors):
    h = FLOOR_H - 2
    out = [f'<rect x="{x}" y="{y_top}" width="{EL_W}" height="{h}" rx="3" fill="{color}"/>']
    if doors_open:
        hw = EL_W // 2 - 3
        out.append(f'<rect x="{x + 2}" y="{y_top + 2}" width="{hw}" height="{h - 4}" rx="2" fill="{DOOR}"/>')
        out.append(f'<rect x="{x + EL_W // 2 + 1}" y="{y_top + 2}" width="{hw}" height="{h - 4}" rx="2" fill="{DOOR}"/>')
    else:
        out.append(f'<line x1="{x + EL_W // 2}" y1="{y_top + 4}" x2="{x + EL_W // 2}" y2="{y_top + h - 5}" '
                   f'stroke="{DOOR}" stroke-width="2"/>')
    for pi, p in enumerate(deck[:MAX_DRAWN]):
        cx = x + 9 + (pi % 3) * 18
        cy = y_top + 11 + (pi // 3) * 16
        out.append(_passenger_dot(cx, cy, get_floor_name(p.destination, num_floors)))
    if len(deck) > MAX_DRAWN:
        out.append(_text(x + EL_W - 4, y_top + 36, f"+{len(deck) - MAX_DRAWN}", 9, WHITE, "end"))
    out.append(_text(x + EL_W - 5, y_top + 12, tag, 10, BG, "end", "bold"))
    return "".join(out)


def building_svg(env):
    num_floors = env.num_floors
    num_elevators = env.num_elevators
    capacity = env.capacity

    right_x = BUILDING_X + BUILDING_W + 12
    width = right_x + MAX_WAITING_SHOWN * 20 + 30
    height = _fy(0, num_floors) + 30

    p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
         f'viewBox="0 0 {width} {height}" font-family="Arial, Helvetica, sans-serif">',
         f'<rect width="{width}" height="{height}" fill="{BG}"/>']

    # Tło budynku (biura i hol parterowy dla idx 0 i 1)
    x0, w0 = BUILDING_X - 8, BUILDING_W + 16
    p.append(f'<rect x="{x0}" y="{MARGIN_TOP - 4}" width="{w0}" height="{_fy(2, num_floors) - MARGIN_TOP + 4}" fill="{WALL}"/>')
    p.append(f'<rect x="{x0}" y="{_fy(2, num_floors)}" width="{w0}" height="{_fy(0, num_floors) - _fy(2, num_floors) + 4}" fill="{LOBBY}"/>')

    # Linie pięter i etykiety
    for idx in range(num_floors):
        y = _fy(idx, num_floors)
        lobby = idx in (0, 1)
        p.append(f'<line x1="{x0}" y1="{y}" x2="{x0 + w0}" y2="{y}" '
                 f'stroke="{"#30264a" if lobby else FLOOR_LINE}" stroke-width="1"/>')
        p.append(_text(BUILDING_X - 60, y - FLOOR_H // 2 + 4, f"P {get_floor_name(idx, num_floors)}",
                       11, LOBBY_TXT if lobby else FLOOR_TXT))
    p.append(f'<line x1="{x0}" y1="{MARGIN_TOP}" x2="{x0 + w0}" y2="{MARGIN_TOP}" stroke="{FLOOR_LINE}"/>')

    # Windy dynamicznie rozmieszczone w szybach
    spacing = (BUILDING_W - num_elevators * EL_W) // (num_elevators + 1)
    for i, el in enumerate(env.elevators):
        x = BUILDING_X + spacing + i * (EL_W + spacing)

        p.append(f'<rect x="{x - 3}" y="{MARGIN_TOP}" width="{EL_W + 6}" height="{_fy(0, num_floors) - MARGIN_TOP}" '
                 f'fill="{SHAFT}" stroke="{SHAFT_BORDER}"/>')

        base = int(el.pos)
        frac = el.pos - base
        y_floor = _fy(base, num_floors) - int(frac * FLOOR_H) - FLOOR_H

        idle = el.state == "IDLE"
        opened = el.state == "OPEN"
        sym = "●" if idle else ("▲" if el.dir > 0 else "▼")
        col = GRAY if idle else (GREEN if el.dir > 0 else ORANGE)

        # Różnicowanie rysowania dla windy dwupoziomowej i jednokabinowej
        if getattr(el, 'is_double_deck', True):
            y_lower = y_floor
            y_upper = y_lower - FLOOR_H
            p.append(_cabin(x, y_upper, UPPER_IDLE if idle else UPPER, opened, el.upper_deck, "G", capacity, num_floors))
            p.append(_cabin(x, y_lower, LOWER_IDLE if idle else LOWER, opened, el.lower_deck, "D", capacity, num_floors))
            p.append(_text(x + 2, y_upper - 8, f"W{i + 1} {sym}", 13, col))
            p.append(_text(x + 2, y_upper - 22, get_floor_name(el.floor, num_floors), 11, DIM))
        else:
            p.append(_cabin(x, y_floor, LOWER_IDLE if idle else LOWER, opened, el.deck, "1x", capacity, num_floors))
            p.append(_text(x + 2, y_floor - 8, f"W{i + 1} {sym}", 13, col))
            p.append(_text(x + 2, y_floor - 22, get_floor_name(el.floor, num_floors), 11, DIM))

    # Oczekujący pasażerowie
    by_floor = {}
    for ps in env.passengers:
        if ps.state == "WAITING":
            by_floor.setdefault(ps.origin, []).append(ps)
    for idx, plist in by_floor.items():
        yc = _fy(idx, num_floors) - FLOOR_H // 2 + 4
        for k, ps in enumerate(plist[:MAX_WAITING_SHOWN]):
            cx = right_x + 8 + k * 20
            col = _wait_color(ps.total_wait)
            p.append(f'<circle cx="{cx}" cy="{yc}" r="7" fill="{col}"/>')
            p.append(f'<text x="{cx}" y="{yc + 3}" font-size="8" fill="{BG}" text-anchor="middle">{ps.assigned_el + 1}</text>')
            p.append(_text(cx, yc - 11, f"→{get_floor_name(ps.destination, num_floors)}", 9, col, "middle"))
        if len(plist) > MAX_WAITING_SHOWN:
            p.append(_text(right_x + 8 + MAX_WAITING_SHOWN * 20, yc + 3,
                           f"+{len(plist) - MAX_WAITING_SHOWN}", 9, DIM))

    # Legenda
    ly = _fy(0, num_floors) + 18
    items = [(UPPER, "Górna (G)"), (LOWER, "Dolna (D)"), (rgb_hex(WAIT), "Oczekujący"), (rgb_hex(RED), "Czeka za długo")]
    lx = BUILDING_X
    for color, label in items:
        p.append(f'<rect x="{lx}" y="{ly - 9}" width="11" height="11" rx="2" fill="{color}"/>')
        p.append(_text(lx + 16, ly, label, 10, DIM))
        lx += 125

    p.append("</svg>")
    return "".join(p)