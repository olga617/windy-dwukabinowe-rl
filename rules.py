"""
Reguły budynku i ruchu pasażerów dla wind dwukabinowych (Double-Deck)."""
import random
from config import TICKS_PER_MIN, SIM_START_H


def get_floor_name(idx, num_floors=12):
    """Konwertuje indeks piętra (0..num_floors-1) na nazwę wyświetlaną."""
    if idx == 0:
        return "-0.5"
    if idx == 1:
        return "+0.5"
    return str(idx - 1)


def tick_to_time(tick):
    minutes = SIM_START_H * 60 + tick // TICKS_PER_MIN
    return (minutes // 60) % 24, minutes % 60


def time_to_phase(h, m):
    t = h * 60 + m
    if 8 * 60 <= t < 10 * 60:
        return 'morning_rush'
    elif 10 * 60 <= t < 12 * 60:
        return 'mid_morning'
    elif 12 * 60 <= t < 14 * 60:
        return 'lunch'
    elif 14 * 60 <= t < 17 * 60:
        return 'afternoon'
    elif 17 * 60 <= t < 19 * 60:
        return 'evening_rush'
    else:
        return 'night'


def generate_od(phase, num_floors=12, rng=random):
    """Generuje origin i destination; losowość pochodzi z przekazanego generatora rng."""
    lobby_idx = [0, 1]
    office_idx = list(range(2, num_floors))
    max_idx = num_floors - 1

    office_from_lower = [f for f in office_idx if f % 2 == 0]
    office_from_upper = [f for f in office_idx if f % 2 == 1]
    if not office_from_lower: office_from_lower = office_idx
    if not office_from_upper: office_from_upper = office_idx

    def dest_for_lobby(origin):
        if origin == 0:
            choices = [f for f in office_from_lower if f != max_idx] or [2]
            return rng.choice(choices)
        if origin == 1:
            return rng.choice(office_from_upper)
        return rng.choice(office_idx)

    def lobby_for_office(origin):
        return 1 if origin == max_idx else 0

    def office_to_office():
        o = rng.choice(office_idx)
        return o, rng.choice([x for x in office_idx if x != o])

    if phase == 'morning_rush':
        if rng.random() < 0.85:
            o = rng.choice(lobby_idx)
            return o, dest_for_lobby(o)
        return office_to_office()
    elif phase == 'evening_rush':
        if rng.random() < 0.85:
            o = rng.choice(office_idx)
            return o, lobby_for_office(o)
        return office_to_office()
    elif phase == 'lunch':
        r = rng.random()
        if r < 0.40:
            o = rng.choice(office_idx)
            return o, lobby_for_office(o)
        if r < 0.80:
            o = rng.choice(lobby_idx)
            return o, dest_for_lobby(o)
        return office_to_office()
    else:
        r = rng.random()
        if r < 0.15:
            o = rng.choice(lobby_idx)
            return o, dest_for_lobby(o)
        if r < 0.30:
            o = rng.choice(office_idx)
            return o, lobby_for_office(o)
        return office_to_office()

def assign_deck(origin, destination, num_floors=12):
    """
    Zwraca (kabina, pozycja_odbioru, pozycja_wysadzenia) całkowicie dynamicznie dla budynku o dowolnej liczbie pięter `num_floors`.

    kabina             : 'lower' albo 'upper',
    pozycja_odbioru    : pozycja windy (piętro DOLNEGO pokładu), przy której pasażer wsiada,
    pozycja_wysadzenia : pozycja windy, przy której pasażer wysiada.
    Dla dolnego pokładu pozycje są równe piętrom pasażera, dla górnego - o 1 mniejsze.
    Dla trasy niemożliwej do obsłużenia bez przesiadki zwraca (None, None, None).

    Funkcja dotyczy tylko wind dwukabinowych; windy jednokabinowe odbierają i wysadzają pasażera bezpośrednio na origin i destination (simulation._assign_to).
    """
    max_idx = num_floors - 1

    if origin == max_idx:
        if destination == 0:
            return None, None, None
        return 'upper', max_idx - 1, destination - 1

    if origin == 0 and destination == max_idx:
        return None, None, None

    if destination == max_idx:
        return 'upper', origin - 1, max_idx - 1

    if destination == 0:
        return 'lower', origin, 0

    if origin == 0:
        return 'lower', 0, destination

    can_lower = destination <= (max_idx - 1)
    can_upper = (origin >= 1) and (destination >= 1)

    if can_lower and can_upper:
        return ('lower', origin, destination) if destination % 2 == 0 \
            else ('upper', origin - 1, destination - 1)

    if can_lower:
        return 'lower', origin, destination
    if can_upper:
        return 'upper', origin - 1, destination - 1

    return None, None, None