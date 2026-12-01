"""
Konfiguracja projektu - wszystkie parametry w jednym miejscu.

Wartości z tego pliku są wartościami domyślnymi:
  - część z nich można zmienić w interfejsie (app.py): liczbę pięter i wind, pojemność, parametry Q-learningu, heurystyki środowiska,
  - skrypty eksperymentów (experiments.py, experiments_praca.py) nadpisują wybrane parametry agenta przy jego tworzeniu (np. gamma, cechy stanu).

Jednostki: czas symulacji w tickach, 1 tick = 1 s (TICKS_PER_MIN = 60); położenie wind w indeksach pięter.
"""

# Budynek i windy
NUM_FLOORS = 12
NUM_ELEVATORS = 3
CAPACITY = 6
ELEVATOR_START_FLOORS = [0, 4, 9]

# LOBBY_IDX = [0, 1]
# OFFICE_IDX = list(range(2, 12))
#
# OFFICE_FROM_LOWER = [2, 4, 6, 8, 10]
# OFFICE_FROM_UPPER = [3, 5, 7, 9, 11]

# Fizyka i czas symulacji
SPEED = 0.5
DOOR_TICKS = 8
TICKS_PER_MIN = 3
SIM_START_H = 8

# Heurystyki środowiska
USE_GROUPING = False
USE_REBALANCING = False

# Strumień pasażerów
PHASE_SPAWN_INTERVAL = {
    'morning_rush': 20,
    'mid_morning': 90,
    'lunch': 40,
    'afternoon': 80,
    'evening_rush': 20,
    'night': 300,
}
PHASE_LABEL = {
    'morning_rush': 'Ranny napływ (8 – 10)',
    'mid_morning': 'Poranek (10 – 12)',
    'lunch': 'Przerwa obiadowa (12 – 14)',
    'afternoon': 'Popołudnie (14 – 17)',
    'evening_rush': 'Wieczorny odpływ (17 – 19)',
    'night': 'Noc (19 – 8)',
}

# Q-learning
QL_ALPHA = 0.1               # współczynnik uczenia
QL_GAMMA = 0.5               # współczynnik dyskontowania
QL_EPS_START = 1.0           # początkowe epsilon (prawd. losowego wyboru)
QL_EPS_MIN = 0.05            # minimalne epsilon
QL_EPS_DECAY = 0.998         # mnożnik epsilon po każdej aktualizacji

# Nagroda
REWARD_MODE = "wait"             # "wait" = tylko czas oczekiwania, "total" = oczekiwanie + jazda (stara wersja)
REWARD_WAIT_LONG = 60            # [s] powyżej tego progu czekanie jest karane podwójnie
REWARD_WAIT_LONG_PENALTY = 0.5   # dodatkowa kara za każdą sekundę ponad próg
REWARD_NORM = {                  # (baseline, skala) - centrowanie nagrody, żeby Q było rzędu 1
    "wait": (0.0, 30.0),
    "total": (400.0, 100.0),
}
QL_SAVE_PATH = "q_table.pkl"
QL_STATE_PHASE = True        # grupa pory dnia w stanie
QL_STATE_WAITING = True      # czy liczba oczekujących pasażerów > 2
QL_STATE_STOPS = True            # w stanie: liczba przystanków windy zamiast zapełnienia
PHASE_GROUP = {              # 0 = spokojnie, 1 = szczyt, 2 = przerwa obiadowa
    'mid_morning': 0, 'afternoon': 0, 'night': 0,
    'morning_rush': 1, 'evening_rush': 1,
    'lunch': 2,
}

# Wizualizacja
FLOOR_H = 44
BUILDING_X = 90
BUILDING_W = 530
EL_W = 72

# waga czasu jazdy w nagrodzie (0 = tylko oczekiwanie)
REWARD_TRAVEL_WEIGHT = 0.0