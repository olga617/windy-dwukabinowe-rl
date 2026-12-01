"""
Agenci dyspozytorscy - decydują, która winda odbierze nowego pasażera.

Wszystkie algorytmy przydziału dziedziczą po DispatcherAgent i mają ten sam interfejs, dzięki czemu środowisko nie musi wiedzieć, który z nich działa.

Moduł zawiera trzy algorytmy:
  - QLearningDispatcherAgent  - tabelaryczny Q-learning (algorytm uczący się),
  - ClassicDispatcherAgent    - heurystyka oparta na funkcji kosztu (punkt odniesienia),
  - RandomDispatcherAgent     - przydział losowy (dolna granica porównania).

Przebieg jednej decyzji (wywołania pochodzą z simulation.ElevatorEnvironment):
  1. pojawia się pasażer -> środowisko woła encode_state() i choose(),
  2. pasażer zostaje dowieziony -> środowisko woła reward_for_delivery(),
  3. przy następnym zgłoszeniu znany jest stan następny -> środowisko woła learn().
"""
import os
import pickle
import random
from collections import deque
import numpy as np
from config import (QL_ALPHA, QL_GAMMA, QL_EPS_START, QL_EPS_MIN, QL_EPS_DECAY, QL_SAVE_PATH, QL_STATE_PHASE, QL_STATE_WAITING, QL_STATE_STOPS,
                    PHASE_GROUP, DOOR_TICKS, SPEED, REWARD_MODE, REWARD_NORM, REWARD_WAIT_LONG, REWARD_WAIT_LONG_PENALTY, REWARD_TRAVEL_WEIGHT)
from rules import assign_deck


class DispatcherAgent:
    """
    Wspólny interfejs algorytmów przydziału wind.
    Atrybuty klasy pełnią rolę wartości domyślnych, dzięki czemu środowisko i interfejs mogą je odczytać dla każdego algorytmu.
    """
    name = "Dyspozytor"
    learns = False
    steps = 0
    reward_mode = REWARD_MODE
    reward_travel_weight = REWARD_TRAVEL_WEIGHT

    def encode_state(self, origin, dest, elevators, ctx=None):
        """
        Zwraca stan zapamiętywany przy pasażerze i przekazywany później do learn().
        Algorytmy bez uczenia nie potrzebują stanu i zwracają None.
        """
        return None

    def choose(self, origin, dest, elevators, ctx=None):
        """Zwraca indeks windy, która ma odebrać pasażera."""
        raise NotImplementedError

    def learn(self, state, action, reward, next_state):
        """Wywoływane po dostarczeniu pasażera. Algorytmy bez uczenia nic nie robią."""
        pass

    def reward_for_delivery(self, passenger):
        """
        Nagroda za obsługę jednego pasażera, liczona w chwili jego dostarczenia.
        Czasy są w tickach symulacji (1 tick = 1 s).

        Tryb "wait" (domyślny) uwzględnia tylko to, na co dyspozytor ma wpływ:
            r = -t_oczekiwania
                - waga_jazdy * t_jazdy
                - kara * max(0, t_oczekiwania - próg)
        Przy domyślnych wartościach (próg 60 s, kara 0.5) każda sekunda oczekiwania ponad próg kosztuje 1.5 zamiast 1.

        Tryb "total" to wcześniejsza definicja nagrody (oczekiwanie + jazda) z premiami i karami progowymi, zachowana dla porównania.
        """
        tw = passenger.total_wait
        if self.reward_mode == "wait":
            return (-tw - self.reward_travel_weight * passenger.travel_time
                    - REWARD_WAIT_LONG_PENALTY * max(0, tw - REWARD_WAIT_LONG))

        # "total" - poprzednia definicja
        r = 500.0 - passenger.total_time
        if passenger.travel_time > 80:
            r -= 3.0 * (passenger.travel_time - 80)
        if tw < 30:
            r += 30.0
        elif tw > 200:
            r -= 50.0
        return r

    def panel_rows(self):
        return []

    def save(self):
        pass

    def load(self):
        return False


class ClassicDispatcherAgent(DispatcherAgent):
    """
    Klasyczny dyspozytor oparty na funkcji kosztu. Wybiera windę o najmniejszym koszcie:
        koszt = dystans do piętra odbioru (w piętrach)
                + kara za jazdę w przeciwnym kierunku (liczba pięter budynku)
                + kara za zaplanowane przystanki (każdy przystanek przeliczony na piętra:
                  DOOR_TICKS * SPEED, czyli tyle pięter, ile winda przejechałaby w czasie otwarcia drzwi)
                + 0.5 * liczba pasażerów w windzie
    Windy z pełnym pokładem odpowiednim dla pasażera są pomijane.
    Pozycja odbioru zależy od typu windy (dwukabinowa: wg pokładu, jednokabinowa: origin).
    Algorytm się nie uczy - jego decyzje zależą wyłącznie od bieżącego stanu wind.
    """
    def __init__(self, **kwargs):
        super().__init__()
        self.name = "Klasyczny (funkcja kosztu)"

    def _cost(self, e, pickup):
        """Koszt obsłużenia pasażera przez windę e, która ma go odebrać z pozycji pickup."""
        dist = abs(e.floor - pickup)
        on_way = (e.state == "IDLE" or e.dir == 0 or
                  (e.dir == 1 and e.floor <= pickup) or
                  (e.dir == -1 and e.floor >= pickup))
        wrong_dir = 0.0 if on_way else float(e.num_floors)
        stops = len(e.stops) * DOOR_TICKS * SPEED
        return dist + wrong_dir + stops + 0.5 * e.total_load

    def choose(self, origin, destination, elevators, ctx=None):
        """Wybiera windę o najmniejszym koszcie spośród wind z wolnym miejscem."""
        deck, pickup_dd, _ = assign_deck(origin, destination, elevators[0].num_floors)

        best, best_key = None, None
        for i, e in enumerate(elevators):
            if e.is_double_deck:
                pickup = pickup_dd if pickup_dd is not None else origin
                full = e.is_full_upper if deck == 'upper' else e.is_full_lower
            else:
                pickup = origin
                full = e.total_load >= e.capacity
            if full:
                continue
            key = (self._cost(e, pickup), e.total_load, i)
            if best_key is None or key < best_key:
                best, best_key = i, key

        if best is None:
            best = min(range(len(elevators)), key=lambda i: (elevators[i].total_load, i))
        return best

    def reward_for_delivery(self, passenger):
        return 0.0

    def panel_rows(self):
        return [
            ("Typ", "Heurystyka (funkcja kosztu)"),
            ("Strategia", "Dystans + kierunek + obciążenie"),
        ]

class QLearningDispatcherAgent(DispatcherAgent):
    """
    Tabelaryczny Q-learning ze strategią epsilon-zachłanną.

    Stan  : zdyskretyzowany opis sytuacji w chwili zgłoszenia (patrz encode_state)
    Akcja : indeks windy (0, 1, 2, ...)
    Nagroda: reward_for_delivery (po dostarczeniu pasażera), przeskalowana

    Aktualizacja:
        Q(s,a) <- Q(s,a) + alpha * [ r + gamma * max_a' Q(s',a') - Q(s,a) ]
    gdzie s' to stan przy następnej decyzji o przydziale.

    Tabela Q jest słownikiem: klucz = krotka stanu, wartość = wektor numpy z wartością Q dla każdej windy.
    Wiersze tworzone są dopiero przy pierwszej aktualizacji danego stanu, więc tabela zawiera tylko stany faktycznie odwiedzone.
    """
    name = "Q-learning"
    learns = True

    def __init__(self, alpha=QL_ALPHA, gamma=QL_GAMMA, eps_start=QL_EPS_START,
                 eps_min=QL_EPS_MIN, eps_decay=QL_EPS_DECAY,
                 reward_baseline=None, reward_scale=None,
                 num_elevators=3, num_floors=12, save_path=None,
                 state_phase=QL_STATE_PHASE, state_waiting=QL_STATE_WAITING,
                 state_stops=QL_STATE_STOPS, reward_mode=REWARD_MODE, reward_travel_weight=REWARD_TRAVEL_WEIGHT, seed=None):
        self.rng = random.Random(seed)
        self.eval_mode = False
        self.decisions = 0
        self.unseen = 0
        self.alpha = alpha
        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_min = eps_min
        self.eps_decay = eps_decay
        self.reward_mode = reward_mode
        self.reward_travel_weight = reward_travel_weight

        norm = REWARD_NORM[reward_mode]
        self.reward_baseline = norm[0] if reward_baseline is None else reward_baseline
        self.reward_scale = norm[1] if reward_scale is None else reward_scale

        self.state_stops = state_stops
        self.num_elevators = num_elevators
        self.num_floors = num_floors
        self.state_phase = state_phase
        self.state_waiting = state_waiting
        self.n_actions = num_elevators

        # osobny plik tabeli Q dla każdej konfiguracji budynku
        base, ext = os.path.splitext(QL_SAVE_PATH)
        self.save_path = save_path or f"{base}_{num_floors}p_{num_elevators}w{ext}"

        self.q = {}
        self.epsilon = eps_start
        self.steps = 0

        HIST = 400
        self.hist_td_error = deque(maxlen=HIST)
        self.hist_mean_q = deque(maxlen=HIST)
        self.hist_epsilon = deque(maxlen=HIST)
        self.hist_reward = deque(maxlen=HIST)

    def set_eval(self, on=True):
        """Tryb ewaluacji: uczenie wyłączone, ε = 0 (wybór czysto zachłanny)."""
        self.eval_mode = on

    def panel_rows(self):
        return [
            ("Aktualizacje Q", str(self.steps)),
            ("Stany w tabeli Q", str(len(self.q))),
            ("Epsilon (eksploracja)", f"{self.epsilon:.3f}"),
            ("α / γ", f"{self.alpha} / {self.gamma}"),
        ]

    def save(self):
        with open(self.save_path, "wb") as f:
            pickle.dump({
                'q': self.q,
                'epsilon': self.epsilon,
                'steps': self.steps,
                'hist_td_error': list(self.hist_td_error),
                'hist_mean_q': list(self.hist_mean_q),
                'hist_epsilon': list(self.hist_epsilon),
                'hist_reward': list(self.hist_reward),
            }, f)

    def load(self):
        if not os.path.exists(self.save_path):
            return False
        try:
            with open(self.save_path, "rb") as f:
                ckpt = pickle.load(f)
            self.q = ckpt['q']
            self.epsilon = ckpt.get('epsilon', self.eps_start)
            self.steps = ckpt.get('steps', 0)
            for key in ('hist_td_error', 'hist_mean_q', 'hist_epsilon', 'hist_reward'):
                getattr(self, key).extend(ckpt.get(key, []))
            return True
        except Exception:
            return False

    def encode_state(self, origin, dest, elevators, ctx=None):
        """
        Dyskretny stan (klucz słownika Q):
            (kierunek pasażera, [pora dnia], [czy dużo oczekujących],
            (dystans, po_drodze, przystanki/obciążenie) dla każdej windy)
        kierunek   : 1 = pasażer jedzie w górę, 0 = w dół
        pora dnia  : grupa fazy doby wg PHASE_GROUP (0 = spokojnie, 1 = szczyt,
                     2 = przerwa obiadowa); tylko gdy state_phase=True
        oczekujący : 0 = najwyżej 2 oczekujących, 1 = więcej; tylko gdy state_waiting=True
        dystans    : 0 = do 2 pięter od miejsca odbioru, 1 = 3-6, 2 = więcej
        po_drodze  : 0 = winda stoi / jedzie w stronę pasażera, 1 = oddala się
        przystanki : 0 = brak, 1 = 1-2, 2 = 3 lub więcej zaplanowanych przystanków
                     (gdy state_stops=False: zapełnienie, 0 = do połowy, 1 = więcej)

        Kolejność wind w krotce jest stała, więc ta sama sytuacja przy innej
        windzie to inny stan (agent uczy się, którą konkretnie windę wybrać).
        """
        num_floors = elevators[0].num_floors
        _, pickup, _ = assign_deck(origin, dest, num_floors)
        if pickup is None:
            pickup = origin

        per_elevator = []
        for e in elevators:
            pk = pickup if e.is_double_deck else origin
            dist = abs(e.floor - pk)
            dist_b = 0 if dist <= 2 else (1 if dist <= 6 else 2)
            on_way = 0 if (e.dir == 0 or e.floor == pk
                           or (e.dir == 1 and e.floor < pk)
                           or (e.dir == -1 and e.floor > pk)) else 1
            if self.state_stops:
                n = len(e.stops)
                last_b = 0 if n == 0 else (1 if n <= 2 else 2)
            else:
                last_b = 0 if e.total_load <= e.total_capacity // 2 else 1
            per_elevator.append((dist_b, on_way, last_b))

        extra = ()
        if ctx is not None:
            if self.state_phase:
                extra += (PHASE_GROUP[ctx["phase"]],)
            if self.state_waiting:
                extra += (0 if ctx["waiting"] <= 2 else 1,)

        return (1 if dest > origin else 0,) + extra + tuple(per_elevator)

    def choose(self, origin, dest, elevators, ctx=None):
        """Epsilon-zachłanny wybór windy (przepełnione kabiny są wykluczone)."""
        state = self.encode_state(origin, dest, elevators, ctx)
        deck, _, _ = assign_deck(origin, dest, elevators[0].num_floors)

        allowed = []
        for i, e in enumerate(elevators):
            if deck == 'lower' and e.is_full_lower: continue
            if deck == 'upper' and e.is_full_upper: continue
            allowed.append(i)
        if not allowed:
            allowed = list(range(len(elevators)))

        self.decisions += 1
        eps = 0.0 if self.eval_mode else self.epsilon
        if self.rng.random() < eps:
            return self.rng.choice(allowed)

        q_row = self.q.get(state)
        if q_row is None:
            self.unseen += 1
            return self.rng.choice(allowed)

        best_val = max(q_row[i] for i in allowed)
        best = [i for i in allowed if q_row[i] == best_val]
        return self.rng.choice(best)

    def learn(self, state, action, reward, next_state):
        """
        Jedna aktualizacja Q-learning. next_state=None oznacza stan końcowy.

        state, action : stan i wybrana winda zapamiętane przy przydziale pasażera,
        reward        : nagroda z reward_for_delivery (przed normalizacją),
        next_state    : stan przy następnym zgłoszeniu po tym przydziale.
        """
        if self.eval_mode:
            return

        r = (reward - self.reward_baseline) / self.reward_scale

        q_row = self.q.setdefault(state, np.zeros(self.n_actions))

        if next_state is None:
            target = r
        else:
            next_row = self.q.get(next_state)
            future = float(next_row.max()) if next_row is not None else 0.0
            target = r + self.gamma * future

        td_error = target - q_row[action]
        q_row[action] += self.alpha * td_error

        self.steps += 1
        self.epsilon = max(self.eps_min, self.epsilon * self.eps_decay)

        self.hist_td_error.append(float(abs(td_error)))
        self.hist_mean_q.append(float(q_row[action]))
        self.hist_epsilon.append(float(self.epsilon))
        self.hist_reward.append(float(r))

class RandomDispatcherAgent(DispatcherAgent):
    """Losowy przydział spośród wind bez pełnego pokładu (dolna granica porównania)."""
    name = "Losowy"

    def __init__(self, seed=None, **kwargs):
        super().__init__()
        self.rng = random.Random(seed)

    def choose(self, origin, destination, elevators, ctx=None):
        """Losuje windę spośród tych, w których pokład pasażera ma wolne miejsce."""
        deck, _, _ = assign_deck(origin, destination, elevators[0].num_floors)
        allowed = []
        for i, e in enumerate(elevators):
            if e.is_double_deck:
                full = e.is_full_upper if deck == 'upper' else e.is_full_lower
            else:
                full = e.total_load >= e.capacity
            if not full:
                allowed.append(i)
        return self.rng.choice(allowed or list(range(len(elevators))))

    def reward_for_delivery(self, passenger):
        return 0.0

    def panel_rows(self):
        return [("Typ", "Losowy")]