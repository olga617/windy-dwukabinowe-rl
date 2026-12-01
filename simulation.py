"""
Silnik symulacji z obsługą dynamicznych parametrów budynku i typów wind.
"""
import random
from collections import deque
import numpy as np
import math

from config import (SPEED, DOOR_TICKS, PHASE_SPAWN_INTERVAL, PHASE_LABEL, USE_GROUPING, USE_REBALANCING)
from rules import (generate_od, assign_deck, get_floor_name, tick_to_time, time_to_phase)


class Passenger:
    _ctr = 0
    def __init__(self, origin, destination):
        Passenger._ctr += 1
        self.pid = Passenger._ctr
        self.origin = origin
        self.destination = destination
        self.direction = 1 if destination > origin else -1
        self.assigned_el = None
        self.assigned_deck = None
        self.pickup_pos = None
        self.dropoff_pos = None
        self.wait_time = 0
        self.total_wait = 0
        self.overridden = False
        self.travel_time = 0
        self.state = "WAITING"
        self._dispatch_state = None
        self._dispatch_action = None
        self._next_state = None
        self._next_known = False

    @property
    def total_time(self):
        return self.total_wait + self.travel_time

    def deck_label(self):
        return "Dolna" if self.assigned_deck == 'lower' else ("Górna (+0.5p)" if self.assigned_deck == 'upper' else "Jedna kabina")


class ElevatorAgent:
    """Winda dwupoziomowa lub jednokabinowa; ruch zrealizowany algorytmem LOOK."""
    def __init__(self, eid, start_floor=0, num_floors=12, capacity=6, is_double_deck=True):
        self.eid = eid
        self.pos = float(start_floor)
        self.floor = start_floor
        self.dir = 0
        self.is_double_deck = is_double_deck

        if self.is_double_deck:
            self.lower_deck = []
            self.upper_deck = []
        else:
            self.deck = []

        self.stops = set()
        self.state = "IDLE"
        self.door_timer = 0
        self.DOOR_TICKS = DOOR_TICKS
        self.num_floors = num_floors
        self.capacity = capacity

    @property
    def total_load(self):
        if self.is_double_deck:
            return len(self.lower_deck) + len(self.upper_deck)
        return len(self.deck)

    @property
    def total_capacity(self):
        return self.capacity * 2 if self.is_double_deck else self.capacity

    @property
    def is_full_lower(self):
        if not self.is_double_deck:
            return len(self.deck) >= self.capacity
        return len(self.lower_deck) >= self.capacity

    @property
    def is_full_upper(self):
        if not self.is_double_deck:
            return len(self.deck) >= self.capacity
        return len(self.upper_deck) >= self.capacity

    def add_stop(self, pos):
        s = int(round(pos))
        max_s = self.num_floors - 1 if not self.is_double_deck else self.num_floors - 2
        if 0 <= s <= max_s:
            self.stops.add(s)

    def _next_target(self):
        if not self.stops:
            return None
        eps = 1e-6
        pos = self.pos
        at_floor = abs(pos - round(pos)) < eps

        if self.dir >= 0:
            ahead = [s for s in self.stops if s >= pos - eps]
            if ahead:
                return min(ahead)
            if at_floor:
                self.dir = -1
                return max(self.stops)
            return math.ceil(pos)
        else:
            ahead = [s for s in self.stops if s <= pos + eps]
            if ahead:
                return max(ahead)
            if at_floor:
                self.dir = 1
                return min(self.stops)
            return math.floor(pos)

    def tick(self, env):
        if self.state == "OPEN":
            self.door_timer -= 1
            if self.door_timer <= 0:
                if self.stops:
                    self.state = "MOVING"
                    if self.dir == 0:
                        t = self._next_target()
                        if t is not None:
                            self.dir = 1 if t > self.pos else -1
                else:
                    self.state = "IDLE"
            return

        if self.state == "IDLE":
            if self.stops:
                self.state = "MOVING"
                if self.dir == 0:
                    t = self._next_target()
                    if t is not None:
                        self.dir = 1 if t > self.pos else -1
            return

        target = self._next_target()
        if target is None:
            if self.total_load == 0:
                self.state = "IDLE";
                self.dir = 0
            return

        if target > self.pos + 1e-6:
            self.dir = 1
        elif target < self.pos - 1e-6:
            self.dir = -1
        if abs(target - self.pos) > 1e-6:
            self.pos += SPEED * self.dir

        arrived = abs(target - self.pos) < 1e-6 or \
                  (self.dir == 1 and self.pos >= target - 1e-6) or \
                  (self.dir == -1 and self.pos <= target + 1e-6)
        if arrived:
            self.pos = float(target);
            self.floor = int(target)
            if target in self.stops:
                self.stops.discard(target)
                self._handle_doors(env)
                self.state = "OPEN";
                self.door_timer = self.DOOR_TICKS
        else:
            self.floor = int(self.pos)

    def _handle_doors(self, env):
        f = self.floor

        if self.is_double_deck:
            for p in list(self.lower_deck):
                if p.destination == f:
                    self.lower_deck.remove(p);
                    p.state = "DELIVERED";
                    env.on_delivered(p)
            for p in list(self.upper_deck):
                if p.destination == f + 1:
                    self.upper_deck.remove(p);
                    p.state = "DELIVERED";
                    env.on_delivered(p)
        else:
            for p in list(self.deck):
                if p.destination == f:
                    self.deck.remove(p);
                    p.state = "DELIVERED";
                    env.on_delivered(p)

        for p in env.passengers:
            if p.state != "WAITING" or p.assigned_el != self.eid or p.pickup_pos != f:
                continue
            deck_type = p.assigned_deck
            full = self.is_full_upper if deck_type == 'upper' else self.is_full_lower
            if full:
                continue

            if deck_type == 'upper':
                self.upper_deck.append(p)
            elif deck_type == 'lower':
                self.lower_deck.append(p)
            else:
                self.deck.append(p)
            self.add_stop(p.dropoff_pos)
            p.state = "RIDING"


class ElevatorEnvironment:
    """Środowisko symulacyjne z obsługą dynamicznych parametrów i typów wind."""

    def __init__(self, agent, traffic_scale=1.0, num_floors=12, num_elevators=3, capacity=6,
                 elevator_types=None, use_grouping=USE_GROUPING, use_rebalancing=USE_REBALANCING, seed=None):
        self.use_grouping = use_grouping
        self.use_rebalancing = use_rebalancing
        self.num_floors = num_floors
        self.num_elevators = num_elevators
        self.capacity = capacity
        self._pending_learn = {}
        self.rng = random.Random(seed)

        if elevator_types is None:
            elevator_types = [True] * num_elevators

        start_floors = [0, num_floors // 3, (num_floors * 2) // 3][:num_elevators]
        while len(start_floors) < num_elevators:
            start_floors.append(0)

        self.elevators = [
            ElevatorAgent(
                i,
                start_floors[i],
                num_floors=num_floors,
                capacity=capacity,
                is_double_deck=elevator_types[i] if i < len(elevator_types) else True
            )
            for i in range(num_elevators)
        ]
        self.agent = agent
        self.traffic_scale = traffic_scale
        self.passengers = []
        self._buf = []
        self._last_dispatched = None
        self.tick_count = 0
        self.log = [f"Kioski DCS aktywne. Algorytm: {agent.name} (Piętra: {num_floors}, Windy: {num_elevators})."]
        self.max_travel = 0
        self.max_wait = 0
        self.total_delivered = 0
        self.spawn_cd = 0
        self.current_phase = 'morning_rush'

        self.phase_stats = {ph: {'n': 0, 'tw': 0, 'tt': 0} for ph in PHASE_SPAWN_INTERVAL}
        self.learn_steps = 0

        HIST = 200
        self.hist_avg_wait = deque(maxlen=HIST)
        self.hist_avg_travel = deque(maxlen=HIST)
        self.hist_throughput = deque(maxlen=HIST)
        self._recent_waits = deque(maxlen=20)
        self._recent_travels = deque(maxlen=20)
        self._throughput_bucket = 0
        self._throughput_ticks = 0

    @property
    def sim_time(self):
        return tick_to_time(self.tick_count)

    @property
    def phase(self):
        h, m = self.sim_time
        return time_to_phase(h, m)

    def _assign_to(self, p, el_idx):
        """Przypisuje pasażera do windy i liczy pokład oraz piętra odbioru/wysadzenia dla konkretnej windy
            dwukabinowa: wg reguł pokładów,
            jednokabinowa: bez przesunięć."""
        el = self.elevators[el_idx]
        p.assigned_el = el_idx
        if el.is_double_deck:
            p.assigned_deck, p.pickup_pos, p.dropoff_pos = assign_deck(
                p.origin, p.destination, self.num_floors)
        else:
            p.assigned_deck, p.pickup_pos, p.dropoff_pos = 'single', p.origin, p.destination

    def _context(self):
        return {"phase": self.phase,
                "waiting": sum(1 for q in self.passengers if q.state == "WAITING")}

    def spawn(self):
        o, d = generate_od(self.phase, num_floors=self.num_floors, rng=self.rng)
        deck, pickup, dropoff = assign_deck(o, d, num_floors=self.num_floors)
        if deck is None: return None

        p = Passenger(o, d)
        ctx = self._context()
        state = self.agent.encode_state(o, d, self.elevators, ctx)

        last = self._last_dispatched
        if last is not None and not last._next_known:
            last._next_state = state
            last._next_known = True
            item = self._pending_learn.pop(last.pid, None)
            if item:
                lp, reward = item
                self.agent.learn(lp._dispatch_state, lp._dispatch_action, reward, lp._next_state)
                self.learn_steps = self.agent.steps
        self._last_dispatched = p

        el_idx = None
        if self.use_grouping:
            el_idx = self._find_elevator_for_floor(o, pickup, deck)
        if el_idx is None:
            el_idx = self.agent.choose(o, d, self.elevators, ctx)

        self._assign_to(p, el_idx)
        p._dispatch_state = state
        p._dispatch_action = el_idx
        self.passengers.append(p)

        el = self.elevators[el_idx]
        el.add_stop(p.pickup_pos)

        if el.floor == p.pickup_pos and el.state in ("IDLE", "OPEN"):
            el._handle_doors(self)
            if p.state == "RIDING":
                el.stops.discard(p.pickup_pos)
            if el.state == "IDLE":
                el.state = "OPEN"
                el.door_timer = el.DOOR_TICKS
        elif el.state == "IDLE":
            el.state = "MOVING"

        if el.dir == 0 and el.state == "MOVING":
            t = el._next_target()
            if t is not None:
                el.dir = 1 if t > el.pos else -1

        self._log(
            f"P{p.pid}: {get_floor_name(o, self.num_floors)}→{get_floor_name(d, self.num_floors)} W{el_idx + 1} [{p.deck_label()}]")
        return p

    def _find_elevator_for_floor(self, origin, pickup_dd, deck_dd):
        """
        Grupowanie: winda, która i tak zatrzyma się na piętrze odbioru.
        Piętro odbioru zależy od typu windy
            pickup_dd dla dwukabinowej,
            origin dla jednokabinowej.
        """
        best, best_score = None, float('inf')
        for i, e in enumerate(self.elevators):
            pos = pickup_dd if e.is_double_deck else origin
            will_stop = pos in e.stops
            already_here = (e.floor == pos and e.state == "OPEN")

            if not (will_stop or already_here):
                continue

            if e.is_double_deck:
                if deck_dd == 'lower' and e.is_full_lower: continue
                if deck_dd == 'upper' and e.is_full_upper: continue
            else:
                if e.total_load >= e.capacity: continue

            dist = abs(e.floor - pos)
            wrong_dir = 0 if (e.dir == 0 or
                              (e.dir == 1 and e.floor <= pos) or
                              (e.dir == -1 and e.floor >= pos)) else 20
            score = dist + wrong_dir + e.total_load * 0.5
            if score < best_score:
                best_score = score
                best = i
        return best

    def on_delivered(self, p):
        self._buf.append(p)
        if p in self.passengers:
            self.passengers.remove(p)

    def tick(self):
        self.tick_count += 1
        ph = self.phase

        if ph != self.current_phase:
            self.current_phase = ph
            self._log(f">>> {PHASE_LABEL[ph]}")

        self.spawn_cd -= 1
        if self.spawn_cd <= 0:
            iv = PHASE_SPAWN_INTERVAL[ph] / self.traffic_scale
            self.spawn_cd = max(1, int(iv * self.rng.uniform(0.7, 1.3)))
            self.spawn()

        if self.use_rebalancing:
            for p in list(self.passengers):
                if p.state == "WAITING" and p.wait_time > 500 and p.wait_time % 100 == 0:
                    self._reassign(p)
            if self.tick_count % 30 == 0:
                self._balance_load()

        for p in self.passengers:
            if p.state == "WAITING":
                p.wait_time += 1
                p.total_wait += 1
            elif p.state == "RIDING":
                p.travel_time += 1

        for p in self.passengers:
            if p.state == "WAITING":
                el = self.elevators[p.assigned_el]
                if p.pickup_pos not in el.stops and abs(el.pos - p.pickup_pos) > 0.5:
                    el.add_stop(p.pickup_pos)

        for el in self.elevators:
            el.tick(self)

        for p in self._buf:
            self.max_travel = max(self.max_travel, p.travel_time)
            self.max_wait = max(self.max_wait, p.total_wait)
            self.total_delivered += 1
            st = self.phase_stats[self.current_phase]
            st['n'] += 1;
            st['tw'] += p.total_wait;
            st['tt'] += p.travel_time

            if not p.overridden:
                reward = self.agent.reward_for_delivery(p)
                if p._next_known:
                    self.agent.learn(p._dispatch_state, p._dispatch_action, reward, p._next_state)
                    self.learn_steps = self.agent.steps
                else:
                    self._pending_learn[p.pid] = (p, reward)

            self._recent_waits.append(p.total_wait)
            self._recent_travels.append(p.travel_time)
            self._throughput_bucket += 1

            self._log(f"✓ P{p.pid} dostarczony | czekał:{p.total_wait}tk jechał:{p.travel_time}tk")
        self._buf.clear()

        self._throughput_ticks += 1
        if self._throughput_ticks >= 50:
            self._throughput_ticks = 0
            if self._recent_waits:
                self.hist_avg_wait.append(float(np.mean(self._recent_waits)))
                self.hist_avg_travel.append(float(np.mean(self._recent_travels)))
            self.hist_throughput.append(float(self._throughput_bucket))
            self._throughput_bucket = 0

    def _reassign(self, p):
        old = p.assigned_el
        loads = [e.total_load for e in self.elevators]
        ni = int(np.argmin(loads))
        if ni == old: ni = (old + 1) % self.num_elevators
        self._assign_to(p, ni)
        p.overridden = True
        p.wait_time = 0
        nel = self.elevators[ni]
        nel.add_stop(p.pickup_pos)
        if nel.state == "IDLE":
            nel.state = "MOVING"
        if nel.dir == 0:
            t = nel._next_target()
            if t is not None: nel.dir = 1 if t > nel.pos else -1
        self._log(f"! P{p.pid} przepięty W{old+1}→W{ni+1}")

    def _balance_load(self):
        idle_els = [e for e in self.elevators
                    if e.state == "IDLE" and not e.stops and e.total_load == 0]
        if not idle_els:
            return

        long_wait = [p for p in self.passengers
                     if p.state == "WAITING" and p.wait_time > 30]
        if not long_wait:
            return

        for idle_el in idle_els:
            candidates = [p for p in long_wait if p.assigned_el != idle_el.eid]
            if not candidates:
                continue
            p = max(candidates, key=lambda x: x.wait_time)
            old = p.assigned_el
            self._assign_to(p, idle_el.eid)
            p.overridden = True
            p.wait_time = max(0, p.wait_time - 30)
            idle_el.add_stop(p.pickup_pos)
            idle_el.state = "MOVING"
            t = idle_el._next_target()
            if t is not None and idle_el.dir == 0:
                idle_el.dir = 1 if t > idle_el.pos else -1
            long_wait.remove(p)
            self._log(f"Balans: P{p.pid} W{old+1}→W{idle_el.eid+1} (czekał {p.wait_time+30}tk)")

    def _log(self, msg):
        self.log.append(msg)
        if len(self.log) > 16: self.log.pop(0)