import simulation
from agents import QLearningDispatcherAgent, ClassicDispatcherAgent
from config import PHASE_SPAWN_INTERVAL
from rules import generate_od, assign_deck
from simulation import ElevatorEnvironment, Passenger


# Konfiguracje: wyjątki, tablica Q, utknięci pasażerowie
def run(algo, floors, elevs, ticks=6000, seed=1):
    Passenger._ctr = 0
    agent = algo(num_elevators=elevs, num_floors=floors, save_path=None)
    env = ElevatorEnvironment(agent, num_floors=floors, num_elevators=elevs, seed=seed)

    spawned = []
    orig = env.spawn
    def spy():
        p = orig()
        if p:
            spawned.append(p)
        return p
    env.spawn = spy

    for _ in range(ticks):
        env.tick()

    old = spawned[:int(len(spawned) * 0.7)]
    stuck = [p for p in old if p.state != "DELIVERED"]

    ok_q = True
    if hasattr(agent, "q"):
        ok_q = all(len(v) == elevs for v in agent.q.values())

    print(f"{algo.__name__[:8]:8} {floors:2}p {elevs}w | "
          f"wygenerowani={len(spawned):4} dostarczeni={env.total_delivered:4} "
          f"utknięci={len(stuck):3} | tablica Q ma {elevs} akcje: {ok_q}")
    return stuck


print("--- konfiguracje ---")
for algo in (QLearningDispatcherAgent, ClassicDispatcherAgent):
    for floors, elevs in [(12, 3), (12, 1), (12, 6), (13, 3), (15, 4), (24, 4), (6, 2)]:
        run(algo, floors, elevs)


# Generator ruchu i trasy
print("\n--- trasy ---")
for floors in (12, 13, 15, 24):
    impossible, none, top = 0, 0, 0
    for ph in PHASE_SPAWN_INTERVAL:
        for _ in range(3000):
            o, d = generate_od(ph, floors)
            impossible += (o == 0 and d == floors - 1)
            top += (o == floors - 1)
            none += assign_deck(o, d, floors)[0] is None
    print(f"{floors:2}p: trasy 0->ostatnie = {impossible} (ma być 0), "
          f"z najwyższego piętra = {top} (ma być > 0), assign_deck zwraca None = {none} (ma być 0)")


# Typy wind i pojemność pokładów
def run_mix(types, floors=12, ticks=6000, scale=1.0, seed=2):
    Passenger._ctr = 0
    agent = QLearningDispatcherAgent(num_elevators=len(types), num_floors=floors, save_path=None)
    env = ElevatorEnvironment(agent, traffic_scale=scale, num_floors=floors,
                              num_elevators=len(types), elevator_types=types, seed=seed)
    spawned = []
    orig = env.spawn
    def spy():
        p = orig()
        if p:
            spawned.append(p)
        return p
    env.spawn = spy

    max_dd = 0
    for _ in range(ticks):
        env.tick()
        for e in env.elevators:
            if e.is_double_deck:
                assert len(e.lower_deck) <= env.capacity and len(e.upper_deck) <= env.capacity
                max_dd = max(max_dd, e.total_load)
            else:
                assert len(e.deck) <= env.capacity
    old = spawned[:int(len(spawned) * 0.7)]
    stuck = [p for p in old if p.state != "DELIVERED"]
    print(f"{types} x{scale}: wygenerowani={len(spawned)} dostarczeni={env.total_delivered} "
          f"utknięci={len(stuck)} max obciążenie DD={max_dd} (pojemność pokładu={env.capacity})")


print("\n--- typy wind i pojemność ---")
run_mix([False, False, False])                  # same jednokabinowe, normalny ruch
run_mix([False, False, False], scale=3.0)       # przeciążenie (utknięci możliwi)
run_mix([True, False, True], scale=3.0)         # mieszane
run_mix([True, True, True], scale=3.0)          # same dwukabinowe (max obciążenie ma dojść do 2x pojemność)


# Wsiadanie przy stojącej windzie
def fresh():
    Passenger._ctr = 0
    return ElevatorEnvironment(ClassicDispatcherAgent(), num_floors=12, num_elevators=3, seed=3)


print("\n--- wsiadanie przy stojącej windzie ---")
real_od = simulation.generate_od
simulation.generate_od = lambda phase, num_floors=12, rng=None: (0, 4)
try:
    env = fresh(); el = env.elevators[0]            # winda 0 stoi na piętrze 0
    p = env.spawn()
    print("IDLE:", "OK" if p.state == "RIDING" and 0 not in el.stops else "BŁĄD", p.state)

    env = fresh(); el = env.elevators[0]
    el.state, el.door_timer = "OPEN", 5             # drzwi otwarte na piętrze 0
    p = env.spawn()
    print("OPEN:", "OK" if p.state == "RIDING" and 0 not in el.stops else "BŁĄD", p.state)
finally:
    simulation.generate_od = real_od


# Brak zawracania w połowie szybu
print("\n--- brak zawracania w połowie szybu ---")
env = fresh(); el = env.elevators[1]
el.pos, el.floor, el.dir, el.state = 3.4, 3, 1, "MOVING"
el.stops = {5, 3}                                   # 3 jest już za windą
hist = []
for _ in range(400):
    el.tick(env); hist.append(el.pos)
first_down = next((i for i in range(1, len(hist)) if hist[i] < hist[i - 1] - 1e-9), None)
ok = first_down is not None and hist[first_down - 1] >= 5.0 - 1e-6 and 3 not in el.stops
print("zawracanie dopiero na 5 i przystanek 3 obsłużony:", "OK" if ok else "BŁĄD")


# total_wait nie jest zerowany
print("\n--- total_wait nie jest zerowany ---")
Passenger._ctr = 0
ag = QLearningDispatcherAgent(num_elevators=1, num_floors=12, save_path=None)
env = ElevatorEnvironment(ag, traffic_scale=3.0, num_floors=12, num_elevators=1, seed=4)
last, bad, resets = {}, 0, 0
for _ in range(6000):
    env.tick()
    for p in env.passengers:
        if p.state == "WAITING":
            if p.total_wait < last.get(p.pid, 0):
                bad += 1
            last[p.pid] = p.total_wait
            if p.total_wait > p.wait_time:
                resets += 1
print(f"spadki total_wait: {bad} (ma być 0); obserwacji po resecie wait_time: {resets} "
      f"(bez przepinania ma być 0)")


# Strumień pasażerów jest identyczny niezależnie od algorytmu
print("\n--- ten sam strumień pasażerów dla różnych algorytmów ---")
def stream(agent, seed=5, ticks=3000):
    Passenger._ctr = 0
    env = ElevatorEnvironment(agent, num_floors=12, num_elevators=3, seed=seed)
    out = []
    orig = env.spawn
    def spy():
        p = orig()
        if p:
            out.append((env.tick_count, p.origin, p.destination))
        return p
    env.spawn = spy
    for _ in range(ticks):
        env.tick()
    return out

a = stream(QLearningDispatcherAgent(num_elevators=3, num_floors=12, save_path=None))
b = stream(ClassicDispatcherAgent())
print("identyczny strumień:", "OK" if a == b else "BŁĄD", f"({len(a)} pasażerów)")