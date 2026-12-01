"""Eksperymenty: porównanie algorytmów na identycznych strumieniach pasażerów.

Skrypt wstępnych badań (dobór nagrody, cech stanu, natężenia ruchu).
Wyniki do pracy generuje experiments_praca.py, który ma więcej wskaźników,
przedziały ufności z rozkładu t-Studenta i zapis do CSV.

Uruchomienie:  python experiments.py          (porównanie algorytmów)
               python experiments.py sweep    (zależność od natężenia ruchu)
               python experiments.py scale    (zgodność natężenia w treningu i ewaluacji)

Zasada porównania: każdy algorytm jest oceniany na tych samych ziarnach ruchu
(EVAL_SEEDS), czyli na identycznych sekwencjach pasażerów. Dzięki temu różnice
można liczyć parami (ziarno po ziarnie), co eliminuje wpływ losowości ruchu.
Czasy są w sekundach (1 tick = 1 s).
"""
import statistics as stats
import sys

from agents import QLearningDispatcherAgent, ClassicDispatcherAgent, RandomDispatcherAgent
from simulation import ElevatorEnvironment, Passenger

QUICK = True # False = pełny, długi eksperyment
FLOORS, ELEVS = 12, 3
TRAIN_SCALE = 1.0
EVAL_SCALE = 1.0

if QUICK:
    EVAL_SEEDS, EVAL_TICKS = range(1000, 1010), 7_200
    TRAIN_TICKS, N_TRAININGS = 500_000, 3
else:
    EVAL_SEEDS, EVAL_TICKS = range(1000, 1030), 28_800
    TRAIN_TICKS, N_TRAININGS = 2_000_000, 5


def make_env(agent, seed, scale):
    """Nowe środowisko z danym agentem; ziarno wyznacza sekwencję pasażerów."""
    Passenger._ctr = 0
    return ElevatorEnvironment(agent, traffic_scale=scale, num_floors=FLOORS,
                               num_elevators=ELEVS, seed=seed)


def evaluate(agent, scale=EVAL_SCALE):
    """
    Dla każdego ziarna ruchu zwraca (śr. oczekiwanie [s], śr. jazda [s]).

    Średnie liczone są tylko z pasażerów dowiezionych do końca przebiegu.
    Ten sam obiekt agenta służy do wszystkich ziaren. Agent Q-learning powinien być wcześniej przełączony w tryb ewaluacji (set_eval), żeby się nie uczył.
    """
    out = []
    for s in EVAL_SEEDS:
        env = make_env(agent, s, scale)
        for _ in range(EVAL_TICKS):
            env.tick()
        n = sum(v['n'] for v in env.phase_stats.values()) or 1
        out.append((sum(v['tw'] for v in env.phase_stats.values()) / n,
                    sum(v['tt'] for v in env.phase_stats.values()) / n))
    return out


def train(seed, scale=TRAIN_SCALE, ticks=TRAIN_TICKS, **kw):
    """
    Trenuje nowego agenta Q-learning i zwraca go w trybie ewaluacji.

    seed : ziarno agenta (eksploracja); ruch treningowy ma ziarno 10 000 + seed,
            więc nie pokrywa się z ruchem ewaluacyjnym (EVAL_SEEDS),
    kw   : parametry agenta (np. gamma, state_stops, reward_travel_weight).
    Trening to jeden ciągły przebieg symulacji, który obejmuje kolejne doby.
    """
    agent = QLearningDispatcherAgent(num_elevators=ELEVS, num_floors=FLOORS,
                                     save_path=None, seed=seed, **kw)
    env = make_env(agent, 10_000 + seed, scale)
    for _ in range(ticks):
        env.tick()
    agent.set_eval(True)
    return agent


def total(res):
    return [w + t for w, t in res]


def ci(xs):
    m = stats.mean(xs)
    return m, 1.96 * stats.stdev(xs) / len(xs) ** 0.5


def report(name, res):
    w = stats.mean(r[0] for r in res)
    t = stats.mean(r[1] for r in res)
    m, h = ci(total(res))
    print(f"{name:24} razem {m:6.1f} ± {h:4.1f} s   (oczekiwanie {w:5.1f}, jazda {t:5.1f})")


def compare(name, res, base, base_name):
    """
    Porównanie sparowane dwóch algorytmów: różnica czasu całkowitego na każdym ziarnie, następnie średnia różnic z przedziałem ufności.
    Różnica jest istotna, gdy przedział nie zawiera zera (ujemna różnica = algorytm lepszy od bazowego).
    """
    d = [a - b for a, b in zip(total(res), total(base))]    # sparowane: to samo ziarno ruchu
    m, h = ci(d)
    verdict = ("istotnie lepszy" if m + h < 0 else
               "istotnie gorszy" if m - h > 0 else "bez istotnej różnicy")
    print(f"      {name} vs {base_name}: różnica {m:+.1f} ± {h:.1f} s -> {verdict}")


def compare_algorithms():
    """
    Porównanie algorytmów: losowy, klasyczny i warianty Q-learningu różniące się wagą czasu jazdy w nagrodzie oraz trzecią cechą windy w stanie.
    Każdy wariant Q jest trenowany N_TRAININGS razy niezależnie.
    """
    rnd = evaluate(RandomDispatcherAgent(seed=0))
    cls = evaluate(ClassicDispatcherAgent())
    report("losowy", rnd)
    report("klasyczny (koszt)", cls)
    compare("klasyczny", cls, rnd, "losowy")

    base = dict(state_phase=False, state_waiting=False, reward_mode="wait",
                gamma=0.0, ticks=TRAIN_TICKS * 4)
    variants = {
        "Q wait (ref)": dict(base, state_stops=False),
        "Q wait + 0.3 jazda": dict(base, state_stops=False, reward_travel_weight=0.3),
        "Q wait + 1.0 jazda": dict(base, state_stops=False, reward_travel_weight=1.0),
        "Q wait + 0.5 jazda, przystanki": dict(base, state_stops=True, reward_travel_weight=0.5),
    }

    for name, kw in variants.items():
        runs = []
        for k in range(N_TRAININGS):
            agent = train(k, **kw)
            res = evaluate(agent)
            runs.append(res)
            unseen = agent.unseen / max(1, agent.decisions)
            print(f"   {name}, trening {k}: razem {stats.mean(total(res)):6.1f} s, "
                  f"stany: {len(agent.q)}, decyzje w nieznanych stanach: {unseen:.0%}")
        merged = [(stats.mean(r[i][0] for r in runs), stats.mean(r[i][1] for r in runs))
                  for i in range(len(runs[0]))]
        means = [stats.mean(total(r)) for r in runs]
        report(name, merged)
        print(f"      rozrzut między treningami: ±{stats.stdev(means) if len(means) > 1 else 0:.1f} s")
        compare(name, merged, rnd, "losowy")
        compare(name, merged, cls, "klasyczny")


def sweep():
    """Zyskiwanie przydziałem, losowy kontra klasyczny przy różnym natężeniu."""
    print("natężenie | losowy (razem / czek. / jazda)  | klasyczny (razem / czek. / jazda)")
    for scale in (0.5, 1.0, 2.0, 3.0, 4.0):
        r = evaluate(RandomDispatcherAgent(seed=0), scale)
        c = evaluate(ClassicDispatcherAgent(), scale)
        fmt = lambda res: (f"{stats.mean(total(res)):6.1f} / "
                           f"{stats.mean(x[0] for x in res):5.1f} / {stats.mean(x[1] for x in res):5.1f}")
        print(f"   x{scale:<4}  | {fmt(r)} | {fmt(c)}")


def scale_check():
    """Czy zgodność natężenia w treningu i ewaluacji ma znaczenie?"""
    scales = (1.0, 3.0)
    rnd = {s: evaluate(RandomDispatcherAgent(seed=0), s) for s in scales}
    cls = {s: evaluate(ClassicDispatcherAgent(), s) for s in scales}
    for s in scales:
        report(f"losowy ×{s}", rnd[s])
        report(f"klasyczny ×{s}", cls[s])

    for train_scale in scales:
        ticks = int(TRAIN_TICKS * 3 / train_scale)   # podobna liczba pasażerów w treningu
        agent = train(0, scale=train_scale, ticks=ticks,
                      state_phase=False, state_waiting=False)
        print(f"\ntrening ×{train_scale} ({ticks} ticków), stany: {len(agent.q)}")
        for eval_scale in scales:
            res = evaluate(agent, eval_scale)
            report(f"  Q, ewaluacja ×{eval_scale}", res)
            compare("Q", res, rnd[eval_scale], f"losowy ×{eval_scale}")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "sweep":
        sweep()
    elif len(sys.argv) > 1 and sys.argv[1] == "scale":
        scale_check()
    else:
        compare_algorithms()