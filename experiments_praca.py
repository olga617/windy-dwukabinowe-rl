"""
Badania do pracy inżynierskiej (rozdział 5). Nie zmienia żadnego pliku projektu:
importuje agents.py, simulation.py, rules.py i config.py.

Uruchomienie (z folderu projektu):
    python experiments_praca.py                 # pełne badania (30 ziaren, 5 treningów, 2 mln ticków)
    python experiments_praca.py --quick         # krótki test działania skryptu
    python experiments_praca.py --jobs 4        # równolegle na 4 procesach
    python experiments_praca.py --only e1,e3    # tylko wybrane eksperymenty

Eksperymenty:
    e1  porównanie dyspozytorów: szczyt poranny (8-10) i cała doba (8-19), wskaźniki rozszerzone
    e2  zależność od natężenia ruchu (x0.5, x1, x2, x3)
    e3  krzywa uczenia (wynik po kolejnych liczbach ticków treningu)
    e4  wpływ współczynnika dyskontowania gamma
    e5  kontrola: pełne 24 godziny, natężenie x1
Wyniki: pliki CSV w folderze wyniki/ oraz tekst na ekranie.

Metodyka wspólna dla wszystkich eksperymentów:
  - ocena na ziarnach ruchu 1000, 1001, ... - każdy dyspozytor widzi identyczne
    sekwencje pasażerów, więc porównania są sparowane (ziarno po ziarnie),
  - ruch treningowy ma ziarna 10 000 + k, rozłączne z ziarnami oceny,
  - wariant Q jest trenowany niezależnie kilka razy (k = 0, 1, ...); wynik dla
    ziarna oceny to średnia po treningach, a przedział ufności liczony jest
    po ziarnach (opisuje zmienność ruchu, nie zmienność między treningami),
  - czasy w sekundach (1 tick = 1 s); symulacja startuje o 8:00.
"""
import argparse
import csv
import os
import statistics as stats
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from agents import QLearningDispatcherAgent, ClassicDispatcherAgent, RandomDispatcherAgent
from simulation import ElevatorEnvironment, Passenger
from config import PHASE_SPAWN_INTERVAL, PHASE_LABEL

FLOORS, ELEVS = 12, 3
PEAK_TICKS = 2 * 3600            # 8:00-10:00
DAY_TICKS = 11 * 3600            # 8:00-19:00
FULL_TICKS = 24 * 3600           # 8:00-8:00 następnego dnia
OUT_DIR = "wyniki"

# Wspólna konfiguracja dyspozytora uczącego się (nagroda "wait", gamma = 0, stan bez pory doby i liczby oczekujących, cecha l_i = zapełnienie).
BASE = dict(state_phase=False, state_waiting=False, state_stops=False,
            reward_mode="wait", gamma=0.0)
VARIANTS = {
    "Q": BASE,
    "Q+przystanki": dict(BASE, state_stops=True),
    "Q+faza": dict(BASE, state_phase=True, state_waiting=True),
}

METRICS = ["mean_wait", "mean_travel", "mean_total", "p95_wait", "max_wait", "throughput", "pending"]
METRIC_LABEL = {
    "mean_wait": "śr. oczekiwanie [s]", "mean_travel": "śr. jazda [s]",
    "mean_total": "śr. czas całkowity [s]", "p95_wait": "95. percentyl oczekiwania [s]",
    "max_wait": "maks. oczekiwanie [s]", "throughput": "przepustowość [pas./h]",
    "pending": "niedowiezieni na końcu [pas.]",
}

_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
         9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
         16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074,
         23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045}


def tcrit(df):
    """Kwantyl 0,975 rozkładu t-Studenta (przedział ufności 95%)."""
    try:
        from scipy import stats as sps
        return float(sps.t.ppf(0.975, df))
    except Exception:
        return _T975.get(df, 1.96)


def ci(xs):
    if not xs:
        return float("nan"), 0.0
    m = stats.mean(xs)
    if len(xs) < 2:
        return m, 0.0
    return m, tcrit(len(xs) - 1) * stats.stdev(xs) / len(xs) ** 0.5


# Symulacja jednego przebiegu z rejestracją pasażerów
def make_env(agent, seed, scale):
    Passenger._ctr = 0
    return ElevatorEnvironment(agent, traffic_scale=scale, num_floors=FLOORS,
                               num_elevators=ELEVS, seed=seed)


def simulate(agent, seed, scale, ticks):
    """Zwraca wskaźniki jednego przebiegu oraz wskaźniki w podziale na fazy doby.
    Faza pasażera = faza w chwili jego pojawienia się."""
    env = make_env(agent, seed, scale)
    rec = []

    orig_spawn = env.spawn
    def spawn_hook():
        p = orig_spawn()
        if p is not None:
            p._ph = env.phase
        return p
    env.spawn = spawn_hook

    orig_deliver = env.on_delivered
    def deliver_hook(p):
        rec.append((p.total_wait, p.travel_time, getattr(p, "_ph", env.phase)))
        orig_deliver(p)
    env.on_delivered = deliver_hook

    for _ in range(ticks):
        env.tick()

    waits = np.array([r[0] for r in rec], dtype=float)
    trav = np.array([r[1] for r in rec], dtype=float)
    n = len(rec)
    out = {
        "mean_wait": float(waits.mean()), "mean_travel": float(trav.mean()),
        "mean_total": float((waits + trav).mean()),
        "p95_wait": float(np.percentile(waits, 95)), "max_wait": float(waits.max()),
        "throughput": n / (ticks / 3600.0),
        "pending": float(len(env.passengers)), "n": n,
    }
    phases = {}
    for ph in PHASE_SPAWN_INTERVAL:
        sel = [r for r in rec if r[2] == ph]
        if sel:
            w = np.array([r[0] for r in sel], dtype=float)
            t = np.array([r[1] for r in sel], dtype=float)
            phases[ph] = {"n": len(sel), "wait": float(w.mean()), "travel": float(t.mean()),
                          "p95_wait": float(np.percentile(w, 95))}
    out["phases"] = phases
    return out


def evaluate(agent, scale, ticks, seeds):
    return [simulate(agent, s, scale, ticks) for s in seeds]


def train_agent(k, scale, ticks, **kw):
    agent = QLearningDispatcherAgent(num_elevators=ELEVS, num_floors=FLOORS,
                                     save_path=None, seed=k, **kw)
    env = make_env(agent, 10_000 + k, scale)
    for _ in range(ticks):
        env.tick()
    agent.set_eval(True)
    return agent


# Zadania (funkcje najwyższego poziomu, aby dały się uruchomić równolegle)
def task_baseline(args):
    kind, scale, ticks, seeds = args
    agent = RandomDispatcherAgent(seed=0) if kind == "losowy" else ClassicDispatcherAgent()
    return ("base", kind, scale, ticks), evaluate(agent, scale, ticks, seeds)


def task_q(args):
    name, kw, k, tr_scale, tr_ticks, evals, seeds = args
    agent = train_agent(k, tr_scale, tr_ticks, **kw)
    res = {tag: evaluate(agent, sc, tk, seeds) for tag, (sc, tk) in evals.items()}
    info = {"states": len(agent.q), "unseen": agent.unseen / max(1, agent.decisions)}
    return ("q", name, k), res, info


def task_curve(args):
    name, kw, k, scale, checkpoints, eval_scale, eval_ticks, seeds = args
    agent = QLearningDispatcherAgent(num_elevators=ELEVS, num_floors=FLOORS,
                                     save_path=None, seed=k, **kw)
    env = make_env(agent, 10_000 + k, scale)
    done, out = 0, []
    for cp in checkpoints:
        for _ in range(cp - done):
            env.tick()
        done = cp
        agent.set_eval(True)
        res = evaluate(agent, eval_scale, eval_ticks, seeds)
        agent.set_eval(False)
        out.append((cp, res, len(agent.q)))
    return k, out


def run_tasks(fn, tasks, jobs):
    if jobs <= 1:
        return [fn(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        return list(ex.map(fn, tasks))


# Agregacja i zapis
def per_seed(runs_list, metric):
    """runs_list: lista (po treningach) list (po ziarnach) słowników -> średnia po treningach dla ziarna."""
    n_seeds = len(runs_list[0])
    return [stats.mean(r[i][metric] for r in runs_list) for i in range(n_seeds)]


def per_seed_phase(runs_list, phase, key):
    n_seeds = len(runs_list[0])
    out = []
    for i in range(n_seeds):
        vals = [r[i]["phases"][phase][key] for r in runs_list if phase in r[i]["phases"]]
        out.append(stats.mean(vals) if vals else float("nan"))
    return out


def write_csv(name, header, rows):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"   zapisano {path}")


def summary_rows(results, tag_name):
    """results: {dyspozytor: lista (po treningach) list (po ziarnach) słowników}."""
    rows = []
    for d, runs in results.items():
        for m in METRICS:
            mu, h = ci(per_seed(runs, m))
            rows.append([tag_name, d, m, METRIC_LABEL[m], f"{mu:.3f}", f"{h:.3f}"])
    return rows


def diff_rows(results, tag_name, base_names=("losowy", "klasyczny"), metrics=("mean_total", "mean_wait", "mean_travel", "p95_wait")):
    rows = []
    for d, runs in results.items():
        for b in base_names:
            if d == b or b not in results:
                continue
            for m in metrics:
                a = per_seed(runs, m)
                c = per_seed(results[b], m)
                dif = [x - y for x, y in zip(a, c)]
                mu, h = ci(dif)
                verdict = ("istotnie lepszy" if mu + h < 0 else
                           "istotnie gorszy" if mu - h > 0 else "bez istotnej różnicy")
                rows.append([tag_name, d, b, m, f"{mu:+.3f}", f"{h:.3f}", verdict])
    return rows


def print_summary(title, results, metrics=("mean_wait", "mean_travel", "mean_total", "p95_wait", "max_wait", "throughput")):
    print(f"\n=== {title} ===")
    print(f"{'dyspozytor':16}" + "".join(f"{m:>24}" for m in metrics))
    for d, runs in results.items():
        cells = []
        for m in metrics:
            mu, h = ci(per_seed(runs, m))
            cells.append(f"{mu:8.1f} ± {h:5.1f}".rjust(24))
        print(f"{d:16}" + "".join(cells))


# Eksperymenty
def exp_e1(P):
    """Szczyt poranny i cała doba, wszystkie trzy dyspozytory + warianty Q."""
    print("\n##### E1: porównanie dyspozytorów (szczyt 8-10 i doba 8-19), natężenie x1")
    seeds = P.seeds
    evals = {"szczyt": (1.0, PEAK_TICKS), "doba": (1.0, DAY_TICKS)}
    tasks_b = [(k, 1.0, tk, seeds) for k in ("losowy", "klasyczny") for tk in (PEAK_TICKS, DAY_TICKS)]
    tasks_q = [(n, kw, k, 1.0, P.train_ticks, evals, seeds)
               for n, kw in VARIANTS.items() for k in range(P.trainings)]
    base = run_tasks(task_baseline, tasks_b, P.jobs)
    qres = run_tasks(task_q, tasks_q, P.jobs)

    for tag in ("szczyt", "doba"):
        tk = PEAK_TICKS if tag == "szczyt" else DAY_TICKS
        results = {}
        for (_, kind, _, t), res in base:
            if t == tk:
                results[kind] = [res]
        for n in VARIANTS:
            results[n] = [res[tag] for (key, res, info) in qres if key[1] == n]
        print_summary(f"E1 {tag}", results)
        write_csv(f"e1_{tag}_podsumowanie.csv",
                  ["scenariusz", "dyspozytor", "wskaznik", "opis", "srednia", "pol_przedzialu_95"],
                  summary_rows(results, tag))
        write_csv(f"e1_{tag}_roznice.csv",
                  ["scenariusz", "dyspozytor", "wzgledem", "wskaznik", "roznica", "pol_przedzialu_95", "wniosek"],
                  diff_rows(results, tag))
        if tag == "doba":
            rows = []
            for d, runs in results.items():
                for ph in PHASE_SPAWN_INTERVAL:
                    if ph not in ("morning_rush", "mid_morning", "lunch", "afternoon", "evening_rush"):
                        continue
                    w, _ = ci([x for x in per_seed_phase(runs, ph, "wait") if x == x])
                    t, _ = ci([x for x in per_seed_phase(runs, ph, "travel") if x == x])
                    p, _ = ci([x for x in per_seed_phase(runs, ph, "p95_wait") if x == x])
                    n = stats.mean(r[0]["phases"].get(ph, {"n": 0})["n"] for r in runs)
                    if n == 0:
                        continue
                    rows.append([d, PHASE_LABEL[ph], f"{n:.0f}", f"{w:.2f}", f"{t:.2f}", f"{w + t:.2f}", f"{p:.2f}"])
            write_csv("e1_doba_fazy.csv",
                      ["dyspozytor", "faza", "pasazerow_w_przebiegu", "sr_oczekiwanie", "sr_jazda", "sr_calkowity", "p95_oczekiwania"], rows)
    info_rows = [[key[1], key[2], info["states"], f"{info['unseen']:.4f}"] for (key, res, info) in qres]
    write_csv("e1_tablica_q.csv", ["wariant", "trening", "stany_w_tablicy", "decyzje_w_nieznanych_stanach"], info_rows)


def exp_e2(P):
    print("\n##### E2: zależność od natężenia ruchu (cała doba)")
    seeds = P.seeds
    rows_all, diff_all = [], []
    for scale in P.scales:
        tr_ticks = int(P.train_ticks / scale)
        evals = {"doba": (scale, DAY_TICKS)}
        tasks_b = [(k, scale, DAY_TICKS, seeds) for k in ("losowy", "klasyczny")]
        tasks_q = [(n, VARIANTS[n], k, scale, tr_ticks, evals, seeds)
                   for n in ("Q", "Q+przystanki") for k in range(P.trainings)]
        base = run_tasks(task_baseline, tasks_b, P.jobs)
        qres = run_tasks(task_q, tasks_q, P.jobs)
        results = {kind: [res] for (_, kind, _, _), res in base}
        for n in ("Q", "Q+przystanki"):
            results[n] = [res["doba"] for (key, res, _) in qres if key[1] == n]
        print_summary(f"E2 natężenie x{scale}", results,
                      metrics=("mean_wait", "mean_travel", "mean_total", "p95_wait", "throughput"))
        rows_all += summary_rows(results, f"x{scale}")
        diff_all += diff_rows(results, f"x{scale}")
    write_csv("e2_natezenie_podsumowanie.csv",
              ["scenariusz", "dyspozytor", "wskaznik", "opis", "srednia", "pol_przedzialu_95"], rows_all)
    write_csv("e2_natezenie_roznice.csv",
              ["scenariusz", "dyspozytor", "wzgledem", "wskaznik", "roznica", "pol_przedzialu_95", "wniosek"], diff_all)


def exp_e3(P):
    print("\n##### E3: krzywa uczenia (ocena na całej dobie, natężenie x1)")
    seeds = P.seeds
    cps = list(P.checkpoints)
    rows = []
    for name in ("Q", "Q+przystanki"):
        tasks = [(name, VARIANTS[name], k, 1.0, cps, 1.0, DAY_TICKS, seeds) for k in range(P.trainings)]
        res = run_tasks(task_curve, tasks, P.jobs)
        print(f"-- {name}")
        print(f"{'tyki treningu':>14} {'śr. całkowity [s]':>22} {'p95 oczekiwania [s]':>22} {'stany':>8}")
        for i, cp in enumerate(cps):
            runs = [out[i][1] for (_, out) in res]
            states = stats.mean(out[i][2] for (_, out) in res)
            mt, ht = ci(per_seed(runs, "mean_total"))
            mp, hp = ci(per_seed(runs, "p95_wait"))
            mw, hw = ci(per_seed(runs, "mean_wait"))
            print(f"{cp:14d} {mt:12.1f} ± {ht:5.1f} {mp:12.1f} ± {hp:5.1f} {states:8.0f}")
            rows.append([name, cp, f"{mt:.3f}", f"{ht:.3f}", f"{mw:.3f}", f"{hw:.3f}", f"{mp:.3f}", f"{hp:.3f}", f"{states:.0f}"])
    write_csv("e3_krzywa_uczenia.csv",
              ["wariant", "tyki_treningu", "sr_calkowity", "pol_przedzialu_calkowity", "sr_oczekiwanie", "pol_przedzialu_oczekiwanie",
               "p95_oczekiwania", "pol_przedzialu_p95", "stany_w_tablicy"], rows)


def exp_e4(P):
    print("\n##### E4: współczynnik dyskontowania gamma (cała doba, natężenie x1)")
    seeds = P.seeds
    evals = {"doba": (1.0, DAY_TICKS)}
    results = {}
    for g in P.gammas:
        tasks = [(f"Q gamma={g}", dict(BASE, gamma=g), k, 1.0, P.train_ticks, evals, seeds)
                 for k in range(P.trainings)]
        out = run_tasks(task_q, tasks, P.jobs)
        results[f"Q gamma={g}"] = [res["doba"] for (_, res, _) in out]
    base = run_tasks(task_baseline, [(k, 1.0, DAY_TICKS, seeds) for k in ("losowy", "klasyczny")], P.jobs)
    for (_, kind, _, _), res in base:
        results[kind] = [res]
    print_summary("E4 gamma", results, metrics=("mean_wait", "mean_travel", "mean_total", "p95_wait"))
    write_csv("e4_gamma_podsumowanie.csv",
              ["scenariusz", "dyspozytor", "wskaznik", "opis", "srednia", "pol_przedzialu_95"],
              summary_rows(results, "doba"))
    write_csv("e4_gamma_roznice.csv",
              ["scenariusz", "dyspozytor", "wzgledem", "wskaznik", "roznica", "pol_przedzialu_95", "wniosek"],
              diff_rows(results, "doba"))


def exp_e5(P):
    """Kontrola: ocena na pełnych 24 godzinach (8:00-8:00), z fazą nocną."""
    print("\n##### E5: pełne 24 godziny (8:00-8:00), natężenie x1")
    seeds = P.seeds
    evals = {"24h": (1.0, FULL_TICKS)}
    names = ("Q", "Q+przystanki", "Q+faza")
    base = run_tasks(task_baseline, [(k, 1.0, FULL_TICKS, seeds) for k in ("losowy", "klasyczny")], P.jobs)
    qres = run_tasks(task_q, [(n, VARIANTS[n], k, 1.0, P.train_ticks, evals, seeds)
                              for n in names for k in range(P.trainings)], P.jobs)
    results = {kind: [res] for (_, kind, _, _), res in base}
    for n in names:
        results[n] = [res["24h"] for (key, res, _) in qres if key[1] == n]
    print_summary("E5 24 godziny", results)
    write_csv("e5_24h_podsumowanie.csv",
              ["scenariusz", "dyspozytor", "wskaznik", "opis", "srednia", "pol_przedzialu_95"],
              summary_rows(results, "24h"))
    write_csv("e5_24h_roznice.csv",
              ["scenariusz", "dyspozytor", "wzgledem", "wskaznik", "roznica", "pol_przedzialu_95", "wniosek"],
              diff_rows(results, "24h"))
    rows = []
    for d, runs in results.items():
        for ph in PHASE_SPAWN_INTERVAL:
            n = stats.mean(r[0]["phases"].get(ph, {"n": 0})["n"] for r in runs)
            if n == 0:
                continue
            w, _ = ci([x for x in per_seed_phase(runs, ph, "wait") if x == x])
            t, _ = ci([x for x in per_seed_phase(runs, ph, "travel") if x == x])
            p, _ = ci([x for x in per_seed_phase(runs, ph, "p95_wait") if x == x])
            rows.append([d, PHASE_LABEL[ph], f"{n:.0f}", f"{w:.2f}", f"{t:.2f}", f"{w + t:.2f}", f"{p:.2f}"])
    write_csv("e5_24h_fazy.csv",
              ["dyspozytor", "faza", "pasazerow_w_przebiegu", "sr_oczekiwanie", "sr_jazda", "sr_calkowity", "p95_oczekiwania"], rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="krótki test działania skryptu")
    ap.add_argument("--jobs", type=int, default=1, help="liczba procesów równoległych")
    ap.add_argument("--only", default="e1,e2,e3,e4,e5", help="lista eksperymentów, np. e1,e3")
    ap.add_argument("--seeds", type=int, default=None, help="liczba ziaren ruchu w ocenie")
    ap.add_argument("--trainings", type=int, default=None, help="liczba niezależnych treningów")
    ap.add_argument("--out", default="wyniki", help="folder na pliki CSV")
    P = ap.parse_args()

    global OUT_DIR, DAY_TICKS, PEAK_TICKS, FULL_TICKS
    OUT_DIR = P.out
    if P.quick:
        P.seeds = range(1000, 1000 + (P.seeds or 3))
        P.trainings = P.trainings or 2
        P.train_ticks = 100_000
        P.scales = (1.0, 3.0)
        P.checkpoints = [20_000, 50_000, 100_000]
        P.gammas = (0.0, 0.5)
        DAY_TICKS, PEAK_TICKS, FULL_TICKS = 3 * 3600, 3600, 6 * 3600
    else:
        P.seeds = range(1000, 1000 + (P.seeds or 30))
        P.trainings = P.trainings or 5
        P.train_ticks = 2_000_000
        P.scales = (0.5, 1.0, 2.0, 3.0)
        P.checkpoints = [50_000, 100_000, 250_000, 500_000, 1_000_000, 2_000_000, 5_000_000, 10_000_000]
        P.gammas = (0.0, 0.5, 0.9)

    t0 = time.time()
    chosen = [s.strip() for s in P.only.split(",")]
    for name, fn in (("e1", exp_e1), ("e2", exp_e2), ("e3", exp_e3), ("e4", exp_e4), ("e5", exp_e5)):
        if name in chosen:
            fn(P)
            print(f"   (czas od startu: {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
