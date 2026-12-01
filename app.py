"""
Interfejs w przeglądarce (Streamlit).  Uruchomienie:  streamlit run app.py

Warstwy: agents.py (algorytm) -> simulation.py (środowisko) -> render.py (obraz SVG) -> app.py (strona).

Model działania Streamlit:
  - przy każdej interakcji użytkownika (kliknięcie, zmiana suwaka) cały skrypt wykonuje się od nowa, od góry do dołu,
  - dane, które mają przetrwać między wykonaniami (symulacja, agenci, flaga uruchomienia), trzymane są w st.session_state,
  - fragmenty (@st.fragment) mogą odświeżać się samodzielnie, bez wykonywania całego skryptu; parametr run_every ustala, co ile sekund to robią.

Widok na żywo (budynek + statystyki) odświeża się co FRAME_DELAY_S i w każdym odświeżeniu wykonuje kolejne ticki symulacji.
Wykresy odświeżają się rzadziej, co CHARTS_REFRESH_S. Gdy symulacja jest zatrzymana, oba fragmenty stoją.
"""
import json
import time

import pandas as pd
import streamlit as st

from agents import QLearningDispatcherAgent, ClassicDispatcherAgent, RandomDispatcherAgent
from config import (PHASE_LABEL, NUM_FLOORS, NUM_ELEVATORS, CAPACITY,
                    QL_ALPHA, QL_GAMMA, QL_EPS_START, QL_EPS_MIN, QL_EPS_DECAY)
from render import building_svg
from simulation import ElevatorEnvironment, Passenger

st.set_page_config(page_title="Windy dwupoziomowe", layout="wide")

ALGORITHMS = {
    "Q-learning (RL)": QLearningDispatcherAgent,
    "Klasyczny (funkcja kosztu)": ClassicDispatcherAgent,
    "Losowy": RandomDispatcherAgent,
}

FRAME_DELAY_S = 0.2
CHARTS_REFRESH_S = 2.0
AUTOSAVE_EVERY = 500

STATE_NAMES = {"IDLE": "stoi", "MOVING": "jedzie", "OPEN": "drzwi otwarte"}


def get_or_create_agent(algo, params, load_saved):
    """
    Zwraca agenta dla danej konfiguracji z pamięci sesji albo tworzy nowego.
    Klucz zawiera algorytm, parametry i flagę wczytywania, więc zmiana któregoś z nich daje osobnego agenta (wiedza poprzednich konfiguracji się nie gubi).
    Powrót do wcześniejszej konfiguracji przywraca tamtego agenta wraz z tym, czego się nauczył.

    Typy wind i pojemność nie należą do klucza, więc agent jest wspólny dla wszystkich wariantów różniących się tylko tymi ustawieniami.
    """
    if "agent_cache" not in st.session_state:
        st.session_state.agent_cache = {}

    key = (algo, tuple(sorted(params.items())), load_saved)
    if key not in st.session_state.agent_cache:
        agent = ALGORITHMS[algo](**params)
        if load_saved:
            agent.load()
        st.session_state.agent_cache[key] = agent
    return st.session_state.agent_cache[key]


def new_simulation(algo, params, traffic_scale, seed, load_saved, num_floors, num_elevators,
                   capacity, elevator_types, use_grouping, use_rebalancing):
    """
    Tworzy nową symulację z zachowaniem pamięci agenta i zapisuje ją w sesji.
    Budynek, windy i pasażerowie startują od zera (godzina 8:00), a agent pochodzi z pamięci podręcznej, więc uczenie jest kontynuowane.
    """
    Passenger._ctr = 0
    agent = get_or_create_agent(algo, params, load_saved)

    env = ElevatorEnvironment(
        agent,
        traffic_scale=traffic_scale,
        num_floors=num_floors,
        num_elevators=num_elevators,
        capacity=capacity,
        elevator_types=elevator_types,
        use_grouping=use_grouping,
        use_rebalancing=use_rebalancing,
        seed=int(seed) if seed else None,
    )
    for _ in range(5):
        env.spawn()

    st.session_state.env = env
    st.session_state.running = False


# Panel boczny
with st.sidebar:
    st.header("Ustawienia")
    st.caption("Zmiana ustawień (poza natężeniem ruchu) uruchamia symulację od nowa.")

    algo = st.selectbox("Algorytm przydziału", list(ALGORITHMS))

    st.markdown("**Parametry Q-learning**")
    alpha = st.number_input("α – współczynnik uczenia", 0.001, 1.0, float(QL_ALPHA), 0.01, format="%.3f")
    gamma = st.number_input("γ – współczynnik dyskontowania", 0.0, 0.99, float(QL_GAMMA), 0.05)
    eps_start = st.number_input("ε początkowe", 0.0, 1.0, float(QL_EPS_START), 0.05)
    eps_min = st.number_input("ε minimalne", 0.0, 1.0, float(QL_EPS_MIN), 0.01)
    eps_decay = st.number_input("Zanik ε na aktualizację", 0.9, 1.0, float(QL_EPS_DECAY), 0.001, format="%.4f")

    st.markdown("**Parametry budynku**")
    num_floors = st.slider("Liczba pięter", min_value=6, max_value=24, value=NUM_FLOORS, step=1)
    num_elevators = st.slider("Liczba wind", min_value=1, max_value=6, value=NUM_ELEVATORS, step=1)

    elevator_types = []
    for i in range(num_elevators):
        is_dd = st.checkbox(f"Winda W{i + 1} dwupoziomowa (Double-Deck)", value=True, key=f"el_type_{i}")
        elevator_types.append(is_dd)

    capacity = st.number_input("Pojemność pokładu (osób)", min_value=2, max_value=12, value=CAPACITY, step=1)

    st.markdown("**Strumień pasażerów**")
    traffic = st.slider("Natężenie ruchu (×)", 0.25, 3.0, 1.0, 0.25)
    seed = st.number_input("Ziarno losowości (0 = losowe)", 0, 1_000_000, 0, 1)
    load_saved = st.checkbox("Wczytaj zapisaną tabelę Q (jeśli istnieje)", value=True)

    st.markdown("**Heurystyki środowiska**")
    use_grouping = st.checkbox("Grupowanie pasażerów", value=False)
    use_rebalancing = st.checkbox("Przepinanie pasażerów (reassign/balans)", value=False)

    restart_clicked = st.button("Uruchom symulację od nowa")


# Parametry przekazywane do konstruktora agenta.
params = dict(alpha=alpha, gamma=gamma, eps_start=eps_start,
              eps_min=min(eps_min, eps_start), eps_decay=eps_decay,
              num_elevators=num_elevators, num_floors=num_floors)

# Zmiana konfiguracji restartuje symulację.
config_signature = (algo, tuple(sorted(params.items())), tuple(elevator_types), capacity,
                    int(seed), load_saved, use_grouping, use_rebalancing)

if ("env" not in st.session_state
        or st.session_state.get("last_config") != config_signature
        or restart_clicked):
    st.session_state.last_config = config_signature
    new_simulation(
        algo=algo, params=params, traffic_scale=traffic, seed=seed, load_saved=load_saved,
        num_floors=num_floors, num_elevators=num_elevators, capacity=capacity,
        elevator_types=elevator_types, use_grouping=use_grouping, use_rebalancing=use_rebalancing,
    )

env = st.session_state.env
env.traffic_scale = traffic

# Sterowanie główne
st.title("Symulator wind dwukabinowych")

def toggle_running():
    st.session_state.running = not st.session_state.running


c1, c2, c3, c4 = st.columns([1, 1, 1, 3])
c1.button("⏸ Pauza" if st.session_state.running else "▶ Start", width="stretch",
          on_click=toggle_running)

if c2.button("➕ Pasażer", width="stretch"):
    env.spawn()
if c3.button("💾 Zapisz", width="stretch", disabled=not env.agent.learns,
             help="Dostępne tylko dla algorytmów z uczeniem"):
    env.agent.save()
    env._log(f"Zapisano stan agenta ({env.agent.steps} aktualizacji)")
c4.select_slider("Prędkość symulacji (ticków na klatkę)", options=[1, 2, 5, 10, 30, 60],
                 value=1, key="speed")


# Widok na żywo: budynek + statystyki
@st.fragment(run_every=FRAME_DELAY_S if st.session_state.running else None)
def live_view():
    env = st.session_state.env

    if st.session_state.running:
        before = env.tick_count
        for _ in range(st.session_state.speed):
            env.tick()

        if (env.agent.learns and env.agent.steps > 0
                and env.tick_count // AUTOSAVE_EVERY != before // AUTOSAVE_EVERY):
            env.agent.save()

    left, right = st.columns([3, 2])

    with left:
        st.image(building_svg(env))

    with right:
        h, m = env.sim_time
        st.subheader(f"{h:02d}:{m:02d} · {PHASE_LABEL[env.phase]}")

        waiting = sum(1 for p in env.passengers if p.state == "WAITING")
        riding = sum(1 for p in env.passengers if p.state == "RIDING")
        k1, k2, k3 = st.columns(3)
        k1.metric("Oczekujący", waiting)
        k2.metric("W windach", riding)
        k3.metric("Dostarczeni", env.total_delivered)
        k4, k5 = st.columns(2)
        k4.metric("Maks. czas oczekiwania", f"{env.max_wait} s")
        k5.metric("Maks. czas jazdy", f"{env.max_travel} s")

        st.markdown(f"**{env.agent.name}**")
        for label, value in env.agent.panel_rows():
            st.markdown(f"- {label}: **{value}**")

        st.markdown("**Windy**")
        st.dataframe(pd.DataFrame([{
            "Winda": f"W{e.eid + 1}",
            "Piętro": e.floor,
            "Stan": STATE_NAMES[e.state],
            "Pokłady": (f"Dolna: {len(e.lower_deck)} | Górna: {len(e.upper_deck)}"
                        if e.is_double_deck else f"Kabina: {len(e.deck)}"),
        } for e in env.elevators]), hide_index=True, width="stretch")

        rows = [{"Faza": PHASE_LABEL[ph], "Pasażerów": s["n"],
                 "Śr. oczekiwanie": s["tw"] // s["n"] if s["n"] > 0 else 0,
                 "Śr. jazda": s["tt"] // s["n"] if s["n"] > 0 else 0}
                for ph, s in env.phase_stats.items() if s["n"] > 0]
        if rows:
            st.markdown("**Statystyki faz doby (w sekundach)**")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        st.markdown("**Log zdarzeń**")
        st.code("\n".join(env.log[-10:]), language=None)

    # # jedyny mechanizm odświeżania widoku na żywo: pętla samego fragmentu
    # if st.session_state.running:
    #     time.sleep(FRAME_DELAY_S)
    #     st.rerun(scope="fragment")


# Wykresy diagnostyczne
CHARTS = [
    ("Błąd TD (↓ lepiej)", "agent", "hist_td_error"),
    ("Średnia wartość Q", "agent", "hist_mean_q"),
    ("Epsilon ε (eksploracja)", "agent", "hist_epsilon"),
    ("Śr. czas oczekiwania [s] (↓ lepiej)", "env", "hist_avg_wait"),
    ("Śr. czas jazdy [s] (↓ lepiej)", "env", "hist_avg_travel"),
    ("Przepustowość na 50 s (↑ lepiej)", "env", "hist_throughput"),
]


@st.fragment(run_every=CHARTS_REFRESH_S if st.session_state.running else None)
def charts_view():
    env = st.session_state.env
    sources = {"agent": env.agent, "env": env}

    st.subheader(f"Diagnostyka uczenia – {env.agent.name}")
    for row in range(2):
        cols = st.columns(3)
        for col, (title, src, key) in zip(cols, CHARTS[row * 3: row * 3 + 3]):
            data = list(getattr(sources[src], key, None) or [])
            with col:
                st.caption(title)
                if len(data) > 1:
                    st.line_chart(pd.DataFrame({"wartość": data}), height=170)
                else:
                    st.info("Brak danych – uruchom symulację")


# Wywołania główne interfejsu
live_view()
st.divider()
charts_view()

# Sekcja eksportu
st.markdown("---")
with st.expander("📁 Panel eksportu danych do pracy inżynierskiej", expanded=False):
    st.markdown(
        "Tutaj możesz pobrać zebrane w trakcie symulacji statystyki oraz pełną historię "
        "metryk uczenia do wykorzystania w tekście i na wykresach pracy."
    )

    col_exp1, col_exp2 = st.columns(2)

    with col_exp1:
        rows_export = [{"Faza": PHASE_LABEL[ph], "Pasażerów": s["n"],
                        "Śr. oczekiwanie (s)": s["tw"] // s["n"] if s["n"] > 0 else 0,
                        "Śr. jazda (s)": s["tt"] // s["n"] if s["n"] > 0 else 0}
                       for ph, s in env.phase_stats.items() if s["n"] > 0]

        if rows_export:
            csv_data = pd.DataFrame(rows_export).to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Pobierz statystyki faz (CSV)",
                data=csv_data,
                file_name="fazy_doby_statystyki.csv",
                mime="text/csv",
                key="download_csv_phases",
                width="stretch",
            )

    with col_exp2:
        history_export = {
            "hist_avg_wait": list(env.hist_avg_wait),
            "hist_avg_travel": list(env.hist_avg_travel),
            "hist_throughput": list(env.hist_throughput),
        }
        if hasattr(env.agent, "hist_td_error"):
            history_export["hist_td_error"] = list(env.agent.hist_td_error)
            history_export["hist_mean_q"] = list(env.agent.hist_mean_q)
            history_export["hist_epsilon"] = list(env.agent.hist_epsilon)

        st.download_button(
            label="📥 Pobierz historię metryk (JSON)",
            data=json.dumps(history_export, indent=4),
            file_name="historia_symulacji_rl.json",
            mime="application/json",
            key="download_json_history",
            width="stretch",
        )