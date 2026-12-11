from itertools import combinations, product

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# Educational model assumptions; these are not official F1/Pirelli figures.
TYRES = {
    "Soft": (0.0, 0.12, 18),
    "Medium": (0.6, 0.07, 28),
    "Hard": (1.1, 0.04, 40),
}
CLIFF = 0.15

# Track: (default laps, base lap time in seconds, pit loss in seconds, tyre wear)
TRACKS = {
    "Monza (fast)": (53, 83.0, 24.0, "Low"),
    "Monaco (street)": (70, 75.0, 20.0, "Low"),
    "Silverstone": (52, 90.0, 21.0, "High"),
    "Bahrain": (57, 95.0, 23.0, "High"),
    "Custom": (50, 85.0, 22.0, "Normal"),
}


def safety_car_laps(start):
    """Return the four laps covered by a simplified Safety Car period."""
    return set(range(start, start + 4)) if start is not None else set()


def pit_cost(lap, pit_loss, safety_car):
    """A pit stop is modelled as half the normal loss under the Safety Car."""
    return pit_loss / 2 if lap in safety_car else pit_loss


def lap_time(base, tyre, age, wear):
    """Calculate a lap time from base pace, compound offset and tyre age."""
    offset, degradation, tyre_life = TYRES[tyre]
    extra_wear = CLIFF * max(0, age - tyre_life)
    return base + offset + wear * (degradation * age + extra_wear)


def simulate(total_laps, base, wear, pit_loss, tyres, pits, safety_car=None):
    """Return lap-by-lap simulated data. Pit stops occur at the end of a lap."""
    safety_car = safety_car or set()
    rows = []
    stint = 0
    tyre_age = 0

    for lap in range(1, total_laps + 1):
        tyre_age += 1
        current_tyre = tyres[stint]
        time = lap_time(base, current_tyre, tyre_age, wear)

        if lap in safety_car:
            time += base * 0.03  # simplified 3% pace reduction during SC laps
        if lap in pits:
            time += pit_cost(lap, pit_loss, safety_car)

        rows.append({
            "Lap": lap,
            "Tyre": current_tyre,
            "Tyre age": tyre_age,
            "Lap time (s)": round(time, 3),
        })

        if lap in pits:
            stint += 1
            tyre_age = 0

    return pd.DataFrame(rows)


def total_time(laps):
    return float(laps["Lap time (s)"].sum())


def format_time(seconds):
    minutes, remainder = divmod(float(seconds), 60)
    return f"{int(minutes)}:{remainder:06.3f}"


@st.cache_data(show_spinner=False)
def best_strategy(total_laps, base, wear, pit_loss, stops, safety_car_laps_tuple):
    """Search pit-lap and tyre combinations for the fastest valid strategy."""
    safety_car = set(safety_car_laps_tuple)

    # Precompute the time for a stint of each compound and each possible length.
    stint_times = {}
    for tyre in TYRES:
        ages = np.arange(1, total_laps + 1)
        offset, degradation, tyre_life = TYRES[tyre]
        stint_lap_times = (
            base + offset
            + wear * (degradation * ages + CLIFF * np.maximum(0, ages - tyre_life))
        )
        cumulative = np.cumsum(stint_lap_times)
        for length in range(1, total_laps + 1):
            stint_times[(tyre, length)] = float(cumulative[length - 1])

    best = None
    for pits in combinations(range(1, total_laps), stops):
        pit_penalty = sum(pit_cost(lap, pit_loss, safety_car) for lap in pits)
        boundaries = (0, *pits, total_laps)
        stint_lengths = [end - start for start, end in zip(boundaries, boundaries[1:])]

        for tyre_plan in product(TYRES, repeat=stops + 1):
            if len(set(tyre_plan)) < 2:
                continue
            stint_total = sum(
                stint_times[(tyre, length)]
                for tyre, length in zip(tyre_plan, stint_lengths)
            )
            safety_car_penalty = sum(
                base * 0.03 for lap in safety_car if 1 <= lap <= total_laps
            )
            candidate_time = stint_total + pit_penalty + safety_car_penalty

            if best is None or candidate_time < best[0]:
                best = (candidate_time, tyre_plan, pits)

    return best


def strategy_inputs(label, total_laps, defaults):
    st.subheader(label)
    stop_count = st.radio(
        "Number of pit stops", [1, 2], horizontal=True, key=f"{label}_stops"
    )

    if stop_count == 1:
        pit_laps = [
            st.slider(
                "Pit on lap", 1, total_laps - 1, total_laps // 2,
                key=f"{label}_pit1"
            )
        ]
    else:
        first_default = max(1, total_laps // 3)
        second_default = min(total_laps - 1, 2 * total_laps // 3)
        pit_laps = list(st.slider(
            "Pit on laps", 1, total_laps - 1,
            (first_default, second_default), key=f"{label}_pit2"
        ))
        if pit_laps[0] == pit_laps[1]:
            st.error("Choose two different pit-stop laps.")
            st.stop()

    tyre_plan = [
        st.selectbox(
            f"Stint {index + 1} tyre",
            list(TYRES),
            index=list(TYRES).index(defaults[index]),
            key=f"{label}_tyre{index}",
        )
        for index in range(stop_count + 1)
    ]

    if len(set(tyre_plan)) < 2:
        st.warning("Select at least two different dry-weather compounds.")
    return tyre_plan, pit_laps


# ------------------------------ Page setup ------------------------------
st.set_page_config(
    page_title="PITWALL | F1 Strategy Simulator",
    page_icon="🏎️",
    layout="wide",
)

st.title("🏎️ PITWALL — F1 Pit Stop Strategy Simulator")
st.markdown("Build two race plans, compare their predicted times and find the faster strategy.")
st.caption(
    "Educational simulation only. Track, tyre and timing values are illustrative "
    "assumptions, not official F1 data."
)

# ------------------------------ Race settings ---------------------------
with st.sidebar:
    st.header("Race settings")
    driver = st.text_input("Driver / team name", "Team Manav")
    track = st.selectbox("Circuit", list(TRACKS))
    default_laps, default_base, default_pit, default_wear = TRACKS[track]

    total_laps = st.slider(
        "Race distance (laps)", 30, 70, default_laps, key=f"{track}_laps"
    )
    base = st.slider(
        "Base lap time (seconds)", 60.0, 110.0, default_base, 0.5,
        key=f"{track}_base"
    )
    pit_loss = st.slider(
        "Pit-stop time loss (seconds)", 15.0, 30.0, default_pit, 0.5,
        key=f"{track}_pitloss"
    )
    wear_level = st.selectbox(
        "Track tyre wear", ["Low", "Normal", "High"],
        index=["Low", "Normal", "High"].index(default_wear),
        key=f"{track}_wear",
    )
    add_safety_car = st.checkbox("Include a Safety Car period")
    safety_car_start = None
    if add_safety_car:
        safety_car_start = st.slider(
            "Safety Car starts on lap", 1, total_laps - 4, total_laps // 2
        )
    show_lap_data = st.checkbox("Show lap-by-lap data")

safety_car = safety_car_laps(safety_car_start)
wear_multiplier = {"Low": 0.7, "Normal": 1.0, "High": 1.4}[wear_level]

# ------------------------------ Strategy builder ------------------------
st.header("Build your strategies")
column_a, column_b = st.columns(2)

with column_a:
    tyres_a, pits_a = strategy_inputs(
        "Strategy A", total_laps, ["Medium", "Hard", "Soft"]
    )
with column_b:
    tyres_b, pits_b = strategy_inputs(
        "Strategy B", total_laps, ["Soft", "Hard", "Medium"]
    )

race_a = simulate(total_laps, base, wear_multiplier, pit_loss, tyres_a, pits_a, safety_car)
race_b = simulate(total_laps, base, wear_multiplier, pit_loss, tyres_b, pits_b, safety_car)

time_a = total_time(race_a)
time_b = total_time(race_b)
gap = time_a - time_b

# ------------------------------ Results ---------------------------------
st.header("Race results")
metric_a, metric_b, metric_winner = st.columns(3)
metric_a.metric("Strategy A", format_time(time_a), f"{gap:+.2f} s vs B", delta_color="inverse")
metric_b.metric("Strategy B", format_time(time_b), f"{-gap:+.2f} s vs A", delta_color="inverse")
winner = "Tie" if abs(gap) < 0.001 else ("Strategy A" if gap < 0 else "Strategy B")
metric_winner.metric("Faster strategy", winner)

st.write(f"**{driver}** — predicted difference: **{abs(gap):.2f} seconds**.")

summary = pd.DataFrame({
    "Strategy": ["A", "B"],
    "Tyre sequence": [" → ".join(tyres_a), " → ".join(tyres_b)],
    "Pit laps": [", ".join(map(str, pits_a)), ", ".join(map(str, pits_b))],
    "Predicted time": [format_time(time_a), format_time(time_b)],
})
st.dataframe(summary, use_container_width=True, hide_index=True)

# ------------------------------ Required charts -------------------------
st.header("Race visualizations")
chart_left, chart_right = st.columns(2)

with chart_left:
    st.subheader("Lap-time comparison")
    fig1, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(race_a["Lap"], race_a["Lap time (s)"], label="Strategy A", linewidth=2)
    ax1.plot(race_b["Lap"], race_b["Lap time (s)"], label="Strategy B", linewidth=2)
    ax1.set_xlabel("Lap")
    ax1.set_ylabel("Lap time (seconds)")
    ax1.set_title("Lap time by strategy")
    ax1.grid(alpha=0.25)
    ax1.legend()
    fig1.tight_layout()
    st.pyplot(fig1, use_container_width=True)
    plt.close(fig1)

with chart_right:
    st.subheader("Cumulative race-time gap")
    lap_gap = np.cumsum(
        race_a["Lap time (s)"].to_numpy()
        - race_b["Lap time (s)"].to_numpy()
    )
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    ax2.plot(race_a["Lap"], lap_gap, label="A time minus B time", linewidth=2)
    ax2.axhline(0, linewidth=1, linestyle="--")
    ax2.fill_between(race_a["Lap"], lap_gap, 0, alpha=0.18)
    ax2.set_xlabel("Lap")
    ax2.set_ylabel("Cumulative gap (seconds)")
    ax2.set_title("Cumulative strategy gap")
    ax2.grid(alpha=0.25)
    ax2.legend()
    fig2.tight_layout()
    st.pyplot(fig2, use_container_width=True)
    plt.close(fig2)

st.caption("Positive cumulative gap means Strategy B has been faster; negative means Strategy A has been faster.")

# ------------------------------ Data and export -------------------------
if show_lap_data:
    st.subheader("Lap-by-lap data")
    lap_table = pd.DataFrame({
        "Lap": race_a["Lap"],
        "Strategy A (s)": race_a["Lap time (s)"],
        "Strategy B (s)": race_b["Lap time (s)"],
        "Cumulative gap (s)": np.round(lap_gap, 3),
    })
    st.dataframe(lap_table, use_container_width=True, hide_index=True)
else:
    lap_table = pd.DataFrame({
        "Lap": race_a["Lap"],
        "Strategy A (s)": race_a["Lap time (s)"],
        "Strategy B (s)": race_b["Lap time (s)"],
        "Cumulative gap (s)": np.round(lap_gap, 3),
    })

st.download_button(
    "Download lap-time comparison (CSV)",
    data=lap_table.to_csv(index=False).encode("utf-8"),
    file_name="pitwall_race_comparison.csv",
    mime="text/csv",
)

with st.expander("Tyre compound reference"):
    tyre_table = pd.DataFrame(
        [
            (name, offset, degradation, life)
            for name, (offset, degradation, life) in TYRES.items()
        ],
        columns=["Compound", "Pace offset (s)", "Wear coefficient", "Modelled life (laps)"],
    )
    st.dataframe(tyre_table, use_container_width=True, hide_index=True)

# ------------------------------ Race engineer --------------------------
st.header("Race engineer")
st.write("Search the modelled one-stop and two-stop options for the fastest result.")
if st.button("Find the fastest strategy", type="primary"):
    with st.spinner("Checking pit-lap and tyre combinations..."):
        candidates = [
            best_strategy(
                total_laps, base, wear_multiplier, pit_loss, stops,
                tuple(sorted(safety_car))
            )
            for stops in (1, 2)
        ]

    best = min(candidates, key=lambda item: item[0])
    best_seconds, best_tyres, best_pits = best
    st.success(
        f"Fastest modelled option: **{' → '.join(best_tyres)}**; "
        f"pit at lap(s) **{', '.join(map(str, best_pits))}**; "
        f"predicted time **{format_time(best_seconds)}**."
    )

st.divider()
st.caption(
    "PITWALL is a student-built educational model. It simplifies tyre behaviour, "
    "pit-stop loss and Safety Car effects; it is not a real-world race prediction tool."
)
