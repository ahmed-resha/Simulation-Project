import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from manufacturing_simulation import (
    FactoryConfig, STATIONS, compare_factory_scenarios,
    distribution_profile, simulate_factory,
)

st.set_page_config(page_title="FactoryFlow | Production Line Simulator", page_icon="🏭", layout="wide")
st.title("FactoryFlow")
st.caption("Discrete-event smart manufacturing production line simulator")
st.markdown("Model a four-stage factory, investigate machine breakdowns, identify bottlenecks, and compare operational scenarios.")

with st.sidebar:
    st.header("Simulation horizon")
    horizon = st.slider("Shift duration (minutes)", 60, 1440, 480, 30)
    seed = st.number_input("Random seed", 0, 999999, 42)

    st.header("Arrival-time distribution")
    arrival_distribution = st.selectbox("Distribution for time between product arrivals", ["Normal", "Uniform", "Custom"], key="arrival_dist")
    arrival_mean = 5.0
    arrival_std = 1.0
    arrival_min, arrival_max = 1.0, 9.0
    arrival_custom_values = (2.0, 4.0, 6.0, 8.0)
    arrival_custom_probabilities = (0.1, 0.4, 0.4, 0.1)
    if arrival_distribution == "Normal":
        arrival_mean = st.number_input("Mean inter-arrival time (min)", 0.1, 120.0, 5.0, 0.5)
        arrival_std = st.number_input("Inter-arrival standard deviation (min)", 0.0, 120.0, 1.0, 0.25)
        st.caption("Normal samples at or below zero are rejected, so all inter-arrival times remain positive.")
    elif arrival_distribution == "Uniform":
        arrival_min = st.number_input("Minimum inter-arrival time (min)", 0.1, 120.0, 1.0, 0.5)
        arrival_max = st.number_input("Maximum inter-arrival time (min)", 0.1, 240.0, 9.0, 0.5)
    else:
        st.caption("Enter matching comma-separated values and probabilities. Probabilities are normalized automatically.")
        av = st.text_input("Custom inter-arrival values (min)", "2, 4, 6, 8")
        ap = st.text_input("Custom inter-arrival probabilities", "0.1, 0.4, 0.4, 0.1")
        try:
            arrival_custom_values = tuple(float(x.strip()) for x in av.split(",") if x.strip())
            arrival_custom_probabilities = tuple(float(x.strip()) for x in ap.split(",") if x.strip())
        except ValueError:
            st.error("Custom arrival values and probabilities must be numeric.")
            st.stop()

    st.header("Processing-time distribution")
    processing_distribution = st.selectbox("Distribution for all station processing times", ["Normal", "Uniform", "Custom"], key="processing_dist")
    cv = 0.20
    processing_min, processing_max = 0.5, 10.0
    processing_custom_values = (1.0, 2.0, 4.0, 6.0, 8.0)
    processing_custom_probabilities = (0.1, 0.2, 0.4, 0.2, 0.1)
    if processing_distribution == "Normal":
        cv = st.slider("Processing-time coefficient of variation", 0.0, 1.0, 0.20, 0.05)
        st.caption("Each station uses its own mean and standard deviation = mean × CV. Non-positive samples are rejected.")
    elif processing_distribution == "Uniform":
        processing_min = st.number_input("Minimum processing time (min)", 0.1, 120.0, 0.5, 0.5)
        processing_max = st.number_input("Maximum processing time (min)", 0.1, 240.0, 10.0, 0.5)
        st.caption("The same Uniform bounds apply to all four stations.")
    else:
        st.caption("Discrete custom processing-time distribution, shared by all stations.")
        pv = st.text_input("Custom processing values (min)", "1, 2, 4, 6, 8")
        pp = st.text_input("Custom processing probabilities", "0.1, 0.2, 0.4, 0.2, 0.1")
        try:
            processing_custom_values = tuple(float(x.strip()) for x in pv.split(",") if x.strip())
            processing_custom_probabilities = tuple(float(x.strip()) for x in pp.split(",") if x.strip())
        except ValueError:
            st.error("Custom processing values and probabilities must be numeric.")
            st.stop()

    st.header("Station mean times (Normal mode)")
    cutting = st.number_input("Cutting mean (min)", 0.1, 120.0, 3.0, 0.5)
    drilling = st.number_input("Drilling mean (min)", 0.1, 120.0, 4.0, 0.5)
    assembly = st.number_input("Assembly mean (min)", 0.1, 120.0, 5.0, 0.5)
    inspection = st.number_input("Inspection mean (min)", 0.1, 120.0, 2.0, 0.5)

    st.header("Reliability and quality")
    mtbf = st.number_input("Mean time between failures (min)", 1.0, 5000.0, 240.0, 10.0)
    repair = st.number_input("Mean repair time (min)", 0.1, 500.0, 20.0, 1.0)
    defects = st.slider("Defect probability (%)", 0, 50, 4, 1) / 100.0

cfg = FactoryConfig(
    horizon=float(horizon), arrival_distribution=arrival_distribution,
    arrival_mean=float(arrival_mean), arrival_std=float(arrival_std),
    arrival_min=float(arrival_min), arrival_max=float(arrival_max),
    arrival_custom_values=arrival_custom_values, arrival_custom_probabilities=arrival_custom_probabilities,
    processing_distribution=processing_distribution, processing_cv=float(cv),
    processing_min=float(processing_min), processing_max=float(processing_max),
    processing_custom_values=processing_custom_values,
    processing_custom_probabilities=processing_custom_probabilities,
    cutting_mean=float(cutting), drilling_mean=float(drilling), assembly_mean=float(assembly),
    inspection_mean=float(inspection), mtbf=float(mtbf), repair_mean=float(repair),
    defect_probability=float(defects), seed=int(seed),
)

tab1, tab2, tab3, tab4 = st.tabs(["Run & results", "Distribution profiles", "Scenario comparison", "Model explanation"])

with tab1:
    try:
        timeline, stations, summary = simulate_factory(cfg)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    st.subheader("Factory performance")
    metrics = [("Good products", f"{summary['Products completed']:,}"),
               ("Throughput", f"{summary['Throughput (products/hour)']:.1f}/hr"),
               ("Average flow time", f"{summary['Average flow time (min)']:.1f} min"),
               ("Bottleneck", summary["Bottleneck station"])]
    cols = st.columns(4)
    for col, (label, value) in zip(cols, metrics):
        col.metric(label, value)

    st.subheader("Production line")
    st.caption("Products move in FIFO order through each station. The timeline records arrivals, operation starts/completions, breakdowns, repairs and final inspection outcomes.")
    stage_cols = st.columns(4)
    for col, station in zip(stage_cols, STATIONS):
        row = stations.loc[stations["Station"] == station].iloc[0]
        with col:
            st.markdown(f"**{station}**")
            st.metric("Utilization", f"{row['Utilization (%)']:.1f}%")
            st.caption(f"Avg. queue: {row['Average queue length']:.2f} | Failures: {int(row['Failures'])}")

    left, right = st.columns(2)
    with left:
        fig = px.bar(stations, x="Station", y="Utilization (%)", title="Machine utilization by station", text_auto=".1f")
        fig.update_yaxes(range=[0, 100])
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.bar(stations, x="Station", y="Average queue length", title="Average queue by station", text_auto=".2f")
        st.plotly_chart(fig, use_container_width=True)

    fig = px.bar(stations, x="Station", y="Downtime (min)", title="Accumulated machine downtime")
    st.plotly_chart(fig, use_container_width=True)
    left, right = st.columns(2)
    with left:
        st.dataframe(pd.DataFrame({"Metric": list(summary.keys()), "Value": list(summary.values())}), hide_index=True, use_container_width=True)
    with right:
        st.dataframe(stations, hide_index=True, use_container_width=True)
    st.download_button("Download station statistics (CSV)", stations.to_csv(index=False).encode("utf-8"), "factory_station_statistics.csv", "text/csv")
    st.download_button("Download event log (CSV)", timeline.to_csv(index=False).encode("utf-8"), "factory_event_log.csv", "text/csv")
    with st.expander("Inspect event log"):
        st.dataframe(timeline, use_container_width=True, height=350)

with tab2:
    st.subheader("Input probability distributions")
    st.write("These profiles show the probability model currently selected in the sidebar. Custom distributions are discrete probability mass functions; Normal and Uniform profiles are shown as density curves.")
    try:
        arrival_profile = distribution_profile(cfg.arrival_distribution, cfg.arrival_mean, cfg.arrival_std,
            cfg.arrival_min, cfg.arrival_max, cfg.arrival_custom_values, cfg.arrival_custom_probabilities, "Arrival interval")
        processing_profile = distribution_profile(cfg.processing_distribution, cfg.cutting_mean,
            cfg.cutting_mean * cfg.processing_cv, cfg.processing_min, cfg.processing_max,
            cfg.processing_custom_values, cfg.processing_custom_probabilities, "Processing time")
        left, right = st.columns(2)
        with left:
            st.markdown(f"**Inter-arrival time — {cfg.arrival_distribution}**")
            y = "Probability" if "Probability" in arrival_profile else ("Probability mass" if "Probability mass" in arrival_profile else "Probability density")
            fig = px.bar(arrival_profile, x="Value", y=y) if cfg.arrival_distribution == "Custom" else px.line(arrival_profile, x="Value", y=y)
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(arrival_profile, hide_index=True, use_container_width=True)
        with right:
            st.markdown(f"**Processing time — {cfg.processing_distribution}**")
            y = "Probability" if "Probability" in processing_profile else ("Probability mass" if "Probability mass" in processing_profile else "Probability density")
            fig = px.bar(processing_profile, x="Value", y=y) if cfg.processing_distribution == "Custom" else px.line(processing_profile, x="Value", y=y)
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(processing_profile, hide_index=True, use_container_width=True)
    except ValueError as exc:
        st.error(str(exc))

with tab3:
    st.subheader("Compare operating scenarios")
    st.write("Scenarios retain the selected probability distributions and vary arrival pressure, reliability, or drilling capacity.")
    replications = st.slider("Replications per scenario", 5, 100, 25, 5)
    scenarios = {
        "Baseline": cfg,
        "Lower arrival pressure": FactoryConfig(**{**cfg.__dict__, "arrival_mean": cfg.arrival_mean * 1.25}),
        "Improved reliability": FactoryConfig(**{**cfg.__dict__, "mtbf": cfg.mtbf * 1.5, "repair_mean": cfg.repair_mean * 0.75}),
        "Faster drilling": FactoryConfig(**{**cfg.__dict__, "drilling_mean": max(0.1, cfg.drilling_mean * 0.7)}),
    }
    if st.button("Run scenario comparison", type="primary"):
        with st.spinner("Running replicated scenarios..."):
            try:
                st.session_state["factory_scenario_results"] = compare_factory_scenarios(cfg, scenarios, int(replications))
            except ValueError as exc:
                st.error(str(exc))
    if "factory_scenario_results" in st.session_state:
        result = st.session_state["factory_scenario_results"]
        metric = st.selectbox("Metric to compare", ["Products completed", "Throughput (products/hour)", "Average flow time (min)", "Completion rate (%)", "Products scrapped", "WIP at horizon"])
        view = result[result["Metric"] == metric]
        fig = px.bar(view, x="Scenario", y="Mean", error_y="Std. dev.", title=f"Scenario comparison — {metric}")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(result, hide_index=True, use_container_width=True)
        st.download_button("Download scenario results (CSV)", result.to_csv(index=False).encode("utf-8"), "factory_scenario_comparison.csv", "text/csv")

with tab4:
    st.subheader("Conceptual model")
    st.markdown("""
**System boundary:** one product visits four serial stations: Cutting → Drilling → Assembly → Inspection. Each station has one machine and a FIFO queue.

**Random inputs**
- Product inter-arrival intervals: configurable Normal, Uniform, or custom discrete distribution.
- Processing durations: configurable Normal, Uniform, or custom discrete distribution.
- Normal processing uses each station's own mean and a common coefficient of variation.
- Machine time-to-failure and repair duration are exponentially distributed.
- Final inspection independently rejects each completed product according to the configured defect probability.

**Custom distributions:** enter a list of positive values and matching non-negative probabilities. Probabilities are normalized automatically; they do not need to add up to 1. Each simulation draw selects one of the values according to its normalized probability.

**Events and state:** arrival, operation completion, breakdown, and repair. A failed operation restarts from the beginning after repair.

**Performance measures:** good-product throughput, completion rate, mean flow time, machine utilization, downtime, failures, time-weighted average queue length, and estimated bottleneck.

**Assumptions:** one machine per station; unlimited intermediate buffers; no preventive maintenance; unfinished work remains in WIP at the horizon.
""")
    st.info("Use a fixed seed to reproduce a run. Scenario comparison uses repeated runs with matched replication seeds.")
