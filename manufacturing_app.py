import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from manufacturing_simulation import FactoryConfig, STATIONS, compare_factory_scenarios, simulate_factory

st.set_page_config(page_title="FactoryFlow | Production Line Simulator", page_icon="🏭", layout="wide")
st.title("FactoryFlow")
st.caption("Discrete-event smart manufacturing production line simulator")
st.markdown("Model a four-stage factory, investigate machine breakdowns, identify bottlenecks, and compare operational scenarios.")

with st.sidebar:
    st.header("Simulation horizon")
    horizon = st.slider("Shift duration (minutes)", 60, 1440, 480, 30)
    seed = st.number_input("Random seed", 0, 999999, 42)
    st.header("Production arrivals")
    arrival = st.number_input("Mean time between arrivals (min)", 0.5, 120.0, 5.0, 0.5)
    st.header("Processing time means")
    cutting = st.number_input("Cutting (min)", 0.1, 120.0, 3.0, 0.5)
    drilling = st.number_input("Drilling (min)", 0.1, 120.0, 4.0, 0.5)
    assembly = st.number_input("Assembly (min)", 0.1, 120.0, 5.0, 0.5)
    inspection = st.number_input("Inspection (min)", 0.1, 120.0, 2.0, 0.5)
    cv = st.slider("Processing-time coefficient of variation", 0.0, 1.0, 0.20, 0.05)
    st.header("Reliability and quality")
    mtbf = st.number_input("Mean time between failures (min)", 1.0, 5000.0, 240.0, 10.0)
    repair = st.number_input("Mean repair time (min)", 0.1, 500.0, 20.0, 1.0)
    defects = st.slider("Defect probability (%)", 0, 50, 4, 1) / 100.0

cfg = FactoryConfig(horizon=float(horizon), arrival_mean=float(arrival), cutting_mean=float(cutting),
                    drilling_mean=float(drilling), assembly_mean=float(assembly), inspection_mean=float(inspection),
                    processing_cv=float(cv), mtbf=float(mtbf), repair_mean=float(repair),
                    defect_probability=float(defects), seed=int(seed))

tab1, tab2, tab3 = st.tabs(["Live run & results", "Scenario comparison", "Model explanation"])

with tab1:
    timeline, stations, summary = simulate_factory(cfg)
    st.subheader("Factory performance")
    metrics = [("Good products", f"{summary['Products completed']:,}"),
               ("Throughput", f"{summary['Throughput (products/hour)']:.1f}/hr"),
               ("Average flow time", f"{summary['Average flow time (min)']:.1f} min"),
               ("Bottleneck", summary["Bottleneck station"])]
    cols = st.columns(4)
    for col, (label, value) in zip(cols, metrics):
        col.metric(label, value)

    st.subheader("Production line")
    st.caption("Products move in FIFO order through each station. The timeline below records arrivals, operation starts/completions, breakdowns, repairs and final inspection outcomes.")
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
        fig = px.bar(stations, x="Station", y="Average queue length", title="Average waiting queue by station", text_auto=".2f")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Reliability")
    fig = go.Figure()
    fig.add_bar(x=stations["Station"], y=stations["Downtime (min)"], name="Downtime")
    fig.update_layout(title="Accumulated machine downtime", yaxis_title="Minutes")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Run summary")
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
    st.subheader("Compare operating scenarios")
    st.write("The baseline uses the sidebar values. Three alternatives isolate common improvement levers: reduce arrival pressure, improve machine reliability, or add process capacity by reducing the drilling time.")
    replications = st.slider("Replications per scenario", 5, 100, 25, 5)
    scenarios = {
        "Baseline": cfg,
        "Lower arrival pressure": FactoryConfig(**{**cfg.__dict__, "arrival_mean": cfg.arrival_mean * 1.25}),
        "Improved reliability": FactoryConfig(**{**cfg.__dict__, "mtbf": cfg.mtbf * 1.5, "repair_mean": cfg.repair_mean * 0.75}),
        "Faster drilling": FactoryConfig(**{**cfg.__dict__, "drilling_mean": max(0.1, cfg.drilling_mean * 0.7)}),
    }
    if st.button("Run scenario comparison", type="primary"):
        with st.spinner("Running replicated scenarios..."):
            st.session_state["factory_scenario_results"] = compare_factory_scenarios(cfg, scenarios, int(replications))
    if "factory_scenario_results" in st.session_state:
        result = st.session_state["factory_scenario_results"]
        metric = st.selectbox("Metric to compare", ["Products completed", "Throughput (products/hour)", "Average flow time (min)", "Completion rate (%)", "Products scrapped", "WIP at horizon"])
        view = result[result["Metric"] == metric]
        fig = px.bar(view, x="Scenario", y="Mean", error_y="Std. dev.", title=f"Scenario comparison — {metric}")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(result, hide_index=True, use_container_width=True)
        st.download_button("Download scenario results (CSV)", result.to_csv(index=False).encode("utf-8"), "factory_scenario_comparison.csv", "text/csv")

with tab3:
    st.subheader("Conceptual model")
    st.markdown("""
**System boundary:** one product visits four serial stations: Cutting → Drilling → Assembly → Inspection. Each station has one machine and a FIFO queue.

**Random inputs**
- Inter-arrival times are exponentially distributed, producing a Poisson arrival stream.
- Processing durations are positive Normal samples parameterized by a mean and coefficient of variation.
- Machine time-to-failure and repair duration are exponentially distributed with configurable means.
- Final inspection independently rejects each completed product according to the configured defect probability.

**Events and state**
- Arrival: create a product and join the Cutting queue.
- Operation completion: move the product to the next queue; final inspection either completes or scraps it.
- Breakdown: interrupt the active operation, take the machine down, and schedule a repair.
- Repair: restore the machine and resume FIFO work.

**Performance measures**
- Good-product throughput and completion rate.
- Mean flow time for good products.
- Machine utilization, downtime and failure count.
- Time-weighted average queue length and estimated bottleneck.

**Assumptions:** one machine per station; no buffersize limits; no preventive maintenance; interrupted processing restarts from the beginning after repair; the simulation stops at the configured horizon and unfinished work remains in WIP.
""")
    st.info("Use a fixed seed to reproduce a run. Scenario comparison uses repeated runs with matched replication seeds.")
