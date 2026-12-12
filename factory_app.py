import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def fmt(value):
    return ", ".join(map(str, value)) if isinstance(value, (tuple, list)) else str(value)

from factory_simulation import (
    FactoryConfig, STATIONS, compare_factory_scenarios, compare_factory_configurations,
    distribution_profile, simulate_factory, find_optimal_machine_counts,
)

st.set_page_config(page_title="SmartFactory | Production Line Simulator", page_icon="", layout="wide")
st.title("SmartFactory")
st.caption("Discrete-event smart manufacturing production line simulator")
st.markdown("Model a four-stage factory, investigate machine breakdowns, identify bottlenecks, and compare operational scenarios.")

def reliability_quality_editor(station, prefix, defaults, i):
    out = {}
    specs = [
        ("mtbf", "MTBF", defaults.station_mtbf[i], defaults.station_mtbf_distributions[i], defaults.station_mtbf_stds[i], defaults.station_mtbf_uniform_min[i], defaults.station_mtbf_uniform_max[i], defaults.station_mtbf_custom_values[i], defaults.station_mtbf_custom_probabilities[i], ["Normal", "Fixed", "Uniform", "Custom"], False),
        ("repair", "Repair duration", defaults.station_repair_mean[i], defaults.station_repair_distributions[i], defaults.station_repair_stds[i], defaults.station_repair_uniform_min[i], defaults.station_repair_uniform_max[i], defaults.station_repair_custom_values[i], defaults.station_repair_custom_probabilities[i], ["Normal", "Fixed", "Uniform", "Custom"], False),
    ]
    if i == len(STATIONS) - 1:
        specs.append(("defect", "Defect probability", defaults.station_defect_probabilities[i], defaults.station_defect_distributions[i], defaults.station_defect_stds[i], defaults.station_defect_uniform_min[i], defaults.station_defect_uniform_max[i], defaults.station_defect_custom_values[i], defaults.station_defect_custom_probabilities[i], ["Normal", "Fixed", "Uniform", "Custom"], True))
    else:
        # Keep model configuration arrays complete, but expose no defect controls
        # for the first three stages: quality inspection occurs at stage four only.
        out.update({
            "defect_distribution": defaults.station_defect_distributions[i],
            "defect_mean": defaults.station_defect_probabilities[i],
            "defect_std": defaults.station_defect_stds[i],
            "defect_min": defaults.station_defect_uniform_min[i],
            "defect_max": defaults.station_defect_uniform_max[i],
            "defect_values": defaults.station_defect_custom_values[i],
            "defect_probabilities": defaults.station_defect_custom_probabilities[i],
        })
    for key, label, mean, default, std, lo, hi, vals, probs, options, probability in specs:
        st.markdown("**" + label + "**")
        kind = st.selectbox(station + " " + label + " distribution", options, index=options.index(default), key=prefix + "_" + station + "_" + key + "_kind")
        out[key + "_distribution"] = kind
        scale = 100.0 if probability else 1.0
        if kind == "Fixed":
            v = st.number_input(station + " " + ("fixed probability (%)" if probability else "fixed value (min)"), 0.0 if probability else 0.001, None, float(mean * scale), 0.5, key=prefix + "_" + station + "_" + key + "_mean")
            out[key + "_mean"] = v / scale
        elif kind == "Normal":
            m = st.number_input(station + " " + label + " mean" + (" (%)" if probability else " (min)"), 0.0, None, float(mean * scale), 0.5, key=prefix + "_" + station + "_" + key + "_m")
            d = st.number_input(station + " " + label + " standard deviation" + (" (percentage points)" if probability else " (min)"), 0.0, None, float(std * scale), 0.1, key=prefix + "_" + station + "_" + key + "_sd")
            out[key + "_mean"], out[key + "_std"] = m / scale, d / scale
        elif kind == "Uniform":
            a = st.number_input(station + " " + label + " minimum" + (" (%)" if probability else " (min)"), 0.0 if probability else 0.001, None, float(lo * scale), 0.5, key=prefix + "_" + station + "_" + key + "_lo")
            b = st.number_input(station + " " + label + " maximum" + (" (%)" if probability else " (min)"), float(a), None, float(max(lo, hi) * scale), 0.5, key=prefix + "_" + station + "_" + key + "_hi")
            out[key + "_mean"], out[key + "_min"], out[key + "_max"] = float(mean), a / scale, b / scale
        else:
            rv = st.text_input(station + " " + label + " custom values" + (" (%)" if probability else " (min)"), ", ".join(str(v * scale) for v in vals), key=prefix + "_" + station + "_" + key + "_vals")
            rp = st.text_input(station + " " + label + " custom weights", ", ".join(map(str, probs)), key=prefix + "_" + station + "_" + key + "_weights")
            try:
                out[key + "_values"] = tuple(float(x.strip()) / scale for x in rv.split(",") if x.strip())
                out[key + "_probabilities"] = tuple(float(x.strip()) for x in rp.split(",") if x.strip())
            except ValueError:
                st.error("Custom values and weights must be numeric.")
                st.stop()
            out[key + "_mean"] = float(mean)
    return out

def reliability_quality_config_kwargs(records):
    groups = {"mtbf": ("station_mtbf_distributions", "station_mtbf", "station_mtbf_stds", "station_mtbf_uniform_min", "station_mtbf_uniform_max", "station_mtbf_custom_values", "station_mtbf_custom_probabilities"), "repair": ("station_repair_distributions", "station_repair_mean", "station_repair_stds", "station_repair_uniform_min", "station_repair_uniform_max", "station_repair_custom_values", "station_repair_custom_probabilities"), "defect": ("station_defect_distributions", "station_defect_probabilities", "station_defect_stds", "station_defect_uniform_min", "station_defect_uniform_max", "station_defect_custom_values", "station_defect_custom_probabilities")}
    result = {}
    for key, names in groups.items():
        result[names[0]] = tuple(r[key + "_distribution"] for r in records)
        result[names[1]] = tuple(r[key + "_mean"] for r in records)
        result[names[2]] = tuple(r.get(key + "_std", 0.01 if key == "defect" else 5.0) for r in records)
        result[names[3]] = tuple(r.get(key + "_min", 0.0 if key == "defect" else 10.0) for r in records)
        result[names[4]] = tuple(r.get(key + "_max", 1.0 if key == "defect" else 30.0) for r in records)
        result[names[5]] = tuple(r.get(key + "_values", (0.0, 0.04, 0.08) if key == "defect" else (10.0, 20.0, 30.0)) for r in records)
        result[names[6]] = tuple(r.get(key + "_probabilities", (0.25, 0.5, 0.25)) for r in records)
    return result


with st.sidebar:
    st.header("Simulation settings")
    seed = st.number_input("Random seed", 0, None, 42, key="factory_seed")
    st.header("Simulation horizon")
    horizon_hours = st.number_input("Shift duration (hours)", 1, None, 8, 1)

    st.header("Arrival-time distribution")
    arrival_distribution = st.selectbox("Distribution for time between product arrivals", ["Normal", "Fixed", "Uniform", "Custom"], key="arrival_dist")
    arrival_mean = 5.0
    arrival_std = 1.0
    arrival_min, arrival_max = 1.0, 9.0
    arrival_custom_values = (2.0, 4.0, 6.0, 8.0)
    arrival_custom_probabilities = (0.1, 0.4, 0.4, 0.1)
    if arrival_distribution == "Fixed":
        arrival_mean = st.number_input("Fixed inter-arrival time (min)", 0.1, None, 5.0, 0.5)
    elif arrival_distribution == "Normal":
        arrival_mean = st.number_input("Mean inter-arrival time (min)", 0.1, None, 5.0, 0.5)
        arrival_std = st.number_input("Inter-arrival standard deviation (min)", 0.0, None, 1.0, 0.25)
        st.caption("Normal samples at or below zero are rejected, so all inter-arrival times remain positive.")
    elif arrival_distribution == "Uniform":
        arrival_min = st.number_input("Minimum inter-arrival time (min)", 0.1, None, 1.0, 0.5)
        arrival_max = st.number_input("Maximum inter-arrival time (min)", 0.1, None, 9.0, 0.5)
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

    station_means = []
    station_distributions = []
    station_stds = []
    station_uniform_min = []
    station_uniform_max = []
    station_custom_values = []
    station_custom_probabilities = []
    reliability_records = []
    machine_counts = []
    machine_purchase_costs, working_cost_rates, repair_cost_rates = [], [], []
    st.header("Station-specific settings")
    mean_defaults = [3.0, 4.0, 5.0, 2.0]
    for i, station in enumerate(STATIONS):
        with st.expander(station, expanded=(i == 0)):
            machine_counts.append(st.number_input(f"{station} number of parallel machines", min_value=1, value=1, step=1, key=f"main_{station}_machines"))
            st.markdown("**Cost settings**")
            machine_purchase_costs.append(st.number_input(f"{station} purchase cost per machine", 0.0, None, [5000.0, 6000.0, 8000.0, 4000.0][i], 100.0, key=f"main_{station}_purchase_cost"))
            working_cost_rates.append(st.number_input(f"{station} working cost per machine-hour", 0.0, None, [25.0, 30.0, 35.0, 20.0][i], 1.0, key=f"main_{station}_working_cost"))
            repair_cost_rates.append(st.number_input(f"{station} repair cost per downtime-hour", 0.0, None, [40.0, 45.0, 50.0, 35.0][i], 1.0, key=f"main_{station}_repair_cost"))
            kind = st.selectbox(f"{station} processing distribution", ["Normal", "Fixed", "Uniform", "Custom"], key=f"main_{station}_dist")
            station_distributions.append(kind)
            if kind == "Normal":
                station_mean = st.number_input(f"{station} mean processing time (min)", 0.1, None, mean_defaults[i], 0.5, key=f"main_{station}_mean")
            elif kind == "Fixed":
                station_mean = st.number_input(f"{station} fixed processing time (min)", 0.1, None, mean_defaults[i], 0.5, key=f"main_{station}_fixed")
            else:
                station_mean = mean_defaults[i]
            station_means.append(station_mean)
            std_value, lo, hi = [0.6, 0.8, 1.0, 0.4][i], 0.5, 10.0
            values, probs = (1.0, 2.0, 4.0, 6.0, 8.0), (0.1, 0.2, 0.4, 0.2, 0.1)
            if kind == "Fixed":
                pass  # station_means already supplies the fixed duration
            elif kind == "Normal":
                std_value = st.number_input(f"{station} processing standard deviation (min)", 0.0, None, std_value, 0.1, key=f"main_{station}_std")
            elif kind == "Uniform":
                lo = st.number_input(f"{station} minimum time (min)", 0.1, None, 0.5, 0.5, key=f"main_{station}_min")
                hi = st.number_input(f"{station} maximum time (min)", float(lo), None, 10.0, 0.5, key=f"main_{station}_max")
            else:
                raw_v = st.text_input(f"{station} custom values (min)", "1, 2, 4, 6, 8", key=f"main_{station}_values")
                raw_p = st.text_input(f"{station} custom probabilities", "0.1, 0.2, 0.4, 0.2, 0.1", key=f"main_{station}_probs")
                try:
                    values = tuple(float(x.strip()) for x in raw_v.split(",") if x.strip())
                    probs = tuple(float(x.strip()) for x in raw_p.split(",") if x.strip())
                except ValueError:
                    st.error(f"{station}: custom values and probabilities must be numeric.")
                    st.stop()
            station_stds.append(std_value)
            station_uniform_min.append(lo)
            station_uniform_max.append(hi)
            station_custom_values.append(values)
            station_custom_probabilities.append(probs)
            st.markdown("**Reliability and quality — independent distributions**")
            reliability_records.append(reliability_quality_editor(station, "main", FactoryConfig(), i))

cfg = FactoryConfig(
    horizon=float(horizon_hours * 60), arrival_distribution=arrival_distribution,
    arrival_mean=float(arrival_mean), arrival_std=float(arrival_std),
    arrival_min=float(arrival_min), arrival_max=float(arrival_max),
    arrival_custom_values=arrival_custom_values, arrival_custom_probabilities=arrival_custom_probabilities,
    cutting_mean=float(station_means[0]), drilling_mean=float(station_means[1]),
    assembly_mean=float(station_means[2]), inspection_mean=float(station_means[3]),
    station_distributions=tuple(station_distributions), station_stds=tuple(station_stds),
    station_uniform_min=tuple(station_uniform_min), station_uniform_max=tuple(station_uniform_max),
    station_custom_values=tuple(station_custom_values), station_custom_probabilities=tuple(station_custom_probabilities),
    station_machine_counts=tuple(int(x) for x in machine_counts),
    station_machine_purchase_costs=tuple(machine_purchase_costs),
    station_working_cost_per_hour=tuple(working_cost_rates),
    station_repair_cost_per_hour=tuple(repair_cost_rates),
    **reliability_quality_config_kwargs(reliability_records),
    seed=int(seed),
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Simulation & results", "Input distributions", "Policy comparison", "Optimal policy finder", "Model explanation"])

with tab1:
    try:
        timeline, stations, summary = simulate_factory(cfg)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    st.subheader("Performance overview")
    metrics = [("Good products", f"{summary['Products completed']:,}"),
               ("Throughput", f"{summary['Throughput (products/hour)']:.1f}/hr"),
               ("Average flow time", f"{summary['Average flow time (min)']:.1f} min"),
               ("Bottleneck", summary["Bottleneck station"])]
    cols = st.columns(4)
    for col, (label, value) in zip(cols, metrics):
        col.metric(label, value)

    st.subheader("System details")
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
        st.plotly_chart(fig, use_container_width=True, key="factory_utilization_chart")
    with right:
        fig = px.bar(stations, x="Station", y="Average queue length", title="Average queue by station", text_auto=".2f")
        st.plotly_chart(fig, use_container_width=True, key="factory_queue_chart")

    fig = px.bar(stations, x="Station", y="Downtime (min)", title="Accumulated machine downtime")
    st.plotly_chart(fig, use_container_width=True, key="factory_downtime_chart")
    left, right = st.columns(2)
    with left:
        st.dataframe(pd.DataFrame({"Metric": list(summary.keys()), "Value": list(summary.values())}), hide_index=True, use_container_width=True)
    with right:
        st.dataframe(stations, hide_index=True, use_container_width=True)
    st.subheader("Cost analysis")
    st.metric("Total machine, working, and repair cost", f"{summary['Total operating and capital cost']:,.2f}")
    st.dataframe(stations[["Station", "Machines", "Machine purchase cost", "Working cost", "Repair cost", "Total cost"]], hide_index=True, use_container_width=True)
    st.download_button("Download station statistics (CSV)", stations.to_csv(index=False).encode("utf-8"), "factory_station_statistics.csv", "text/csv")
    st.download_button("Download event log (CSV)", timeline.to_csv(index=False).encode("utf-8"), "factory_event_log.csv", "text/csv")
    with st.expander("Inspect event log"):
        st.dataframe(timeline, use_container_width=True, height=350)

with tab4:
    st.subheader("Optimal machine allocation")
    st.write("Find the least-cost machine allocation that meets the throughput target and stays within both budgets. All other factory settings remain fixed.")

    st.markdown("**Fixed inputs used in the search**")
    fixed_inputs = [
        ("Shift duration (hours)", cfg.horizon / 60),
        ("Random seed", cfg.seed),
        ("Arrival distribution", cfg.arrival_distribution),
        ("Arrival mean / fixed value (min)", cfg.arrival_mean),
        ("Arrival standard deviation (min)", cfg.arrival_std),
        ("Arrival minimum / maximum (min)", f"{cfg.arrival_min:g} / {cfg.arrival_max:g}"),
        ("Arrival custom values (min)", fmt(cfg.arrival_custom_values)),
        ("Arrival custom probabilities", fmt(cfg.arrival_custom_probabilities)),
    ]
    for i, station in enumerate(STATIONS):
        fixed_inputs.extend([
            (f"{station} processing distribution", cfg.station_distributions[i]),
            (f"{station} processing mean / fixed value (min)", [cfg.cutting_mean, cfg.drilling_mean, cfg.assembly_mean, cfg.inspection_mean][i]),
            (f"{station} processing standard deviation (min)", cfg.station_stds[i]),
            (f"{station} processing minimum / maximum (min)", f"{cfg.station_uniform_min[i]:g} / {cfg.station_uniform_max[i]:g}"),
            (f"{station} processing custom values", fmt(cfg.station_custom_values[i])),
            (f"{station} processing custom probabilities", fmt(cfg.station_custom_probabilities[i])),
            (f"{station} MTBF distribution", cfg.station_mtbf_distributions[i]),
            (f"{station} MTBF mean / fixed value (min)", cfg.station_mtbf[i]),
            (f"{station} MTBF standard deviation (min)", cfg.station_mtbf_stds[i]),
            (f"{station} MTBF minimum / maximum (min)", f"{cfg.station_mtbf_uniform_min[i]:g} / {cfg.station_mtbf_uniform_max[i]:g}"),
            (f"{station} MTBF custom values", fmt(cfg.station_mtbf_custom_values[i])),
            (f"{station} MTBF custom probabilities", fmt(cfg.station_mtbf_custom_probabilities[i])),
            (f"{station} repair distribution", cfg.station_repair_distributions[i]),
            (f"{station} repair mean / fixed value (min)", cfg.station_repair_mean[i]),
            (f"{station} repair standard deviation (min)", cfg.station_repair_stds[i]),
            (f"{station} repair minimum / maximum (min)", f"{cfg.station_repair_uniform_min[i]:g} / {cfg.station_repair_uniform_max[i]:g}"),
            (f"{station} repair custom values", fmt(cfg.station_repair_custom_values[i])),
            (f"{station} repair custom probabilities", fmt(cfg.station_repair_custom_probabilities[i])),
            (f"{station} defect distribution", cfg.station_defect_distributions[i]),
            (f"{station} defect mean / fixed probability", cfg.station_defect_probabilities[i]),
            (f"{station} defect standard deviation", cfg.station_defect_stds[i]),
            (f"{station} defect minimum / maximum", f"{cfg.station_defect_uniform_min[i]:g} / {cfg.station_defect_uniform_max[i]:g}"),
            (f"{station} defect custom values", fmt(cfg.station_defect_custom_values[i])),
            (f"{station} defect custom probabilities", fmt(cfg.station_defect_custom_probabilities[i])),
            (f"{station} purchase cost per machine", cfg.station_machine_purchase_costs[i]),
            (f"{station} working cost per machine-hour", cfg.station_working_cost_per_hour[i]),
            (f"{station} repair cost per downtime-hour", cfg.station_repair_cost_per_hour[i]),
        ])
    st.dataframe(pd.DataFrame(fixed_inputs, columns=["Input", "Value"]), hide_index=True, use_container_width=True)

    st.markdown("**Machine-count search ranges**")
    range_cols = st.columns(4)
    machine_ranges = []
    for i, (station, col) in enumerate(zip(STATIONS, range_cols)):
        with col:
            st.markdown(f"**{station}**")
            low = st.number_input("Minimum machines", 1, None, 1, key=f"factory_opt_{i}_min")
            high = st.number_input("Maximum machines", int(low), None, max(int(low), int(cfg.station_machine_counts[i]) * 2), key=f"factory_opt_{i}_max")
            step = st.number_input("Machine step", 1, None, 1, key=f"factory_opt_{i}_step")
            machine_ranges.append((int(low), int(high), int(step)))

    st.markdown("**Performance requirements and budgets**")
    req1, req2, req3 = st.columns(3)
    with req1:
        target_throughput = st.number_input("Minimum throughput (products/hour)", 1.0, None, max(1.0, float(summary["Throughput (products/hour)"])), 1.0, key="factory_opt_target")
        opt_reps = st.number_input("Replications per allocation", min_value=1, value=5, step=1, key="factory_opt_reps")
    with req2:
        available_budget = st.number_input("Maximum machine-purchase budget", min_value=0.0,
            value=float(sum(cfg.station_machine_purchase_costs[i] * cfg.station_machine_counts[i] for i in range(len(STATIONS)))),
            step=500.0, key="factory_opt_budget")
    with req3:
        available_hourly_budget = st.number_input("Maximum working + repair cost per hour", min_value=0.0,
            value=float((summary["Working cost"] + summary["Repair cost"]) / (cfg.horizon / 60.0)),
            step=10.0, key="factory_opt_hourly_budget")

    candidate_count = 1
    for low, high, step in machine_ranges:
        candidate_count *= len(range(low, high + 1, step))
    st.caption(f"Search size: {candidate_count:,} allocations × {int(opt_reps)} replications = {candidate_count * int(opt_reps):,} simulation runs.")

    if st.button("Find optimal machine allocation", type="primary", key="factory_find_optimal"):
        progress = st.progress(0, text="Starting machine-allocation search...")
        def update_factory_progress(completed, total):
            progress.progress(completed / total, text=f"Running simulations: {completed:,} / {total:,}")
        try:
            opt_results, recommendation = find_optimal_machine_counts(
                cfg, float(target_throughput), float(available_budget),
                float(available_hourly_budget), replications=int(opt_reps),
                machine_ranges=tuple(machine_ranges), progress_callback=update_factory_progress)
            progress.progress(1.0, text="Machine-allocation search complete.")
            st.session_state["factory_machine_optimizer_results"] = opt_results
            st.session_state["factory_machine_optimizer_recommendation"] = recommendation
        except ValueError as exc:
            st.error(str(exc))

    if "factory_machine_optimizer_results" in st.session_state:
        opt_results = st.session_state["factory_machine_optimizer_results"]
        recommendation = st.session_state["factory_machine_optimizer_recommendation"]
        if recommendation:
            st.success("Recommended allocation: " + ", ".join(
                f"{stage}: {int(recommendation[stage + ' machines'])}" for stage in STATIONS) +
                f" | Mean throughput: {recommendation['Mean throughput (products/hour)']:.2f}/hour"
                f" | Mean total cost: {recommendation['Mean total cost']:,.2f}")
        else:
            st.warning("No tested allocation satisfies the throughput target and both budget limits. Expand the ranges or budgets.")
        st.dataframe(opt_results, hide_index=True, use_container_width=True)
        if not opt_results.empty:
            heat = opt_results.pivot_table(index="Cutting machines", columns="Drilling machines",
                values="Mean total cost", aggfunc="min")
            fig = px.imshow(heat, aspect="auto", color_continuous_scale="Blues",
                labels=dict(x="Drilling machines", y="Cutting machines", color="Mean total cost"),
                title="Mean total cost by cutting and drilling machine counts")
            st.plotly_chart(fig, use_container_width=True)
        st.download_button("Download machine allocation search (CSV)",
            opt_results.to_csv(index=False).encode("utf-8"), "factory_machine_allocation_search.csv", "text/csv")


with tab2:
    st.subheader("Input distribution validation")
    st.write("These profiles show the probability model currently selected in the sidebar. Custom distributions are discrete probability mass functions; Normal and Uniform profiles are shown as density curves.")
    try:
        arrival_profile = distribution_profile(cfg.arrival_distribution, cfg.arrival_mean, cfg.arrival_std,
            cfg.arrival_min, cfg.arrival_max, cfg.arrival_custom_values, cfg.arrival_custom_probabilities, "Arrival interval")
        left, right = st.columns(2)
        with left:
            st.markdown(f"**Inter-arrival time — {cfg.arrival_distribution}**")
            y = "Probability" if "Probability" in arrival_profile else ("Probability mass" if "Probability mass" in arrival_profile else "Probability density")
            fig = px.bar(arrival_profile, x="Value", y=y) if cfg.arrival_distribution == "Custom" else px.line(arrival_profile, x="Value", y=y)
            st.plotly_chart(fig, use_container_width=True, key="factory_arrival_distribution_chart")
            st.markdown("**Inter-arrival time distribution table**")
            st.dataframe(arrival_profile, hide_index=True, use_container_width=True)
        with right:
            st.markdown("**Station-specific processing profiles**")
            means = [cfg.cutting_mean, cfg.drilling_mean, cfg.assembly_mean, cfg.inspection_mean]
            for i, station in enumerate(STATIONS):
                profile = distribution_profile(cfg.station_distributions[i], means[i], means[i] * cfg.station_stds[i],
                    cfg.station_uniform_min[i], cfg.station_uniform_max[i], cfg.station_custom_values[i],
                    cfg.station_custom_probabilities[i], f"{station} processing time")
                st.markdown(f"**{station} — {cfg.station_distributions[i]}**")
                y = "Probability" if "Probability" in profile else ("Probability mass" if "Probability mass" in profile else "Probability density")
                fig = px.bar(profile, x="Value", y=y) if cfg.station_distributions[i] == "Custom" else px.line(profile, x="Value", y=y)
                st.plotly_chart(fig, use_container_width=True, key=f"factory_station_distribution_{station.lower()}")
                st.markdown(f"**{station} distribution table**")
                st.dataframe(profile, hide_index=True, use_container_width=True)

    except ValueError as exc:
        st.error(str(exc))

with tab3:
    st.subheader("Policy comparison")
    st.write("Define Configuration A and Configuration B independently. Each is evaluated with repeated simulation runs using matched random seeds, just like the SmartStock policy comparison.")

    def factory_config_editor(label, prefix, defaults):
        with st.expander(label, expanded=False):
            left, right = st.columns(2)
            with left:
                st.markdown("**System and arrivals**")
                p_horizon_hours = st.number_input("Shift duration (hours)", 0.5, None, float(defaults.horizon) / 60.0, 0.5, key=f"{prefix}_horizon")
                arrival_options = ["Fixed", "Normal", "Uniform", "Custom"]
                p_arrival_dist = st.selectbox("Inter-arrival distribution", arrival_options, index=arrival_options.index(defaults.arrival_distribution), key=f"{prefix}_arrival_dist")
                p_arrival_values, p_arrival_probs = defaults.arrival_custom_values, defaults.arrival_custom_probabilities
                if p_arrival_dist == "Fixed":
                    p_arrival_mean = st.number_input("Fixed inter-arrival time", 0.1, None, float(defaults.arrival_mean), 0.5, key=f"{prefix}_arrival_fixed")
                    p_arrival_std = defaults.arrival_std
                    p_arrival_min, p_arrival_max = defaults.arrival_min, defaults.arrival_max
                elif p_arrival_dist == "Normal":
                    p_arrival_mean = st.number_input("Mean inter-arrival time", 0.1, None, float(defaults.arrival_mean), 0.5, key=f"{prefix}_arrival_mean")
                    p_arrival_std = st.number_input("Inter-arrival standard deviation", 0.0, None, float(defaults.arrival_std), 0.25, key=f"{prefix}_arrival_std")
                    p_arrival_min, p_arrival_max = defaults.arrival_min, defaults.arrival_max
                elif p_arrival_dist == "Uniform":
                    p_arrival_min = st.number_input("Minimum inter-arrival time", 0.1, None, float(defaults.arrival_min), 0.5, key=f"{prefix}_arrival_min")
                    p_arrival_max = st.number_input("Maximum inter-arrival time", float(p_arrival_min), None, max(float(p_arrival_min), float(defaults.arrival_max)), 0.5, key=f"{prefix}_arrival_max")
                    p_arrival_mean, p_arrival_std = defaults.arrival_mean, defaults.arrival_std
                else:
                    p_arrival_mean, p_arrival_std = defaults.arrival_mean, defaults.arrival_std
                    p_arrival_min, p_arrival_max = defaults.arrival_min, defaults.arrival_max
                    av = st.text_input("Custom inter-arrival values", ", ".join(map(str, defaults.arrival_custom_values)), key=f"{prefix}_arrival_values")
                    ap = st.text_input("Custom inter-arrival probabilities", ", ".join(map(str, defaults.arrival_custom_probabilities)), key=f"{prefix}_arrival_probs")
                    try:
                        p_arrival_values = tuple(float(x.strip()) for x in av.split(",") if x.strip())
                        p_arrival_probs = tuple(float(x.strip()) for x in ap.split(",") if x.strip())
                    except ValueError:
                        st.error(f"{label}: custom arrival entries must be numeric.")
                        st.stop()


            with right:
                st.markdown("**Independent station settings**")
                p_means, p_dists, p_stds, p_mins, p_maxs = [], [], [], [], []
                p_values, p_probs = [], []
                reliability_records = []
                p_machine_counts = []
                p_purchase_costs, p_working_costs, p_repair_costs = [], [], []
                defaults_means = [defaults.cutting_mean, defaults.drilling_mean, defaults.assembly_mean, defaults.inspection_mean]
                for i, station in enumerate(STATIONS):
                    with st.expander(station, expanded=(i == 0)):
                        p_machine_counts.append(st.number_input(f"{station} number of parallel machines", min_value=1, value=int(defaults.station_machine_counts[i]), step=1, key=f"{prefix}_{station}_machines"))
                        p_purchase_costs.append(st.number_input(f"{station} purchase cost per machine", 0.0, None, float(defaults.station_machine_purchase_costs[i]), 100.0, key=f"{prefix}_{station}_purchase_cost"))
                        p_working_costs.append(st.number_input(f"{station} working cost per machine-hour", 0.0, None, float(defaults.station_working_cost_per_hour[i]), 1.0, key=f"{prefix}_{station}_working_cost"))
                        p_repair_costs.append(st.number_input(f"{station} repair cost per downtime-hour", 0.0, None, float(defaults.station_repair_cost_per_hour[i]), 1.0, key=f"{prefix}_{station}_repair_cost"))
                        p_means.append(st.number_input(f"{station} mean processing time", 0.1, None, float(defaults_means[i]), 0.5, key=f"{prefix}_{station}_mean"))
                        kinds = ["Fixed", "Normal", "Uniform", "Custom"]
                        default_kind = defaults.station_distributions[i]
                        kind = st.selectbox(f"{station} distribution", kinds, index=kinds.index(default_kind), key=f"{prefix}_{station}_dist")
                        p_dists.append(kind)
                        std_i, min_i, max_i = defaults.station_stds[i], defaults.station_uniform_min[i], defaults.station_uniform_max[i]
                        vals_i, probs_i = defaults.station_custom_values[i], defaults.station_custom_probabilities[i]
                        if kind == "Fixed":
                            pass  # p_means contains the fixed processing duration
                        elif kind == "Normal":
                            std_i = st.number_input(f"{station} processing standard deviation (min)", 0.0, None, float(std_i), 0.1, key=f"{prefix}_{station}_std")
                        elif kind == "Uniform":
                            min_i = st.number_input(f"{station} minimum time", 0.1, None, float(min_i), 0.5, key=f"{prefix}_{station}_min")
                            max_i = st.number_input(f"{station} maximum time", float(min_i), None, max(float(min_i), float(max_i)), 0.5, key=f"{prefix}_{station}_max")
                        else:
                            raw_values = st.text_input(f"{station} custom values", ", ".join(map(str, vals_i)), key=f"{prefix}_{station}_values")
                            raw_probs = st.text_input(f"{station} custom probabilities", ", ".join(map(str, probs_i)), key=f"{prefix}_{station}_probs")
                            try:
                                vals_i = tuple(float(x.strip()) for x in raw_values.split(",") if x.strip())
                                probs_i = tuple(float(x.strip()) for x in raw_probs.split(",") if x.strip())
                            except ValueError:
                                st.error(f"{station}: custom entries must be numeric.")
                                st.stop()
                        p_stds.append(std_i); p_mins.append(min_i); p_maxs.append(max_i)
                        p_values.append(tuple(vals_i)); p_probs.append(tuple(probs_i))
                        reliability_records.append(reliability_quality_editor(station, prefix, defaults, i))
                p_seed = st.number_input("Base random seed", 0, None, int(defaults.seed), key=f"{prefix}_seed")

            return FactoryConfig(
                horizon=float(p_horizon_hours * 60),
                arrival_distribution=p_arrival_dist, arrival_mean=float(p_arrival_mean), arrival_std=float(p_arrival_std),
                arrival_min=float(p_arrival_min), arrival_max=float(p_arrival_max),
                arrival_custom_values=tuple(p_arrival_values), arrival_custom_probabilities=tuple(p_arrival_probs),
                cutting_mean=float(p_means[0]), drilling_mean=float(p_means[1]), assembly_mean=float(p_means[2]),
                inspection_mean=float(p_means[3]), station_distributions=tuple(p_dists), station_stds=tuple(p_stds),
                station_uniform_min=tuple(p_mins), station_uniform_max=tuple(p_maxs),
                station_custom_values=tuple(p_values), station_custom_probabilities=tuple(p_probs),
                station_machine_counts=tuple(int(x) for x in p_machine_counts),
                station_machine_purchase_costs=tuple(p_purchase_costs),
                station_working_cost_per_hour=tuple(p_working_costs),
                station_repair_cost_per_hour=tuple(p_repair_costs),
                **reliability_quality_config_kwargs(reliability_records), seed=int(p_seed),
            )

    config_a = factory_config_editor("Configuration A", "A", cfg)
    config_b_defaults = FactoryConfig(**{
        **cfg.__dict__,
        "arrival_mean": cfg.arrival_mean * 0.9,
        "drilling_mean": max(0.1, cfg.drilling_mean * 0.9),
        "station_mtbf": tuple(x * 1.2 for x in cfg.station_mtbf),
    })
    config_b = factory_config_editor("Configuration B", "B", config_b_defaults)
    reps_compare = st.number_input("Replications per configuration", 5, None, 30, 5, key="factory_compare_reps")
    st.caption(f"Total simulations: 2 configurations × {int(reps_compare)} replications = {2 * int(reps_compare):,} simulation runs.")

    if st.button("Compare configurations", type="primary", key="run_factory_config_comparison"):
        with st.spinner("Running matched replications for both configurations..."):
            try:
                result = compare_factory_configurations(
                    {"Configuration A": config_a, "Configuration B": config_b},
                    int(reps_compare),
                )
                st.session_state["factory_two_config_results"] = result
            except ValueError as exc:
                st.error(str(exc))

    if "factory_two_config_results" in st.session_state:
        result = st.session_state["factory_two_config_results"]
        st.subheader("Configuration inputs and average results")
        st.dataframe(result, use_container_width=True, hide_index=True)
        metric_options = [
            "Products completed", "Products arrived", "Products scrapped",
            "Completion rate (%)", "Average flow time (min)",
            "Throughput (products/hour)", "WIP at horizon",
        ]
        metric = st.selectbox("Performance measure", metric_options, key="factory_compare_metric")
        mean_col, std_col = f"Mean {metric}", f"Std. dev. {metric}"
        plot_data = result[["Configuration", mean_col, std_col]].rename(
            columns={mean_col: "Average", std_col: "Standard deviation"}
        )
        fig = px.bar(plot_data, x="Configuration", y="Average", error_y="Standard deviation",
                     title=f"Configuration comparison — {metric}")
        st.plotly_chart(fig, use_container_width=True, key="factory_configuration_comparison_chart")
        st.download_button(
            "Download configuration comparison (CSV)",
            result.to_csv(index=False).encode("utf-8"),
            file_name="factory_configuration_comparison.csv",
            mime="text/csv",
        )

with tab5:
    st.subheader("Model explanation and equations")
    st.markdown(r"""
### 1. Production system and random inputs

One product passes through four serial stations in this order:

$$
\text{Cutting}\rightarrow\text{Drilling}\rightarrow
\text{Assembly}\rightarrow\text{Inspection}
$$

Each stage has a configurable number of parallel identical machines sharing one FIFO input queue. The machine count is an optimization decision as well as a user input. Let $A_i$ denote the inter-arrival interval between products.

**Normal inter-arrival or processing time (positive-truncated Normal)**

$$
Y\sim\mathcal N(\mu,\sigma^2),\qquad X=Y\mid Y>0
$$

The simulator repeatedly samples from the Normal distribution until a positive value is obtained (up to 1,000 attempts). For processing at station $i$:

$$
\mu_i=\text{configured station mean},\qquad
\sigma_i=\mu_i\,\sigma_i
$$

where $\sigma_i$ is the configured standard deviation for station $i$.

**Uniform distribution**

$$
X\sim U(a,b),\qquad
f_X(x)=\frac{1}{b-a},\quad a\leq x\leq b
$$

**Custom discrete distribution**

For positive values $x_1,\ldots,x_m$ and non-negative weights $w_i$:

$$
p_i=\frac{w_i}{\sum_{j=1}^{m}w_j},\qquad
P(X=x_i)=p_i
$$

Each station has its own independent distribution type and parameters: Normal mean and standard deviation, Uniform bounds, or Custom values and probabilities.

### 2. Machine reliability model

Each station independently selects a distribution for its time between failures (MTBF) and repair duration:

- **Normal:** configured mean and standard deviation; non-positive samples are rejected.
- **Uniform:** configured positive minimum and maximum.
- **Custom:** discrete values with normalized non-negative weights.

A failure interrupts an active operation. The operation restarts from the beginning after repair; previously completed processing on that product is not retained. The event engine processes arrivals, completions, failures, and repairs in chronological order.

### 3. Quality inspection

The implementation performs the defect check only after the final Inspection station. Its defect probability is sampled from the configured Fixed, Normal (rejection-sampled within $[0,1]$), Uniform on configured bounds in $[0,1]$, or Custom discrete distribution. A separate Bernoulli draw then determines whether the product is scrapped:

$
P(\text{scrap at }i\mid p_{d,i})=p_{d,i},\qquad
P(\text{pass at }i\mid p_{d,i})=1-p_{d,i}
$

### 4. Station performance equations

For station $i$, over simulation horizon $H$:

**Machine utilization**

$$
U_i(\%)=100\times\frac{B_i}{H}
$$

where $B_i$ is accumulated machine busy time. If a breakdown interrupts an operation, elapsed processing before failure is included in busy time.

**Downtime**

$$
D_i=\min(H,\text{sum of repair durations recorded at station }i)
$$

**Time-weighted average queue length**

Let $Q_i(t)$ be the number waiting in station $i$'s FIFO queue (excluding the product in service). The reported average is:

$$
\bar Q_i=\frac{1}{H}\int_0^H Q_i(t)\,dt
$$

The simulator evaluates this exactly over event intervals as $\sum_k Q_{i,k}(t_{k+1}-t_k)/H$.

**Bottleneck estimate**

$$
i^*=\arg\max_i\bar Q_i
$$

The station with the largest time-weighted average queue is labelled the estimated bottleneck.

### 5. Machine-allocation optimization

The optimizer enumerates integer allocations $(m_1,m_2,m_3,m_4)$ within the selected per-stage and total-machine limits. Each candidate is simulated over multiple replications using matched seeds. It recommends the allocation with the **fewest total machines** whose mean throughput meets the target. Ties are resolved by lower throughput standard deviation, then higher mean throughput. If no allocation meets the target, no feasible recommendation is reported and the tested results are shown.

### 6. Cost model

For station $i$, let $m_i$ be its machine count, $c_i^M$ the purchase cost per machine, $c_i^W$ the working cost per busy machine-hour, $B_i$ total busy minutes, $c_i^R$ repair cost per downtime-hour, and $D_i$ total downtime minutes.

$C_i^M=m_i c_i^M,\quad C_i^W=\frac{B_i}{60}c_i^W,\quad C_i^R=\frac{D_i}{60}c_i^R$

$C_{total}=\sum_i(C_i^M+C_i^W+C_i^R)$

Machine purchase cost is a one-time capital cost per selected machine. Working and repair costs are accumulated over the simulated shift; working cost is charged on busy time and repair cost on downtime.

### 7. System-level performance equations

Let $N_a$ be products that arrive by the horizon, $N_g$ good products completed, and $N_s$ products scrapped.

**Completion rate**

$$
\text{Completion rate}(\%)=100\times\frac{N_g}{N_a}
$$

**Flow time for good product j**

$$
F_j=t_{j,\text{good completion}}-t_{j,\text{arrival}}
$$

**Average flow time**

$$
\bar F=\frac{1}{N_g}\sum_{j=1}^{N_g}F_j
$$

**Throughput**

$$
\text{Throughput}=
\frac{N_g}{H/60}\quad\text{products/hour}
$$

**Work-in-process at horizon**

$$
WIP(H)=\text{number of arrived products not yet completed or scrapped at }H
$$

Products still waiting or being processed when the horizon ends remain in WIP.

### 8. Configuration/scenario comparison

For each configuration and metric $X$, the simulator runs $R$ replications. Replication seeds are matched across configurations (the same seed is used for replication index $r$).

$$
\bar X=\frac{1}{R}\sum_{r=1}^{R}X_r
$$
$$
s_X=\sqrt{\frac{1}{R-1}\sum_{r=1}^{R}(X_r-\bar X)^2}
$$

The comparison reports the replication mean and sample standard deviation for arrivals, good output, scrap, completion rate, flow time, throughput, and WIP.
""")

    st.markdown(r"""
### 9. Implementation-specific formula clarifications

**Quality inspection**

The event engine checks quality only after the final Inspection station. The defect probability is sampled from its configured distribution, followed by a Bernoulli trial:

$$
p_d \sim F_d
$$

$$
Z \sim \operatorname{Bernoulli}(p_d)
$$

$Z=1$ means the product is scrapped; $Z=0$ means it is completed successfully. Earlier stations do not perform defect checks.

**Machine utilization and downtime**

For station $i$, $m_i$ is its number of parallel machines, $B_i$ is total busy minutes across those machines, and $H$ is the simulation horizon in minutes.

$$
U_i(\%) = 100 \times \frac{B_i}{m_i H}
$$

Reported downtime is capped at available machine time:

$$
D_i = \min\left(m_i H, \sum_{r=1}^{m_i} D_{ir}\right)
$$

**Station costs**

Let $c_i^M$ be purchase cost per machine, $c_i^W$ working cost per hour, and $c_i^R$ repair cost per hour.

$$
C_i^M = m_i c_i^M
$$

$$
C_i^W = \frac{B_i}{60} c_i^W
$$

$$
C_i^R = \frac{\sum_{r=1}^{m_i}D_{ir}}{60} c_i^R
$$

Total station cost is the sum of these three components.

**Machine failures and interrupted operations**

A failure interrupts the current operation. The elapsed portion is counted as busy time. The product returns to the front of that station's FIFO queue, and the full operation is sampled and restarted after repair. A failure event is ignored if its operation identifier no longer matches the machine's active operation.

**Average queue length and bottleneck**

Let $Q_{ik}$ be the number of products waiting in station $i$'s queue after event $k$, at time $t_k$.

$$
\bar Q_i = \frac{1}{H}\sum_k Q_{ik}(t_{k+1}-t_k)
$$

The final interval ends at horizon $H$. Products currently being processed are not included in the queue. The bottleneck is the station with the largest average queue length.

**Completion, throughput, and WIP**

Completion rate is good products completed divided by products arriving during the horizon. Throughput is good products completed divided by horizon hours:

$$
TH = \frac{N_{completed}}{H/60}
$$

WIP (work in process) is the number of products still present when the horizon is reached. Arrivals and event processing stop at the horizon; unfinished products remain in WIP.
    """)

    st.info("Use a fixed seed to reproduce a run. Configuration comparison uses repeated runs with matched replication seeds.")
