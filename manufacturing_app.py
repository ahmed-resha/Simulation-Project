import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from manufacturing_simulation import (
    FactoryConfig, STATIONS, compare_factory_scenarios, compare_factory_configurations,
    distribution_profile, simulate_factory,
)

st.set_page_config(page_title="SmartFactory | Production Line Simulator", page_icon="🏭", layout="wide")
st.title("SmartFactory")
st.caption("Discrete-event smart manufacturing production line simulator")
st.markdown("Model a four-stage factory, investigate machine breakdowns, identify bottlenecks, and compare operational scenarios.")

with st.sidebar:
    st.header("Simulation settings")
    seed = st.number_input("Random seed", 0, 999999, 42, key="factory_seed")
    st.header("Simulation horizon")
    horizon = st.slider("Shift duration (minutes)", 60, 1440, 480, 30)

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

    station_means = []
    station_distributions = []
    station_cvs = []
    station_uniform_min = []
    station_uniform_max = []
    station_custom_values = []
    station_custom_probabilities = []
    station_mtbf = []
    station_repair_mean = []
    station_defect_probabilities = []
    st.header("Station-specific settings")
    mean_defaults = [3.0, 4.0, 5.0, 2.0]
    for i, station in enumerate(STATIONS):
        with st.expander(station, expanded=(i == 0)):
            station_means.append(st.number_input(f"{station} mean processing time (min)", 0.1, 120.0, mean_defaults[i], 0.5, key=f"main_{station}_mean"))
            kind = st.selectbox(f"{station} processing distribution", ["Normal", "Uniform", "Custom"], key=f"main_{station}_dist")
            station_distributions.append(kind)
            cv_value, lo, hi = 0.20, 0.5, 10.0
            values, probs = (1.0, 2.0, 4.0, 6.0, 8.0), (0.1, 0.2, 0.4, 0.2, 0.1)
            if kind == "Normal":
                cv_value = st.slider(f"{station} coefficient of variation", 0.0, 1.5, 0.20, 0.05, key=f"main_{station}_cv")
            elif kind == "Uniform":
                lo = st.number_input(f"{station} minimum time (min)", 0.1, 120.0, 0.5, 0.5, key=f"main_{station}_min")
                hi = st.number_input(f"{station} maximum time (min)", float(lo), 240.0, 10.0, 0.5, key=f"main_{station}_max")
            else:
                raw_v = st.text_input(f"{station} custom values (min)", "1, 2, 4, 6, 8", key=f"main_{station}_values")
                raw_p = st.text_input(f"{station} custom probabilities", "0.1, 0.2, 0.4, 0.2, 0.1", key=f"main_{station}_probs")
                try:
                    values = tuple(float(x.strip()) for x in raw_v.split(",") if x.strip())
                    probs = tuple(float(x.strip()) for x in raw_p.split(",") if x.strip())
                except ValueError:
                    st.error(f"{station}: custom values and probabilities must be numeric.")
                    st.stop()
            station_cvs.append(cv_value)
            station_uniform_min.append(lo)
            station_uniform_max.append(hi)
            station_custom_values.append(values)
            station_custom_probabilities.append(probs)
            st.markdown("**Reliability and quality**")
            station_mtbf.append(st.number_input(f"{station} MTBF (min)", 1.0, 10000.0, 240.0, 10.0, key=f"main_{station}_mtbf"))
            station_repair_mean.append(st.number_input(f"{station} mean repair time (min)", 0.1, 2000.0, 20.0, 1.0, key=f"main_{station}_repair"))
            station_defect_probabilities.append(st.slider(f"{station} defect probability (%)", 0, 100, 4 if i == 3 else 0, 1, key=f"main_{station}_defect") / 100.0)
    defect_check_mode = st.selectbox("Defect check timing", ["Final inspection only", "After each station"], help="Final inspection only checks at Inspection. After each station checks immediately after every operation.")

cfg = FactoryConfig(
    horizon=float(horizon), arrival_distribution=arrival_distribution,
    arrival_mean=float(arrival_mean), arrival_std=float(arrival_std),
    arrival_min=float(arrival_min), arrival_max=float(arrival_max),
    arrival_custom_values=arrival_custom_values, arrival_custom_probabilities=arrival_custom_probabilities,
    cutting_mean=float(station_means[0]), drilling_mean=float(station_means[1]),
    assembly_mean=float(station_means[2]), inspection_mean=float(station_means[3]),
    station_distributions=tuple(station_distributions), station_cvs=tuple(station_cvs),
    station_uniform_min=tuple(station_uniform_min), station_uniform_max=tuple(station_uniform_max),
    station_custom_values=tuple(station_custom_values), station_custom_probabilities=tuple(station_custom_probabilities),
    station_mtbf=tuple(station_mtbf), station_repair_mean=tuple(station_repair_mean),
    defect_check_mode=defect_check_mode, station_defect_probabilities=tuple(station_defect_probabilities),
    seed=int(seed),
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
    st.subheader("Compare two factory configurations")
    st.write("Define Configuration A and Configuration B independently. Each is evaluated with repeated simulation runs using matched random seeds, just like the SmartStock policy comparison.")

    def factory_config_editor(label, prefix, defaults):
        with st.expander(label, expanded=(prefix == "A")):
            left, right = st.columns(2)
            with left:
                st.markdown("**System and arrivals**")
                p_horizon = st.number_input("Shift duration (minutes)", 30.0, 10000.0, float(defaults.horizon), 30.0, key=f"{prefix}_horizon")
                arrival_options = ["Normal", "Uniform", "Custom"]
                p_arrival_dist = st.selectbox("Inter-arrival distribution", arrival_options, index=arrival_options.index(defaults.arrival_distribution), key=f"{prefix}_arrival_dist")
                p_arrival_values, p_arrival_probs = defaults.arrival_custom_values, defaults.arrival_custom_probabilities
                if p_arrival_dist == "Normal":
                    p_arrival_mean = st.number_input("Mean inter-arrival time", 0.1, 1000.0, float(defaults.arrival_mean), 0.5, key=f"{prefix}_arrival_mean")
                    p_arrival_std = st.number_input("Inter-arrival standard deviation", 0.0, 500.0, float(defaults.arrival_std), 0.25, key=f"{prefix}_arrival_std")
                    p_arrival_min, p_arrival_max = defaults.arrival_min, defaults.arrival_max
                elif p_arrival_dist == "Uniform":
                    p_arrival_min = st.number_input("Minimum inter-arrival time", 0.1, 1000.0, float(defaults.arrival_min), 0.5, key=f"{prefix}_arrival_min")
                    p_arrival_max = st.number_input("Maximum inter-arrival time", float(p_arrival_min), 2000.0, max(float(p_arrival_min), float(defaults.arrival_max)), 0.5, key=f"{prefix}_arrival_max")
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

                st.markdown("**Processing-time distribution**")
                processing_options = ["Normal", "Uniform", "Custom"]
                p_processing_dist = st.selectbox("Processing distribution", processing_options, index=processing_options.index(defaults.processing_distribution), key=f"{prefix}_processing_dist")
                p_processing_values, p_processing_probs = defaults.processing_custom_values, defaults.processing_custom_probabilities
                if p_processing_dist == "Normal":
                    p_cv = st.slider("Processing-time coefficient of variation", 0.0, 1.5, float(defaults.processing_cv), 0.05, key=f"{prefix}_processing_cv")
                    p_processing_min, p_processing_max = defaults.processing_min, defaults.processing_max
                elif p_processing_dist == "Uniform":
                    p_processing_min = st.number_input("Minimum processing time", 0.1, 1000.0, float(defaults.processing_min), 0.5, key=f"{prefix}_processing_min")
                    p_processing_max = st.number_input("Maximum processing time", float(p_processing_min), 2000.0, max(float(p_processing_min), float(defaults.processing_max)), 0.5, key=f"{prefix}_processing_max")
                    p_cv = defaults.processing_cv
                else:
                    p_cv = defaults.processing_cv
                    p_processing_min, p_processing_max = defaults.processing_min, defaults.processing_max
                    pv = st.text_input("Custom processing values", ", ".join(map(str, defaults.processing_custom_values)), key=f"{prefix}_processing_values")
                    pp = st.text_input("Custom processing probabilities", ", ".join(map(str, defaults.processing_custom_probabilities)), key=f"{prefix}_processing_probs")
                    try:
                        p_processing_values = tuple(float(x.strip()) for x in pv.split(",") if x.strip())
                        p_processing_probs = tuple(float(x.strip()) for x in pp.split(",") if x.strip())
                    except ValueError:
                        st.error(f"{label}: custom processing entries must be numeric.")
                        st.stop()

            with right:
                st.markdown("**Independent station settings**")
                p_means, p_dists, p_cvs, p_mins, p_maxs = [], [], [], [], []
                p_values, p_probs, p_mtbfs, p_repairs, p_defect_probs = [], [], [], [], []
                defaults_means = [defaults.cutting_mean, defaults.drilling_mean, defaults.assembly_mean, defaults.inspection_mean]
                for i, station in enumerate(STATIONS):
                    with st.expander(station, expanded=(i == 0)):
                        p_means.append(st.number_input(f"{station} mean processing time", 0.1, 1000.0, float(defaults_means[i]), 0.5, key=f"{prefix}_{station}_mean"))
                        kinds = ["Normal", "Uniform", "Custom"]
                        default_kind = defaults.station_distributions[i]
                        kind = st.selectbox(f"{station} distribution", kinds, index=kinds.index(default_kind), key=f"{prefix}_{station}_dist")
                        p_dists.append(kind)
                        cv_i, min_i, max_i = defaults.station_cvs[i], defaults.station_uniform_min[i], defaults.station_uniform_max[i]
                        vals_i, probs_i = defaults.station_custom_values[i], defaults.station_custom_probabilities[i]
                        if kind == "Normal":
                            cv_i = st.slider(f"{station} CV", 0.0, 1.5, float(cv_i), 0.05, key=f"{prefix}_{station}_cv")
                        elif kind == "Uniform":
                            min_i = st.number_input(f"{station} minimum time", 0.1, 1000.0, float(min_i), 0.5, key=f"{prefix}_{station}_min")
                            max_i = st.number_input(f"{station} maximum time", float(min_i), 2000.0, max(float(min_i), float(max_i)), 0.5, key=f"{prefix}_{station}_max")
                        else:
                            raw_values = st.text_input(f"{station} custom values", ", ".join(map(str, vals_i)), key=f"{prefix}_{station}_values")
                            raw_probs = st.text_input(f"{station} custom probabilities", ", ".join(map(str, probs_i)), key=f"{prefix}_{station}_probs")
                            try:
                                vals_i = tuple(float(x.strip()) for x in raw_values.split(",") if x.strip())
                                probs_i = tuple(float(x.strip()) for x in raw_probs.split(",") if x.strip())
                            except ValueError:
                                st.error(f"{station}: custom entries must be numeric.")
                                st.stop()
                        p_cvs.append(cv_i); p_mins.append(min_i); p_maxs.append(max_i)
                        p_values.append(tuple(vals_i)); p_probs.append(tuple(probs_i))
                        p_mtbfs.append(st.number_input(f"{station} MTBF (min)", 1.0, 10000.0, float(defaults.station_mtbf[i]), 10.0, key=f"{prefix}_{station}_mtbf"))
                        p_repairs.append(st.number_input(f"{station} mean repair time (min)", 0.1, 2000.0, float(defaults.station_repair_mean[i]), 1.0, key=f"{prefix}_{station}_repair"))
                        p_defect_probs.append(st.slider(f"{station} defect probability (%)", 0, 100, int(round(defaults.station_defect_probabilities[i]*100)), 1, key=f"{prefix}_{station}_defect") / 100.0)
                p_check_mode = st.selectbox("Defect check timing", ["Final inspection only", "After each station"], index=["Final inspection only", "After each station"].index(defaults.defect_check_mode), key=f"{prefix}_defect_mode")
                p_seed = st.number_input("Base random seed", 0, 999999, int(defaults.seed), key=f"{prefix}_seed")

            return FactoryConfig(
                horizon=float(p_horizon),
                arrival_distribution=p_arrival_dist, arrival_mean=float(p_arrival_mean), arrival_std=float(p_arrival_std),
                arrival_min=float(p_arrival_min), arrival_max=float(p_arrival_max),
                arrival_custom_values=tuple(p_arrival_values), arrival_custom_probabilities=tuple(p_arrival_probs),
                processing_distribution=p_processing_dist, processing_cv=float(p_cv),
                processing_min=float(p_processing_min), processing_max=float(p_processing_max),
                processing_custom_values=tuple(p_processing_values), processing_custom_probabilities=tuple(p_processing_probs),
                cutting_mean=float(p_means[0]), drilling_mean=float(p_means[1]), assembly_mean=float(p_means[2]),
                inspection_mean=float(p_means[3]), station_distributions=tuple(p_dists), station_cvs=tuple(p_cvs),
                station_uniform_min=tuple(p_mins), station_uniform_max=tuple(p_maxs),
                station_custom_values=tuple(p_values), station_custom_probabilities=tuple(p_probs),
                station_mtbf=tuple(p_mtbfs), station_repair_mean=tuple(p_repairs),
                defect_check_mode=p_check_mode, station_defect_probabilities=tuple(p_defect_probs), seed=int(p_seed),
            )

    config_a = factory_config_editor("Configuration A", "A", cfg)
    config_b_defaults = FactoryConfig(**{
        **cfg.__dict__,
        "arrival_mean": cfg.arrival_mean * 0.9,
        "drilling_mean": max(0.1, cfg.drilling_mean * 0.9),
        "mtbf": cfg.mtbf * 1.2,
    })
    config_b = factory_config_editor("Configuration B", "B", config_b_defaults)
    reps_compare = st.slider("Replications per configuration", 5, 100, 30, 5, key="factory_compare_reps")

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
        st.subheader("Full configuration inputs and average results")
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
        st.plotly_chart(fig, use_container_width=True)
        st.download_button(
            "Download configuration comparison (CSV)",
            result.to_csv(index=False).encode("utf-8"),
            file_name="factory_configuration_comparison.csv",
            mime="text/csv",
        )

with tab4:
    st.subheader("Model explanation and equations")
    st.markdown(r"""
### 1. Production system and random inputs

One product passes through four serial stations in this order:

\[
\text{Cutting}\rightarrow\text{Drilling}\rightarrow
\text{Assembly}\rightarrow\text{Inspection}
\]

Each station has one machine and a FIFO input queue. Let \(A_i\) denote the inter-arrival interval between products.

**Normal inter-arrival or processing time (positive-truncated Normal)**

\[
Y\sim\mathcal N(\mu,\sigma^2),\qquad X=Y\mid Y>0
\]

The simulator repeatedly samples from the Normal distribution until a positive value is obtained (up to 1,000 attempts). For processing at station \(i\):

\[
\mu_i=\text{configured station mean},\qquad
\sigma_i=\mu_i\,CV
\]

where \(CV\) is the common coefficient of variation.

**Uniform distribution**

\[
X\sim U(a,b),\qquad
f_X(x)=\frac{1}{b-a},\quad a\leq x\leq b
\]

**Custom discrete distribution**

For positive values \(x_1,\ldots,x_m\) and non-negative weights \(w_i\):

\[
p_i=\frac{w_i}{\sum_{j=1}^{m}w_j},\qquad
P(X=x_i)=p_i
\]

The custom values and probabilities are shared by all stations when selected for processing times.

### 2. Machine reliability model

Time between failures and repair durations are Exponentially distributed:

\[
T_f\sim\operatorname{Exp}(\lambda_f),\qquad
\lambda_f=\frac{1}{MTBF}
\]
\[
T_r\sim\operatorname{Exp}(\lambda_r),\qquad
\lambda_r=\frac{1}{\text{Mean repair time}}
\]

Their probability density and mean are:

\[
f(t)=\lambda e^{-\lambda t},\quad t\geq0,
\qquad E[T]=\frac{1}{\lambda}
\]

A failure interrupts an active operation. The operation restarts from the beginning after repair; previously completed processing on that product is not retained. The event engine processes arrivals, completions, failures, and repairs in chronological order.

### 3. Quality inspection

After the Inspection station finishes, a product is scrapped with probability \(p_d\), otherwise it is counted as good output:

\[
P(\text{scrap})=p_d,\qquad
P(\text{good})=1-p_d
\]

A separate random draw is made for each inspected product.

### 4. Station performance equations

For station \(i\), over simulation horizon \(H\):

**Machine utilization**

\[
U_i(\%)=100\times\frac{B_i}{H}
\]

where \(B_i\) is accumulated machine busy time. If a breakdown interrupts an operation, elapsed processing before failure is included in busy time.

**Downtime**

\[
D_i=\min(H,\text{sum of repair durations recorded at station }i)
\]

**Time-weighted average queue length**

Let \(Q_i(t)\) be the number waiting in station \(i\)'s FIFO queue (excluding the product in service). The reported average is:

\[
\bar Q_i=\frac{1}{H}\int_0^H Q_i(t)\,dt
\]

The simulator evaluates this exactly over event intervals as \(\sum_k Q_{i,k}(t_{k+1}-t_k)/H\).

**Bottleneck estimate**

\[
i^*=\arg\max_i\bar Q_i
\]

The station with the largest time-weighted average queue is labelled the estimated bottleneck.

### 5. System-level performance equations

Let \(N_a\) be products that arrive by the horizon, \(N_g\) good products completed, and \(N_s\) products scrapped.

**Completion rate**

\[
\text{Completion rate}(\%)=100\times\frac{N_g}{N_a}
\]

**Flow time for good product j**

\[
F_j=t_{j,\text{good completion}}-t_{j,\text{arrival}}
\]

**Average flow time**

\[
\bar F=\frac{1}{N_g}\sum_{j=1}^{N_g}F_j
\]

**Throughput**

\[
\text{Throughput}=
\frac{N_g}{H/60}\quad\text{products/hour}
\]

**Work-in-process at horizon**

\[
WIP(H)=\text{number of arrived products not yet completed or scrapped at }H
\]

Products still waiting or being processed when the horizon ends remain in WIP.

### 6. Configuration/scenario comparison

For each configuration and metric \(X\), the simulator runs \(R\) replications. Replication seeds are matched across configurations (the same seed is used for replication index \(r\)).

\[
\bar X=\frac{1}{R}\sum_{r=1}^{R}X_r
\]
\[
s_X=\sqrt{\frac{1}{R-1}\sum_{r=1}^{R}(X_r-\bar X)^2}
\]

The comparison reports the replication mean and sample standard deviation for arrivals, good output, scrap, completion rate, flow time, throughput, and WIP.
""")
    st.info("Use a fixed seed to reproduce a run. Configuration comparison uses repeated runs with matched replication seeds.")
