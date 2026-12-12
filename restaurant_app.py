import streamlit as st
import pandas as pd
import plotly.express as px

from restaurant_simulation import (
    RestaurantConfig, simulate_restaurant, compare_restaurant_configurations,
    find_optimal_restaurant_configuration, distribution_profile,
)

st.set_page_config(page_title="SmartRestaurant | Restaurant Simulator", layout="wide")
st.title("SmartRestaurant")
st.caption("Discrete-event restaurant simulator with dine-in and delivery service")
st.markdown("Simulate individual customer arrivals, dine-in service, kitchen preparation, and home delivery. Compare operating policies and find a cost-effective staffing and table configuration.")


def distribution_controls(label, prefix, defaults):
    choices = ["Normal", "Fixed", "Uniform", "Custom"]
    kind = st.selectbox(label + " distribution", choices, index=choices.index(defaults[0]), key=prefix + "_dist")
    mean, std, low, high, values, probs = defaults[1:]
    if kind == "Fixed":
        mean = st.number_input(label + " fixed duration (min)", 0.1, None, float(mean), 0.5, key=prefix + "_fixed")
    elif kind == "Normal":
        mean = st.number_input(label + " mean (min)", 0.1, None, float(mean), 0.5, key=prefix + "_mean")
        std = st.number_input(label + " standard deviation (min)", 0.0, None, float(std), 0.5, key=prefix + "_std")
    elif kind == "Uniform":
        low = st.number_input(label + " minimum (min)", 0.1, None, float(low), 0.5, key=prefix + "_min")
        high = st.number_input(label + " maximum (min)", float(low), None, max(float(low), float(high)), 0.5, key=prefix + "_max")
    else:
        v = st.text_input(label + " custom values (min)", ", ".join(map(str, values)), key=prefix + "_values")
        p = st.text_input(label + " custom probabilities", ", ".join(map(str, probs)), key=prefix + "_probs")
        try:
            values = tuple(float(x.strip()) for x in v.split(",") if x.strip())
            probs = tuple(float(x.strip()) for x in p.split(",") if x.strip())
        except ValueError:
            st.error(label + ": custom values and probabilities must be numeric.")
            st.stop()
    return (kind, float(mean), float(std), float(low), float(high), tuple(values), tuple(probs))


with st.sidebar:
    st.header("Simulation settings")
    seed = st.number_input("Random seed", 0, None, 42, key="restaurant_seed")
    horizon_hours = st.number_input("Restaurant operating period (hours)", 1, None, 8, 1)
    st.header("Restaurant resources")
    tables = st.number_input("Number of tables", 0, None, 11)
    waiters = st.number_input("Number of waiters", 1, None, 3)
    chefs = st.number_input("Number of chefs", 1, None, 3)
    delivery_staff = st.number_input("Number of delivery workers", 1, None, 2)
    st.header("Staffing costs")
    waiter_cost = st.number_input("Hourly salary per waiter", 0.0, None, 35.0, 5.0)
    chef_cost = st.number_input("Hourly salary per chef", 0.0, None, 50.0, 5.0)
    delivery_cost = st.number_input("Hourly salary per delivery worker", 0.0, None, 35.0, 5.0)
    st.header("Customer arrivals")
    arrivals = distribution_controls("Time between customer arrivals", "restaurant_arrival", ("Normal", 5.0, 1.5, 2.0, 8.0, (2, 4, 6, 8), (0.1, 0.4, 0.4, 0.1)))
    delivery_arrivals = distribution_controls("Time between delivery order arrivals", "restaurant_delivery_arrival", ("Normal", 8.0, 2.0, 3.0, 13.0, (4, 8, 12), (0.25, 0.5, 0.25)))
    st.caption("Dine-in customers and delivery orders arrive independently, each with its own inter-arrival distribution.")
    st.header("Service-time distributions")
    order = distribution_controls("Order taking", "restaurant_order", ("Normal", 3.0, 0.7, 1.0, 5.0, (2, 3, 4, 5), (0.2, 0.4, 0.3, 0.1)))
    cook = distribution_controls("Food preparation", "restaurant_cook", ("Normal", 12.0, 3.0, 6.0, 18.0, (8, 10, 12, 16), (0.15, 0.3, 0.4, 0.15)))
    serve = distribution_controls("Food serving", "restaurant_serve", ("Normal", 2.0, 0.5, 1.0, 4.0, (1, 2, 3), (0.2, 0.6, 0.2)))
    dining = distribution_controls("Dining", "restaurant_dining", ("Normal", 35.0, 8.0, 20.0, 55.0, (25, 35, 45, 55), (0.15, 0.4, 0.3, 0.15)))
    cleaning = distribution_controls("Table cleaning", "restaurant_clean", ("Normal", 4.0, 1.0, 2.0, 6.0, (3, 4, 5), (0.25, 0.5, 0.25)))
    delivery_time = distribution_controls("Delivery travel time", "restaurant_delivery", ("Normal", 20.0, 5.0, 10.0, 30.0, (15, 20, 25), (0.25, 0.5, 0.25)))


def make_config(**overrides):
    args = dict(horizon=float(horizon_hours * 60), seed=int(seed),
        tables=int(tables), waiters=int(waiters), chefs=int(chefs),
        delivery_staff=int(delivery_staff),
        arrival_distribution=arrivals[0], arrival_mean=arrivals[1], arrival_std=arrivals[2],
        arrival_min=arrivals[3], arrival_max=arrivals[4],
        arrival_custom_values=arrivals[5], arrival_custom_probabilities=arrivals[6],
        delivery_arrival_distribution=delivery_arrivals[0], delivery_arrival_mean=delivery_arrivals[1],
        delivery_arrival_std=delivery_arrivals[2], delivery_arrival_min=delivery_arrivals[3],
        delivery_arrival_max=delivery_arrivals[4], delivery_arrival_custom_values=delivery_arrivals[5],
        delivery_arrival_custom_probabilities=delivery_arrivals[6])
    for prefix, spec in (("order", order), ("cook", cook), ("serve", serve),
                         ("dining", dining), ("cleaning", cleaning), ("delivery", delivery_time)):
        args.update({prefix + "_distribution": spec[0], prefix + "_mean": spec[1],
            prefix + "_std": spec[2], prefix + "_min": spec[3], prefix + "_max": spec[4],
            prefix + "_custom_values": spec[5], prefix + "_custom_probabilities": spec[6]})
    args.update(overrides)
    return RestaurantConfig(**args)


cfg = make_config()
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Simulation & results", "Input distributions", "Policy comparison",
    "Optimal policy finder", "Model explanation"
])

with tab1:
    try:
        event_log, customer_data, table_data, resource_data, queue_data, summary = simulate_restaurant(cfg)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    total_staff_cost_per_hour = (int(waiters) * float(waiter_cost) + int(chefs) * float(chef_cost) + int(delivery_staff) * float(delivery_cost))
    metrics = [
        ("Total customers served", f"{summary['Total customers served']:,}"),
        ("Dine-in completed", f"{summary['Dine-in customers completed']:,}"),
        ("Delivery orders completed", f"{summary['Delivery orders completed']:,}"),
        ("Throughput", f"{summary['Throughput (customers/hour)']:.1f} customers/hr"),
        ("Average table waiting time", f"{summary['Average table waiting time (min)']:.2f} min"),
        ("Average delivery waiting time", f"{summary['Average delivery waiting time (min)']:.2f} min"),
        ("Total staff cost / hour", f"{total_staff_cost_per_hour:,.2f}"),
    ]
    cols = st.columns(len(metrics))
    for col, (label, value) in zip(cols, metrics):
        col.metric(label, value)
    st.subheader("Customer outcomes")
    outcomes = pd.DataFrame({"Outcome": ["Dine-in completed", "Delivery completed", "Unable to get a table", "Still in process"],
        "Customers": [summary["Dine-in customers completed"], summary["Delivery orders completed"],
            summary["Customers unable to get a table"],
            max(0, summary["Customers arrived"] - summary["Total customers served"] - summary["Customers unable to get a table"])]})
    st.plotly_chart(px.pie(outcomes, names="Outcome", values="Customers", hole=0.35), use_container_width=True)
    left, right = st.columns(2)
    with left:
        st.plotly_chart(px.bar(resource_data, x="Resource", y="Utilization (%)", title="Resource utilization"), use_container_width=True)
    with right:
        st.plotly_chart(px.bar(queue_data, x="Queue", y="Time-weighted average length", title="Average queue length"), use_container_width=True)
    st.plotly_chart(px.bar(table_data, x="Table", y="Utilization (%)", title="Table utilization"), use_container_width=True)
    st.subheader("Detailed results")
    st.dataframe(pd.DataFrame({"Metric": list(summary.keys()), "Value": list(summary.values())}), hide_index=True, use_container_width=True)
    st.download_button("Download event log (CSV)", event_log.to_csv(index=False).encode(), "restaurant_event_log.csv", "text/csv")
    st.download_button("Download customer results (CSV)", customer_data.to_csv(index=False).encode(), "restaurant_customer_results.csv", "text/csv")
    st.download_button("Download table statistics (CSV)", table_data.to_csv(index=False).encode(), "restaurant_table_statistics.csv", "text/csv")
    with st.expander("Inspect event log"):
        st.dataframe(event_log, use_container_width=True, height=350)
    with st.expander("Inspect customer records"):
        st.dataframe(customer_data, use_container_width=True, height=350)

with tab2:
    st.subheader("Input distribution validation")
    profiles = [("Dine-in customer inter-arrival", arrivals), ("Delivery order inter-arrival", delivery_arrivals), ("Order taking", order),
        ("Food preparation", cook), ("Food serving", serve), ("Dining", dining),
        ("Table cleaning", cleaning), ("Delivery travel time", delivery_time)]
    for label, spec in profiles:
        kind, mean, std, low, high, values, probs = spec
        profile = distribution_profile(kind, mean, std, low, high, values, probs)
        fig = px.line(profile, x="Value", y="Theoretical probability", markers=(kind == "Custom"), title=f"{label} — {kind}")
        if kind in ("Uniform", "Custom", "Fixed"):
            fig = px.bar(profile, x="Value", y="Theoretical probability", title=f"{label} — {kind}")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(profile, hide_index=True, use_container_width=True)

with tab3:
    st.subheader("Policy comparison")
    st.write("Compare two independent operating policies. Each policy controls its tables, staffing, separate dine-in and delivery arrival processes, and service-time distributions. Both policies use matched replication seeds.")
    def policy_editor(label, prefix, defaults):
        with st.expander(label, expanded=False):
            left, right = st.columns(2)
            with left:
                ph = st.number_input("Operating period (hours)", 1, None, int(defaults.horizon / 60), 1, key=prefix+"_h")
                pt = st.number_input("Number of tables", 0, None, defaults.tables, key=prefix+"_t")
                pw = st.number_input("Waiters", 1, None, defaults.waiters, key=prefix+"_w")
                pc = st.number_input("Chefs", 1, None, defaults.chefs, key=prefix+"_c")
                pdw = st.number_input("Delivery workers", 1, None, defaults.delivery_staff, key=prefix+"_dw")
                ad = (defaults.arrival_distribution, defaults.arrival_mean, defaults.arrival_std, defaults.arrival_min, defaults.arrival_max, defaults.arrival_custom_values, defaults.arrival_custom_probabilities)
                pa = distribution_controls("Dine-in customer inter-arrival", prefix+"_arrival", ad)
                dd = (defaults.delivery_arrival_distribution, defaults.delivery_arrival_mean, defaults.delivery_arrival_std, defaults.delivery_arrival_min, defaults.delivery_arrival_max, defaults.delivery_arrival_custom_values, defaults.delivery_arrival_custom_probabilities)
                pda = distribution_controls("Delivery order inter-arrival", prefix+"_delivery_arrival", dd)
            with right:
                specs = {}
                for field, title in (("order","Order taking"),("cook","Food preparation"),("serve","Food serving"),("dining","Dining"),("cleaning","Table cleaning"),("delivery","Delivery travel time")):
                    d = tuple(getattr(defaults, field+"_"+suffix) for suffix in ("distribution","mean","std","min","max","custom_values","custom_probabilities"))
                    specs[field] = distribution_controls(title, prefix+"_"+field, d)
            updates = {"horizon": ph*60, "tables": pt, "waiters": pw, "chefs": pc,
                "delivery_staff": pdw,
                "arrival_distribution": pa[0], "arrival_mean": pa[1], "arrival_std": pa[2],
                "arrival_min": pa[3], "arrival_max": pa[4], "arrival_custom_values": pa[5],
                "arrival_custom_probabilities": pa[6],
                "delivery_arrival_distribution": pda[0], "delivery_arrival_mean": pda[1],
                "delivery_arrival_std": pda[2], "delivery_arrival_min": pda[3],
                "delivery_arrival_max": pda[4], "delivery_arrival_custom_values": pda[5],
                "delivery_arrival_custom_probabilities": pda[6], "seed": int(seed)}
            for field, spec in specs.items():
                for suffix, value in zip(("distribution","mean","std","min","max","custom_values","custom_probabilities"), spec):
                    updates[field+"_"+suffix] = value
            return RestaurantConfig(**{**defaults.__dict__, **updates})
    policy_a = policy_editor("Policy A", "restaurant_policy_a", cfg)
    policy_b_defaults = RestaurantConfig(**{**cfg.__dict__, "tables": cfg.tables + 1,
        "waiters": cfg.waiters + 1, "chefs": cfg.chefs + 1,
        "delivery_staff": cfg.delivery_staff + 1})
    policy_b = policy_editor("Policy B", "restaurant_policy_b", policy_b_defaults)
    reps = st.number_input("Replications for each policy", 1, None, 30, 1, key="restaurant_policy_reps")
    st.caption(f"Total simulations: 2 policies × {int(reps)} replications = {2 * int(reps):,} simulation runs.")
    if st.button("Compare policies", type="primary"):
        try:
            st.session_state["restaurant_comparison"] = compare_restaurant_configurations(
                {"Policy A": policy_a, "Policy B": policy_b}, int(reps))
        except ValueError as exc:
            st.error(str(exc))
    if "restaurant_comparison" in st.session_state:
        result = st.session_state["restaurant_comparison"]
        st.dataframe(result, use_container_width=True, hide_index=True)
        metrics_to_plot = [x for x in result.columns if x.startswith("Mean ") and result[x].dtype != object]
        plot = result[["Configuration"] + metrics_to_plot].melt(id_vars="Configuration", var_name="Metric", value_name="Value")
        st.plotly_chart(px.bar(plot, x="Metric", y="Value", color="Configuration", barmode="group"), use_container_width=True)
        st.download_button("Download policy comparison (CSV)", result.to_csv(index=False).encode(), "restaurant_policy_comparison.csv", "text/csv")

with tab4:
    st.subheader("Optimal policy finder")
    st.write("Find the least-cost combination of tables and staff that meets the waiting-time and throughput targets. Both arrival processes and all service distributions remain fixed during the search.")
    fixed = [("Operating period (hours)", cfg.horizon/60), ("Random seed", cfg.seed),
        ("Dine-in arrival distribution", cfg.arrival_distribution),
        ("Delivery arrival distribution", cfg.delivery_arrival_distribution),
        ("Delivery arrival mean / fixed interval (min)", cfg.delivery_arrival_mean), ("Waiter hourly salary", waiter_cost),
        ("Chef hourly salary", chef_cost), ("Delivery worker hourly salary", delivery_cost)]
    for field, title in (("order","Order taking"),("cook","Food preparation"),("serve","Food serving"),("dining","Dining"),("cleaning","Table cleaning"),("delivery","Delivery travel time")):
        fixed.append((title+" distribution", getattr(cfg, field+"_distribution")))
        fixed.append((title+" mean / fixed value (min)", getattr(cfg, field+"_mean")))
        fixed.append((title+" standard deviation (min)", getattr(cfg, field+"_std")))
    st.dataframe(pd.DataFrame(fixed, columns=["Fixed input","Value"]), hide_index=True, use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        tmin = st.number_input("Minimum tables", 0, None, 5, key="opt_tmin")
        tmax = st.number_input("Maximum tables", int(tmin), None, 15, key="opt_tmax")
        tstep = st.number_input("Table search step", 1, None, 1, key="opt_tstep")
        wmin = st.number_input("Minimum waiters", 1, None, 1, key="opt_wmin")
        wmax = st.number_input("Maximum waiters", int(wmin), None, 6, key="opt_wmax")
        wstep = st.number_input("Waiter search step", 1, None, 1, key="opt_wstep")
    with c2:
        cmin = st.number_input("Minimum chefs", 1, None, 1, key="opt_cmin")
        cmax = st.number_input("Maximum chefs", int(cmin), None, 6, key="opt_cmax")
        cstep = st.number_input("Chef search step", 1, None, 1, key="opt_cstep")
        dmin = st.number_input("Minimum delivery workers", 1, None, 1, key="opt_dmin")
        dmax = st.number_input("Maximum delivery workers", int(dmin), None, 5, key="opt_dmax")
        dstep = st.number_input("Delivery-worker search step", 1, None, 1, key="opt_dstep")
    r1, r2, r3, r4 = st.columns(4)
    with r1:
        max_wait = st.number_input("Maximum average table wait (min)", 0.0, None, 10.0, 1.0)
    with r2:
        max_delivery_wait = st.number_input("Maximum average delivery wait (min)", 0.0, None, 10.0, 1.0)
    with r3:
        min_rate = st.number_input("Minimum throughput (customers/hour)", 0.0, None, 5.0, 1.0)
    with r4:
        reps_opt = st.number_input("Replications", 1, None, 5, 1, key="restaurant_opt_reps")
    max_staff_cost_per_hour = st.number_input("Maximum staff cost per hour", 0.0, None,
        float(total_staff_cost_per_hour), 10.0, key="restaurant_opt_max_staff_cost")
    candidates = ((int(tmax)-int(tmin))//int(tstep)+1) * ((int(wmax)-int(wmin))//int(wstep)+1) * ((int(cmax)-int(cmin))//int(cstep)+1) * ((int(dmax)-int(dmin))//int(dstep)+1)
    st.caption(f"Search size: {candidates:,} resource combinations × {int(reps_opt)} replications = {candidates * int(reps_opt):,} total simulations.")
    if st.button("Find optimal policy", type="primary"):
        progress = st.progress(0, text="Running simulations: 0 / 0")
        def update_progress(done, total):
            progress.progress(done/total if total else 0, text=f"Running simulations: {done:,} / {total:,}")
        try:
            result = find_optimal_restaurant_configuration(cfg,
                range(int(tmin),int(tmax)+1,int(tstep)),
                range(int(wmin),int(wmax)+1,int(wstep)),
                range(int(cmin),int(cmax)+1,int(cstep)), int(reps_opt),
                waiter_cost, chef_cost, delivery_cost, max_wait, min_rate,
                progress_callback=update_progress,
                max_average_delivery_wait=max_delivery_wait,
                max_staff_cost_per_hour=float(max_staff_cost_per_hour),
                delivery_staff_counts=range(int(dmin),int(dmax)+1,int(dstep)))
            st.session_state["restaurant_optimal"] = result
        except ValueError as exc:
            st.error(str(exc))
    if "restaurant_optimal" in st.session_state:
        result = st.session_state["restaurant_optimal"]
        best = result[result["Feasible"]]
        if not best.empty:
            st.success("Recommended lowest-cost policy")
            st.dataframe(best.head(1), use_container_width=True, hide_index=True)
        else:
            st.warning("No candidate meets both service targets. The closest candidates are shown below.")
        st.dataframe(result, use_container_width=True, hide_index=True)
        st.plotly_chart(px.imshow(result.pivot_table(index="Tables", columns="Waiters", values="Mean throughput (customers/hour)", aggfunc="mean"), labels={"color":"Customers/hour"}, title="Throughput by tables and waiters", aspect="auto"), use_container_width=True)
        st.caption("Mean delivery waiting time is the average time a prepared delivery order waits in the delivery queue before a delivery worker starts the trip. A candidate is feasible only when its mean table wait and mean delivery wait are within their maximum limits, throughput meets its minimum target, and staff cost stays within budget.")
        st.download_button("Download optimization results (CSV)", result.to_csv(index=False).encode(), "restaurant_optimal_policy.csv", "text/csv")

with tab5:
    st.subheader("Model explanation")
    st.markdown(r"""
### 1. Restaurant flow

Dine-in customers and delivery orders arrive independently.

**Dine-in:** table queue → table assignment → waiter takes order → kitchen prepares food → waiter serves customer → dining → table cleaning → departure.

**Delivery:** kitchen queue → food preparation → delivery queue → delivery worker dispatch → order delivered.

Tables, waiters, chefs, and delivery workers have limited capacity. Arrivals stop at the operating horizon; customers and orders already admitted are allowed to finish.

### 2. Random inputs

The model samples two arrival intervals (dine-in and delivery) and service durations (order taking, cooking, serving, dining, table cleaning, and delivery travel).

**Fixed:**

$$
X=c
$$

**Positive-truncated Normal:**

$$
Y\sim\mathcal N(\mu,\sigma^2),\qquad X=Y\mid Y>0
$$

**Uniform:**

$$
X\sim U(a,b)
$$

**Custom discrete:** for values $x_j$ and non-negative weights $w_j$:

$$
p_j=\frac{w_j}{\sum_k w_k},\qquad P(X=x_j)=p_j
$$

Normal sampling stops after 1,000 unsuccessful attempts and raises a validation error if no positive sample is obtained.

### 3. Queue lengths and waiting times

For each queue $q$, $Q_q(t)$ is the number waiting (not including customers in service). Over operating horizon $H$, its time-weighted average length is:

$$
\bar Q_q=\frac{1}{H}\int_0^H Q_q(t)\,dt
$$

For a customer/order entering a measured queue at time $a_j$ and starting service at time $s_j$, waiting time is:

$$
W_j=s_j-a_j
$$

The reported average waiting times are for the table, waiter, and delivery queues. Delivery waiting time is measured from when food preparation finishes and the order joins the delivery queue until a delivery worker starts the trip. It does not include kitchen waiting or delivery travel time. The kitchen queue length is reported, but kitchen waiting time is not a summary metric.

### 4. Resource utilization

For a resource pool $r$, let $B_r$ be its accumulated busy minutes, $c_r$ its number of resources, and $H$ the operating horizon.

$$
U_r(\%)=100\frac{B_r}{c_rH}
$$

For tables, busy time runs from seating until cleaning is complete. Waiter time includes order taking, serving, and cleaning; chef time includes food preparation; delivery-worker time includes delivery travel. Reported utilization is capped at 100%.

### 5. Completion and throughput

For each completed dine-in customer or delivered order $j$:

$$
F_j=t_{j,completion}-t_{j,arrival}
$$

Average time to completion and throughput are:

$$
\bar F=\frac{1}{n}\sum_{j=1}^{n}F_j
$$

$$
TH=\frac{N_{dine}+N_{delivery}}{H/60}
\quad\text{customers/orders per hour}
$$

### 6. Staffing optimization

For staffing counts of waiters $W$, chefs $C$, and delivery workers $D$, the configured staff cost per hour is:

$$
C_{staff}=Wc_W+Cc_C+Dc_D
$$

A candidate must meet both constraints:

$$
\bar W_{table}\leq W_{max},\qquad
\overline{TH}\geq TH_{min}
$$

Feasible candidates are ranked by lower staffing cost, then lower mean table waiting time. Table count is also varied in the search but has no cost term in this objective.

### 7. Policy comparison

For metric $X$ across $R$ replications, the mean and sample standard deviation are:

$$
\bar X=\frac{1}{R}\sum_{r=1}^{R}X_r
$$

$$
s_X=\sqrt{\frac{1}{R-1}\sum_{r=1}^{R}(X_r-\bar X)^2}
$$
""")
