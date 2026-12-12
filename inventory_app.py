import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def fmt(value):
    return ", ".join(map(str, value)) if isinstance(value, (tuple, list)) else str(value)

from inventory_simulation import Config, simulate, compare_policies, distribution_profile

st.set_page_config(page_title="SmartInventory | Inventory Simulator", page_icon="", layout="wide")
st.title("SmartInventory")
st.caption("Stochastic inventory and warehouse management simulator")
st.markdown("Explore how probability distributions for customer demand and supplier lead time affect service level and inventory cost.")

with st.sidebar:
    st.header("Simulation settings")
    seed = st.number_input("Random seed", 0, None, 42, key="stock_seed")
    days = st.number_input("Simulation horizon (days)", 30, None, 180, 15)
    initial_stock = st.number_input("Initial inventory (units)", 0, None, 100, 10)
    target = st.number_input("Target inventory level M", 1, None, 120, 5)
    review = st.number_input("Review interval N (days)", 1, None, 7)

    st.header("Customer demand distribution")
    demand_dist = st.selectbox("Demand distribution", ["Normal", "Fixed", "Uniform", "Custom"])
    demand_custom_values, demand_custom_probabilities = (5, 10, 15, 20), (0.1, 0.4, 0.4, 0.1)
    if demand_dist == "Fixed":
        demand_mean = st.number_input("Fixed daily demand (units)", 0, None, 10, 1)
        demand_std, demand_min, demand_max = 0.0, 2, 18
        st.caption("Demand is exactly this whole-number quantity every day.")
    elif demand_dist == "Normal":
        demand_mean = st.number_input("Demand mean (units/day)", 0.0, None, 10.0, 0.5)
        demand_std = st.number_input("Demand standard deviation", 0.0, None, 3.0, 0.5)
        demand_min, demand_max = 2, 18
        st.caption("Normal samples are rounded to whole units and negative values are clipped to zero.")
    elif demand_dist == "Uniform":
        demand_min = st.number_input("Minimum daily demand (units)", 0, None, 2)
        demand_max = st.number_input("Maximum daily demand (units)", int(demand_min), None, 18)
        demand_mean, demand_std = 10.0, 3.0
        demand_custom_values, demand_custom_probabilities = (5, 10, 15, 20), (0.1, 0.4, 0.4, 0.1)
        st.caption("Uniform demand is a discrete integer sample, inclusive of both limits.")
    else:
        demand_mean, demand_std, demand_min, demand_max = 10.0, 3.0, 2, 18
        demand_values_text = st.text_input("Custom demand values (units)", "5, 10, 15, 20")
        demand_probs_text = st.text_input("Custom demand probabilities", "0.1, 0.4, 0.4, 0.1")
        try:
            demand_custom_values = tuple(int(x.strip()) for x in demand_values_text.split(",") if x.strip())
            demand_custom_probabilities = tuple(float(x.strip()) for x in demand_probs_text.split(",") if x.strip())
        except ValueError:
            st.error("Custom demand values must be integers and probabilities must be numeric.")
            st.stop()
        st.caption("Enter matching non-negative integer values and probabilities. Probabilities are normalized automatically.")

    st.header("Supplier lead-time distribution")
    lead_dist = st.selectbox("Lead-time distribution", ["Normal", "Fixed", "Uniform", "Custom"])
    lead_custom_values, lead_custom_probabilities = (1, 2, 3, 4, 5), (0.1, 0.2, 0.4, 0.2, 0.1)
    if lead_dist == "Fixed":
        lead_mean = st.number_input("Fixed lead time (days)", 0, None, 3, 1)
        lead_std, lead_min, lead_max = 0.0, 1, 5
        st.caption("Every supplier delivery takes exactly this whole-number number of days.")
    elif lead_dist == "Normal":
        lead_mean = st.number_input("Lead-time mean (days)", 0.0, None, 3.0, 0.5)
        lead_std = st.number_input("Lead-time standard deviation (days)", 0.0, None, 1.0, 0.5)
        lead_min, lead_max = 1, 5
        st.caption("Normal lead times are rounded to whole days and negative values are clipped to zero.")
    elif lead_dist == "Uniform":
        lead_min = st.number_input("Minimum lead time (days)", 0, None, 1)
        lead_max = st.number_input("Maximum lead time (days)", int(lead_min), None, 5)
        lead_mean, lead_std = 3.0, 1.0
        lead_custom_values, lead_custom_probabilities = (1, 2, 3, 4, 5), (0.1, 0.2, 0.4, 0.2, 0.1)
        st.caption("Uniform lead time is a discrete integer sample, inclusive of both limits.")
    else:
        lead_mean, lead_std, lead_min, lead_max = 3.0, 1.0, 1, 5
        lead_values_text = st.text_input("Custom lead-time values (days)", "1, 2, 3, 4, 5")
        lead_probs_text = st.text_input("Custom lead-time probabilities", "0.1, 0.2, 0.4, 0.2, 0.1")
        try:
            lead_custom_values = tuple(int(x.strip()) for x in lead_values_text.split(",") if x.strip())
            lead_custom_probabilities = tuple(float(x.strip()) for x in lead_probs_text.split(",") if x.strip())
        except ValueError:
            st.error("Custom lead-time values must be integers and probabilities must be numeric.")
            st.stop()
        st.caption("Enter matching non-negative integer days and probabilities. Probabilities are normalized automatically.")

    st.header("Cost and shelf-life parameters")
    c_order = st.number_input("Ordering cost per order", 0.0, None, 40.0, 5.0)
    c_delivery = st.number_input("Delivery cost per order", 0.0, None, 15.0, 5.0)
    c_hold = st.number_input("Holding cost / unit / day", 0.0, None, 0.15, 0.05, format="%.2f")
    c_short = st.number_input("Shortage cost / unit", 0.0, None, 8.0, 1.0)
    c_expiry = st.number_input("Expiry cost / unit", 0.0, None, 2.0, 0.5)
    shelf = st.number_input("Shelf life (days; 0 disables expiry)", 0, None, 60, 5)

cfg = Config(
    days=int(days), initial_stock=int(initial_stock), target_level=int(target),
    review_interval=int(review), demand_distribution=demand_dist,
    demand_mean=float(demand_mean), demand_std=float(demand_std),
    demand_min=int(demand_min), demand_max=int(demand_max),
    demand_custom_values=tuple(demand_custom_values),
    demand_custom_probabilities=tuple(demand_custom_probabilities),
    lead_time_distribution=lead_dist, lead_time_mean=float(lead_mean),
    lead_time_std=float(lead_std), lead_time_min=int(lead_min),
    lead_time_max=int(lead_max),
    lead_time_custom_values=tuple(lead_custom_values),
    lead_time_custom_probabilities=tuple(lead_custom_probabilities),
    ordering_cost=float(c_order),
    delivery_cost=float(c_delivery), holding_cost_per_unit_day=float(c_hold),
    shortage_cost_per_unit=float(c_short), expiry_cost_per_unit=float(c_expiry),
    shelf_life_days=int(shelf), seed=int(seed),
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Simulation & results", "Input distributions", "Policy comparison", "Optimal policy finder", "Model explanation"])

with tab1:
    df, summary = simulate(cfg)
    st.subheader("Performance overview")
    metrics = [
        ("Total cost", f"{summary['Total cost']:,.2f}"),
        ("Service level", f"{summary['Service level (%)']:.1f}%"),
        ("Orders placed", str(summary["Orders placed"])),
        ("Unmet demand", f"{summary['Unmet demand']:,}"),
    ]
    cols = st.columns(4)
    for col, (label, value) in zip(cols, metrics):
        col.metric(label, value)

    inv_fig = go.Figure()
    inv_fig.add_trace(go.Scatter(x=df["Day"], y=df["On-hand inventory"], name="On-hand stock", line=dict(width=3)))
    inv_fig.add_trace(go.Scatter(x=df["Day"], y=df["On-order inventory"], name="On-order stock", line=dict(dash="dot")))
    inv_fig.add_trace(go.Scatter(x=df["Day"], y=df["Inventory position"], name="Inventory position", line=dict(width=2)))
    inv_fig.add_hline(y=cfg.target_level, line_dash="dash", annotation_text="Target M")
    inv_fig.update_layout(title="Inventory level over time", xaxis_title="Day", yaxis_title="Units", hovermode="x unified")
    st.plotly_chart(inv_fig, use_container_width=True)

    left, right = st.columns(2)
    with left:
        demand_fig = px.bar(df, x="Day", y=["Demand", "Fulfilled"], title="Daily demand vs fulfilled demand", barmode="group")
        st.plotly_chart(demand_fig, use_container_width=True)
    with right:
        cost_data = pd.DataFrame({
            "Cost component": ["Ordering", "Delivery", "Holding", "Shortage", "Expiry"],
            "Cost": [summary["Ordering cost"], summary["Delivery cost"], summary["Holding cost"],
                     summary["Shortage cost"], summary["Expiry cost"]],
        })
        cost_fig = px.pie(cost_data, names="Cost component", values="Cost", title="Total cost breakdown", hole=0.35)
        st.plotly_chart(cost_fig, use_container_width=True)

    st.subheader("System details")
    left, right = st.columns(2)
    with left:
        st.dataframe(pd.DataFrame({"Metric": list(summary.keys()), "Value": list(summary.values())}), use_container_width=True, hide_index=True)
    with right:
        st.dataframe(df, use_container_width=True, height=350)
    st.download_button("Download daily simulation results (CSV)", df.to_csv(index=False).encode("utf-8"),
                       file_name="smartinventory_daily_results.csv", mime="text/csv")



with tab4:
    st.subheader("Optimal variables finder")
    st.write("The current settings in the sidebar are treated as fixed system inputs. The finder changes only M and N, then selects the lowest-cost combination that satisfies the service-level requirement.")


    st.markdown("**Fixed inputs used in the search**")
    fixed_inputs = [
        ("Simulation horizon (days)", cfg.days),
        ("Initial inventory (units)", cfg.initial_stock),
        ("Random seed", cfg.seed),
        ("Demand distribution", cfg.demand_distribution),
        ("Demand mean / fixed value (units/day)", cfg.demand_mean),
        ("Demand standard deviation", cfg.demand_std),
        ("Demand minimum / maximum (units)", f"{cfg.demand_min} / {cfg.demand_max}"),
        ("Demand custom values (units)", fmt(cfg.demand_custom_values)),
        ("Demand custom probabilities", fmt(cfg.demand_custom_probabilities)),
        ("Lead-time distribution", cfg.lead_time_distribution),
        ("Lead-time mean / fixed value (days)", cfg.lead_time_mean),
        ("Lead-time standard deviation (days)", cfg.lead_time_std),
        ("Lead-time minimum / maximum (days)", f"{cfg.lead_time_min} / {cfg.lead_time_max}"),
        ("Lead-time custom values (days)", fmt(cfg.lead_time_custom_values)),
        ("Lead-time custom probabilities", fmt(cfg.lead_time_custom_probabilities)),
        ("Ordering cost per order", cfg.ordering_cost),
        ("Delivery cost per order", cfg.delivery_cost),
        ("Holding cost per unit per day", cfg.holding_cost_per_unit_day),
        ("Shortage cost per unit", cfg.shortage_cost_per_unit),
        ("Expiry cost per unit", cfg.expiry_cost_per_unit),
        ("Shelf life (days)", cfg.shelf_life_days),
    ]
    st.dataframe(pd.DataFrame(fixed_inputs, columns=["Input", "Value"]), hide_index=True, use_container_width=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        m_min = st.number_input("Minimum M", 0, None, max(0, int(target * 0.5)), 5, key="opt_m_min")
        m_max = st.number_input("Maximum M", int(m_min), None, max(int(m_min) + 20, int(target * 2)), 5, key="opt_m_max")
        m_step = st.number_input("M step", 1, None, 10, 1, key="opt_m_step")
    with col2:
        n_min = st.number_input("Minimum N (days)", 1, None, 1, key="opt_n_min")
        n_max = st.number_input("Maximum N (days)", int(n_min), None, min(14, max(int(n_min), 14)), key="opt_n_max")
        n_step = st.number_input("N step", 1, None, 1, key="opt_n_step")
    with col3:
        reps = st.number_input("Replications per candidate", min_value=1, value=20, step=5, key="opt_reps")
        min_service = st.number_input("Minimum service level (%)", 50, None, 95, 1, key="opt_service")
        budget = st.number_input(
            "Maximum average total-cost budget",
            min_value=0.0,
            value=round(float(summary["Total cost"]) * 1.25, 2),
            step=100.0,
            help="Only policies whose average total cost across replications is within this budget can be recommended.",
            key="opt_budget")

    candidate_count = len(range(int(m_min), int(m_max) + 1, int(m_step))) * len(range(int(n_min), int(n_max) + 1, int(n_step)))
    st.caption(f"Search size: {candidate_count:,} M/N policies × {int(reps)} replications = {candidate_count * int(reps):,} simulation runs.")

    if st.button("Find optimal M and N", type="primary", key="run_optimizer"):
        Ms = list(range(int(m_min), int(m_max) + 1, int(m_step)))
        Ns = list(range(int(n_min), int(n_max) + 1, int(n_step)))
        total_runs = len(Ms) * len(Ns) * int(reps)
        progress = st.progress(0, text="Starting inventory policy search...")
        def update_inventory_progress(completed, total):
            progress.progress(completed / total, text=f"Running simulations: {completed:,} / {total:,}")
        result = compare_policies(cfg, Ms, Ns, int(reps), progress_callback=update_inventory_progress)
        progress.progress(1.0, text=f"Inventory policy search complete: {total_runs:,} simulation runs.")
        st.session_state["optimization_results"] = result
        st.session_state["optimization_service_target"] = float(min_service)
        st.session_state["optimization_budget"] = float(budget)

    if "optimization_results" in st.session_state:
        comparison = st.session_state["optimization_results"]
        service_target = st.session_state.get("optimization_service_target", float(min_service))
        budget_limit = st.session_state.get("optimization_budget", float(budget))
        service_eligible = comparison[comparison["Average service level (%)"] >= service_target]
        eligible = service_eligible[service_eligible["Average total cost"] <= budget_limit]
        if len(eligible):
            best = eligible.sort_values("Average total cost").iloc[0]
            st.success(
                f"Best feasible policy: M = {int(best['Target M'])}, N = {int(best['Review interval N'])} days | "
                f"Average total cost = {best['Average total cost']:,.2f} (budget: {budget_limit:,.2f}) | "
                f"Average service level = {best['Average service level (%)']:.2f}%"
            )
        elif len(service_eligible):
            cheapest = service_eligible.sort_values("Average total cost").iloc[0]
            st.warning(
                f"No policy satisfies both constraints. The least-cost policy meeting the service target costs "
                f"{cheapest['Average total cost']:,.2f}, exceeding the budget by "
                f"{max(0.0, cheapest['Average total cost'] - budget_limit):,.2f}. Increase the budget or adjust the search range."
            )
        else:
            st.warning("No tested M/N combination satisfies the service-level requirement. Expand the search range or adjust the fixed system inputs.")
        st.dataframe(comparison, use_container_width=True, hide_index=True)
        heat = comparison.pivot(index="Target M", columns="Review interval N", values="Average total cost")
        fig = px.imshow(heat, aspect="auto", color_continuous_scale="Blues",
                        labels=dict(x="Review interval N (days)", y="Target level M", color="Average cost"),
                        title="Average total cost by M and N")
        st.plotly_chart(fig, use_container_width=True)
        st.download_button("Download optimization results (CSV)", comparison.to_csv(index=False).encode("utf-8"),
                           file_name="smartinventory_optimization_results.csv", mime="text/csv")


with tab2:
    st.subheader("Input distribution validation")
    st.caption("These plots show theoretical probability mass only, calculated using the selected distribution and the simulator's integer rounding and zero-clipping rules.")
    
    demand_profile = distribution_profile(demand_dist, cfg.demand_mean, cfg.demand_std, cfg.demand_min, cfg.demand_max, cfg.demand_custom_values, cfg.demand_custom_probabilities)
    demand_fig = go.Figure()
    demand_fig.add_bar(x=demand_profile["Value"], y=demand_profile["Theoretical probability"], name="Theoretical probability")
    demand_fig.update_layout(title=f"Daily demand — {demand_dist}", xaxis_title="Demand (units)", yaxis_title="Probability", bargap=0.15)
    st.plotly_chart(demand_fig, use_container_width=True)
    st.markdown("**Daily demand distribution table**")
    st.dataframe(demand_profile, hide_index=True, use_container_width=True)
    
    lead_profile = distribution_profile(lead_dist, cfg.lead_time_mean, cfg.lead_time_std, cfg.lead_time_min, cfg.lead_time_max, cfg.lead_time_custom_values, cfg.lead_time_custom_probabilities)
    lead_fig = go.Figure()
    lead_fig.add_bar(x=lead_profile["Value"], y=lead_profile["Theoretical probability"], name="Theoretical probability")
    lead_fig.update_layout(title=f"Supplier lead time — {lead_dist}", xaxis_title="Lead time (days)", yaxis_title="Probability", bargap=0.15)
    st.plotly_chart(lead_fig, use_container_width=True)
    st.markdown("**Supplier lead-time distribution table**")
    st.dataframe(lead_profile, hide_index=True, use_container_width=True)

with tab3:
    st.subheader("Policy comparison")
    st.write("Define two complete policies independently. Each policy includes its initial inventory, M, N, demand model, supplier lead-time model, cost structure, and shelf life. Both policies use matching replication seeds to make the comparison fair.")

    def policy_editor(label, prefix, defaults):
        with st.expander(label, expanded=False):
            left, right = st.columns(2)
            with left:
                p_initial = st.number_input("Initial inventory", 0, None, int(defaults.initial_stock), key=f"{prefix}_initial")
                p_m = st.number_input("Target inventory M", 0, None, int(defaults.target_level), key=f"{prefix}_m")
                p_n = st.number_input("Review interval N (days)", 1, None, int(defaults.review_interval), key=f"{prefix}_n")
                demand_options = ["Fixed", "Normal", "Uniform", "Custom"]
                p_demand_dist = st.selectbox("Demand distribution", demand_options, index=demand_options.index(defaults.demand_distribution), key=f"{prefix}_demand_dist")
                p_demand_values, p_demand_probs = defaults.demand_custom_values, defaults.demand_custom_probabilities
                if p_demand_dist == "Fixed":
                    p_demand_mean = st.number_input("Fixed daily demand", 0, None, int(round(defaults.demand_mean)), 1, key=f"{prefix}_demand_fixed")
                    p_demand_std = defaults.demand_std
                    p_demand_min, p_demand_max = defaults.demand_min, defaults.demand_max
                elif p_demand_dist == "Normal":
                    p_demand_mean = st.number_input("Demand mean", 0.0, None, float(defaults.demand_mean), 0.5, key=f"{prefix}_demand_mean")
                    p_demand_std = st.number_input("Demand standard deviation", 0.0, None, float(defaults.demand_std), 0.5, key=f"{prefix}_demand_std")
                    p_demand_min, p_demand_max = defaults.demand_min, defaults.demand_max
                elif p_demand_dist == "Uniform":
                    p_demand_min = st.number_input("Minimum daily demand", 0, None, int(defaults.demand_min), key=f"{prefix}_demand_min")
                    p_demand_max = st.number_input("Maximum daily demand", int(p_demand_min), None, max(int(p_demand_min), int(defaults.demand_max)), key=f"{prefix}_demand_max")
                    p_demand_mean, p_demand_std = defaults.demand_mean, defaults.demand_std
                else:
                    p_demand_min, p_demand_max = defaults.demand_min, defaults.demand_max
                    p_demand_mean, p_demand_std = defaults.demand_mean, defaults.demand_std
                    dv = st.text_input("Custom demand values", ", ".join(map(str, defaults.demand_custom_values)), key=f"{prefix}_demand_values")
                    dp = st.text_input("Custom demand probabilities", ", ".join(map(str, defaults.demand_custom_probabilities)), key=f"{prefix}_demand_probs")
                    p_demand_values = tuple(int(x.strip()) for x in dv.split(",") if x.strip())
                    p_demand_probs = tuple(float(x.strip()) for x in dp.split(",") if x.strip())
                lead_options = ["Fixed", "Normal", "Uniform", "Custom"]
                p_lead_dist = st.selectbox("Lead-time distribution", lead_options, index=lead_options.index(defaults.lead_time_distribution), key=f"{prefix}_lead_dist")
                p_lead_values, p_lead_probs = defaults.lead_time_custom_values, defaults.lead_time_custom_probabilities
                if p_lead_dist == "Fixed":
                    p_lead_mean = st.number_input("Fixed lead time", 0, None, int(round(defaults.lead_time_mean)), 1, key=f"{prefix}_lead_fixed")
                    p_lead_std = defaults.lead_time_std
                    p_lead_min, p_lead_max = defaults.lead_time_min, defaults.lead_time_max
                elif p_lead_dist == "Normal":
                    p_lead_mean = st.number_input("Lead-time mean", 0.0, None, float(defaults.lead_time_mean), 0.5, key=f"{prefix}_lead_mean")
                    p_lead_std = st.number_input("Lead-time standard deviation", 0.0, None, float(defaults.lead_time_std), 0.5, key=f"{prefix}_lead_std")
                    p_lead_min, p_lead_max = defaults.lead_time_min, defaults.lead_time_max
                elif p_lead_dist == "Uniform":
                    p_lead_min = st.number_input("Minimum lead time", 0, None, int(defaults.lead_time_min), key=f"{prefix}_lead_min")
                    p_lead_max = st.number_input("Maximum lead time", int(p_lead_min), None, max(int(p_lead_min), int(defaults.lead_time_max)), key=f"{prefix}_lead_max")
                    p_lead_mean, p_lead_std = defaults.lead_time_mean, defaults.lead_time_std
                else:
                    p_lead_min, p_lead_max = defaults.lead_time_min, defaults.lead_time_max
                    p_lead_mean, p_lead_std = defaults.lead_time_mean, defaults.lead_time_std
                    lv = st.text_input("Custom lead-time values", ", ".join(map(str, defaults.lead_time_custom_values)), key=f"{prefix}_lead_values")
                    lp = st.text_input("Custom lead-time probabilities", ", ".join(map(str, defaults.lead_time_custom_probabilities)), key=f"{prefix}_lead_probs")
                    p_lead_values = tuple(int(x.strip()) for x in lv.split(",") if x.strip())
                    p_lead_probs = tuple(float(x.strip()) for x in lp.split(",") if x.strip())
            with right:
                p_order = st.number_input("Ordering cost per order", 0.0, None, float(defaults.ordering_cost), 1.0, key=f"{prefix}_order")
                p_delivery = st.number_input("Delivery cost per order", 0.0, None, float(defaults.delivery_cost), 1.0, key=f"{prefix}_delivery")
                p_holding = st.number_input("Holding cost per unit per day", 0.0, None, float(defaults.holding_cost_per_unit_day), 0.05, key=f"{prefix}_holding")
                p_shortage = st.number_input("Shortage cost per unit", 0.0, None, float(defaults.shortage_cost_per_unit), 0.5, key=f"{prefix}_shortage")
                p_expiry = st.number_input("Expiry cost per unit", 0.0, None, float(defaults.expiry_cost_per_unit), 0.5, key=f"{prefix}_expiry")
                p_shelf = st.number_input("Shelf life (0 disables expiry)", 0, None, int(defaults.shelf_life_days), key=f"{prefix}_shelf")
            return Config(
                days=int(days), initial_stock=int(p_initial), target_level=int(p_m), review_interval=int(p_n),
                demand_distribution=p_demand_dist, demand_mean=float(p_demand_mean), demand_std=float(p_demand_std),
                demand_min=int(p_demand_min), demand_max=int(p_demand_max),
                demand_custom_values=tuple(p_demand_values), demand_custom_probabilities=tuple(p_demand_probs),
                lead_time_distribution=p_lead_dist, lead_time_mean=float(p_lead_mean), lead_time_std=float(p_lead_std),
                lead_time_min=int(p_lead_min), lead_time_max=int(p_lead_max),
                lead_time_custom_values=tuple(p_lead_values), lead_time_custom_probabilities=tuple(p_lead_probs),
                ordering_cost=float(p_order), delivery_cost=float(p_delivery), holding_cost_per_unit_day=float(p_holding),
                shortage_cost_per_unit=float(p_shortage), expiry_cost_per_unit=float(p_expiry),
                shelf_life_days=int(p_shelf), seed=int(seed)
            )

    policy_a = policy_editor("Policy A", "A", cfg)
    policy_b_defaults = Config(**{**cfg.__dict__, "target_level": int(cfg.target_level * 1.2), "review_interval": min(60, cfg.review_interval + 1)})
    policy_b = policy_editor("Policy B", "B", policy_b_defaults)
    reps_compare = st.number_input("Replications for each policy", 5, None, 30, 5, key="policy_reps")
    st.caption(f"Total simulations: 2 policies × {int(reps_compare)} replications = {2 * int(reps_compare):,} simulation runs.")

    if st.button("Compare policies", type="primary", key="run_policy_comparison"):
        summaries = {"Policy A": [], "Policy B": []}
        with st.spinner("Running both policies with matched random seeds..."):
            for rep in range(int(reps_compare)):
                for name, policy in (("Policy A", policy_a), ("Policy B", policy_b)):
                    run_cfg = Config(**{**policy.__dict__, "seed": int(seed) + rep})
                    _, run_summary = simulate(run_cfg)
                    summaries[name].append(run_summary)
        rows = []
        input_fields = [
            ("Initial inventory", "initial_stock"), ("Target M", "target_level"),
            ("Review interval N", "review_interval"), ("Demand distribution", "demand_distribution"),
            ("Demand mean", "demand_mean"), ("Demand std", "demand_std"),
            ("Demand minimum", "demand_min"), ("Demand maximum", "demand_max"),
            ("Lead-time distribution", "lead_time_distribution"), ("Lead-time mean", "lead_time_mean"),
            ("Lead-time std", "lead_time_std"), ("Lead-time minimum", "lead_time_min"),
            ("Lead-time maximum", "lead_time_max"), ("Ordering cost", "ordering_cost"),
            ("Delivery cost", "delivery_cost"), ("Holding cost/unit/day", "holding_cost_per_unit_day"),
            ("Shortage cost/unit", "shortage_cost_per_unit"), ("Expiry cost/unit", "expiry_cost_per_unit"),
            ("Shelf life", "shelf_life_days")
        ]
        metric_fields = ["Total cost", "Ordering cost", "Delivery cost", "Holding cost", "Shortage cost",
                         "Expiry cost", "Service level (%)", "Unmet demand", "Orders placed", "Expired units",
                         "Stockout days", "Average ending inventory"]
        for name, policy in (("Policy A", policy_a), ("Policy B", policy_b)):
            row = {"Policy": name}
            for label, field in input_fields:
                row[label] = getattr(policy, field)
            for metric in metric_fields:
                row[f"Average {metric}"] = float(pd.Series([x[metric] for x in summaries[name]]).mean())
            rows.append(row)
        result = pd.DataFrame(rows)
        st.session_state["two_policy_results"] = result
        st.session_state["two_policy_metrics"] = metric_fields

    if "two_policy_results" in st.session_state:
        result = st.session_state["two_policy_results"]
        st.subheader("Configuration inputs and average results")
        st.dataframe(result, use_container_width=True, hide_index=True)
        metrics = st.session_state["two_policy_metrics"]
        comparison_metrics = ["Average Total cost", "Average Service level (%)", "Average Unmet demand",
                              "Average Orders placed", "Average Expired units", "Average Stockout days"]
        plot_data = result[["Policy"] + comparison_metrics].melt(id_vars="Policy", var_name="Metric", value_name="Value")
        fig = px.bar(plot_data, x="Metric", y="Value", color="Policy", barmode="group", title="Policy performance comparison")
        st.plotly_chart(fig, use_container_width=True)
        st.download_button("Download policy comparison (CSV)", result.to_csv(index=False).encode("utf-8"),
                           file_name="smartstock_two_policy_comparison.csv", mime="text/csv")

with tab5:
    st.subheader("Model explanation and equations")
    st.markdown(r"""
### 1. Random input distributions

Let (X) represent daily demand or supplier lead time.

**Normal distribution (rounded, clipped to non-negative integers, and represented by a finite PMF for the profile)**

$$
Z\sim\mathcal N(\mu,\sigma^2),\qquad
X=\max(0,\operatorname{round}(Z))
$$

The theoretical probability of each integer outcome is:

$$
P(X=0)=P(Z<0.5)=\Phi\left(\frac{0.5-\mu}{\sigma}\right)
$$
$$
P(X=k)=\Phi\left(\frac{k+0.5-\mu}{\sigma}\right)
-\Phi\left(\frac{k-0.5-\mu}{\sigma}\right),\quad k\geq1
$$

where $\Phi$ is the standard Normal cumulative distribution function. The sampler rounds and clips each Normal draw to a non-negative integer. The displayed theoretical profile evaluates integer masses from zero through $\lceil\mu+6\sigma\rceil$ and renormalizes this finite range; if $\sigma=0$, the rounded mean is used.

**Discrete Uniform distribution**

For integer bounds $a$ and $b$, inclusive:

$$
X\sim U_{\mathbb Z}(a,b),\qquad
P(X=k)=\frac{1}{b-a+1},\quad k=a,\ldots,b
$$

**Custom discrete distribution**

For entered values $x_1,\ldots,x_m$ and non-negative weights $w_i$:

$$
p_i=\frac{w_i}{\sum_{j=1}^{m}w_j},\qquad
P(X=x_i)=p_i
$$

A value is sampled according to these normalized probabilities. Demand and lead time are both non-negative integers.

### 2. Inventory state equations

Let $I_t$ be on-hand stock after demand fulfillment and let $O_t$ be outstanding orders due in the future.

$$
\text{Inventory position}_t=I_t+O_t
$$

At the start of day $t$, due orders are received and added to on-hand stock. Demand $D_t$ is then fulfilled as much as possible:

$$
F_t=\min(I_t^{\text{available}},D_t)
$$
$$
S_t=D_t-F_t
$$
$$
I_t^{\text{after demand}}=I_t^{\text{available}}-F_t
$$

where $F_t$ is fulfilled demand and $S_t$ is unmet (lost) demand. Inventory batches are consumed FIFO (oldest batch first).

### 3. Periodic-review order-up-to policy

Inventory is reviewed every $N$ days. At a review:

$$
IP_t=I_t+O_t
$$
$$
Q_t=\max(0,M-IP_t)
$$

where $M$ is the target inventory position and $Q_t$ is the order quantity. The order is scheduled to arrive on day:

$$
t_{\text{arrival}}=t+L_t
$$

where $L_t$ is the sampled supplier lead time. A zero-day lead time is received immediately. Orders due beyond the simulation horizon remain outside the observed on-hand stock.

### 4. Shelf life and expiry

When shelf life $H>0$, each remaining batch age increases by one day at the end of the day. Any batch reaching age $H$ expires:

$$
E_t=\sum_b q_{b,t}\,\mathbf 1(a_{b,t}\geq H)
$$

where $q_{b,t}$ and $a_{b,t}$ are the batch quantity and age, and $\mathbf 1(\cdot)$ is the indicator function. Setting $H=0$ disables expiry.

### 5. Cost equations

Daily holding and shortage costs:

$$
C_{h,t}=I_t^{\text{after demand}}\,c_h
\qquad
C_{s,t}=S_t\,c_s
$$

Daily expiry cost:

$$
C_{e,t}=E_t\,c_e
$$

Each positive order incurs ordering and delivery costs:

$$
C_o= n_o c_o,\qquad C_d=n_o c_d
$$

where $n_o$ is the number of orders placed, $c_o$ is ordering cost per order, and $c_d$ is delivery cost per order. Total simulated cost is:

$$
C_{\text{total}}=
n_o(c_o+c_d)+
\sum_{t=1}^{T}(C_{h,t}+C_{s,t}+C_{e,t})
$$

### 6. Performance measures

$$
\text{Service level}=100\times
\frac{\sum_{t=1}^{T}F_t}{\sum_{t=1}^{T}D_t}
$$

If total demand is zero, the simulator reports 100%. Other reported measures:

$$
\text{Unmet demand}=\sum_{t=1}^{T}S_t
$$
$$
\text{Average ending inventory}=\frac{1}{T}\sum_{t=1}^{T}I_t^{\text{end}}
$$
$$
\text{Stockout days}=\sum_{t=1}^{T}\mathbf 1(S_t>0)
$$
$$
\text{Maximum inventory position}=\max_t(IP_t)
$$

### 7. Policy comparison and replication statistics

For each candidate pair $(M,N)$, the model is run for $R$ replications with seeds $s,s+1,\ldots,s+R-1$. For replication cost $C_r$:

$$
\bar C=\frac{1}{R}\sum_{r=1}^{R}C_r
$$
$$
s_C=\sqrt{\frac{1}{R-1}\sum_{r=1}^{R}(C_r-\bar C)^2}
$$

The policy finder ranks candidates by average total cost; the service-level target is applied when selecting an eligible policy.
""")

    st.markdown(r"""
### 8. Implementation-specific state and timing details

The inventory position used by the policy is on-hand inventory plus units in the future-delivery pipeline:
$$IP_t=I_t+P_t,$$
where $I_t$ is on-hand stock and $P_t$ is the sum of outstanding quantities scheduled for later days. On review days (day $t$ divisible by $N$), the order quantity is:
$$Q_t=\max(0,M-IP_t).$$
An order with lead time $L_t=0$ is added to stock immediately after that day's demand, holding/shortage, and expiry calculations. A positive-lead-time order is added to the pipeline only when its arrival day is within the simulated horizon; orders due after the horizon are not received during the run.

Demand fulfillment and lost sales are:
$$F_t=\min(I_t^{avail},D_t),\qquad S_t=D_t-F_t,$$
$$I_t^{after}=I_t^{avail}-F_t.$$
The holding-cost basis is this post-demand, pre-expiry on-hand quantity:
$$C_{h,t}=I_t^{after}c_h.$$
Shortage is lost rather than backlogged:
$$C_{s,t}=S_tc_s.$$

For shelf life $L_s>0$, the age of each remaining batch increases by one at the end of the day. A batch expires when its updated age is at least $L_s$:
$$E_t=\sum_bq_{b,t}\mathbf1(a_{b,t}+1\geq L_s),\qquad C_{e,t}=E_tc_e.$$
Expiry is disabled when $L_s=0$. Inventory is consumed oldest-batch-first (FIFO).

The daily row's ending on-hand and inventory-position values are recorded after any review-day zero-lead-time receipt. Average ending inventory is the arithmetic mean of these recorded daily on-hand balances:
$$\bar I_{end}=\frac1T\sum_{t=1}^TI_t^{recorded}.$$
The maximum inventory position is the maximum recorded on-hand-plus-pipeline value. Service level is a **unit fill rate**, not the fraction of days without stockout:
$$SL(\%)=100\frac{\sum_tF_t}{\sum_tD_t},$$
and is defined as 100% when total demand is zero. Stockout days count days with $S_t>0$.
""")

    st.subheader("Suggested experiments")
    st.markdown("""
1. Compare Normal, Uniform, and custom demand distributions.
2. Increase demand or lead-time variability and observe service level and cost.
3. Change target level M and review interval N.
4. Compare expiry disabled versus a short shelf life.
""")
    st.info("A fixed seed reproduces a run. Policy comparison uses repeated runs with consecutive seeds.")
