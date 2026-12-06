import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from simulation import Config, simulate, compare_policies

st.set_page_config(page_title="SmartStock | Inventory Simulator", page_icon="📦", layout="wide")
st.title("📦 SmartStock")
st.caption("Stochastic inventory and warehouse management simulator")
st.markdown("Explore how probability distributions for customer demand and supplier lead time affect service level and inventory cost.")

with st.sidebar:
    st.header("Simulation settings")
    days = st.slider("Simulation horizon (days)", 30, 365, 180, 15)
    initial_stock = st.number_input("Initial inventory (units)", 0, 10000, 100, 10)
    target = st.number_input("Target inventory level M", 1, 20000, 120, 5)
    review = st.slider("Review interval N (days)", 1, 30, 7)

    st.header("Customer demand distribution")
    demand_dist = st.selectbox("Demand distribution", ["Poisson", "Normal", "Uniform", "Triangular", "Exponential"])
    demand_mean = 10.0
    demand_std = 3.0
    demand_min, demand_max, demand_mode = 0, 20, 10
    if demand_dist in ["Poisson", "Exponential"]:
        demand_mean = st.number_input("Demand mean / rate (units per day)", 0.0, 1000.0, 10.0, 0.5)
    elif demand_dist == "Normal":
        demand_mean = st.number_input("Demand mean (units per day)", 0.0, 1000.0, 10.0, 0.5)
        demand_std = st.number_input("Demand standard deviation", 0.0, 500.0, 3.0, 0.5)
        st.caption("Normal samples are rounded to whole units and clipped at zero.")
    else:
        demand_min = st.number_input("Minimum daily demand", 0, 10000, 2)
        demand_max = st.number_input("Maximum daily demand", int(demand_min), 10000, max(20, int(demand_min)))
        if demand_dist == "Triangular":
            demand_mode = st.number_input("Most likely daily demand (mode)", int(demand_min), int(demand_max), min(10, int(demand_max)))

    st.header("Supplier lead-time distribution")
    lead_dist = st.selectbox("Lead-time distribution", ["Constant", "Uniform", "Normal", "Triangular"])
    lead_mean = 3.0
    lead_std = 1.0
    lead_min, lead_max, lead_mode = 2, 4, 3
    if lead_dist in ["Constant", "Normal"]:
        lead_mean = st.number_input("Lead-time mean (days)", 0.0, 365.0, 3.0, 0.5)
        if lead_dist == "Normal":
            lead_std = st.number_input("Lead-time standard deviation (days)", 0.0, 100.0, 1.0, 0.5)
            st.caption("Normal samples are rounded to whole days and clipped at zero.")
    else:
        lead_min = st.number_input("Minimum lead time (days)", 0, 365, 2)
        lead_max = st.number_input("Maximum lead time (days)", int(lead_min), 365, max(4, int(lead_min)))
        if lead_dist == "Triangular":
            lead_mode = st.number_input("Most likely lead time (days)", int(lead_min), int(lead_max), min(3, int(lead_max)))

    st.header("Cost and shelf-life parameters")
    c_order = st.number_input("Ordering cost per order", 0.0, 100000.0, 40.0, 5.0)
    c_delivery = st.number_input("Delivery cost per order", 0.0, 100000.0, 15.0, 5.0)
    c_hold = st.number_input("Holding cost / unit / day", 0.0, 1000.0, 0.15, 0.05, format="%.2f")
    c_short = st.number_input("Shortage cost / unit", 0.0, 10000.0, 8.0, 1.0)
    c_expiry = st.number_input("Expiry cost / unit", 0.0, 10000.0, 2.0, 0.5)
    shelf = st.number_input("Shelf life (days; 0 disables expiry)", 0, 365, 60, 5)
    seed = st.number_input("Random seed", 0, 999999, 42)

cfg = Config(
    days=int(days), initial_stock=int(initial_stock), target_level=int(target),
    review_interval=int(review), demand_distribution=demand_dist,
    demand_mean=float(demand_mean), demand_std=float(demand_std),
    demand_min=int(demand_min), demand_max=int(demand_max), demand_mode=int(demand_mode),
    lead_time_distribution=lead_dist, lead_time_mean=float(lead_mean),
    lead_time_std=float(lead_std), lead_time_min=int(lead_min),
    lead_time_max=int(lead_max), lead_time_mode=int(lead_mode),
    ordering_cost=float(c_order), delivery_cost=float(c_delivery),
    holding_cost_per_unit_day=float(c_hold), shortage_cost_per_unit=float(c_short),
    expiry_cost_per_unit=float(c_expiry), shelf_life_days=int(shelf), seed=int(seed),
)

tab1, tab2, tab3 = st.tabs(["📊 Simulation", "🔍 Policy optimization", "📘 Model explanation"])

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
        demand_fig = px.histogram(df, x="Demand", nbins=25, title=f"Simulated daily demand — {demand_dist} distribution")
        st.plotly_chart(demand_fig, use_container_width=True)
    with right:
        lead_samples = df["Sampled lead time (days)"].dropna()
        if not lead_samples.empty:
            lead_fig = px.histogram(lead_samples, x="Sampled lead time (days)", nbins=15,
                                    title=f"Sampled supplier lead times — {lead_dist} distribution")
            st.plotly_chart(lead_fig, use_container_width=True)
        else:
            st.info("No replenishment orders were placed, so no lead-time samples were generated.")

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

    st.subheader("Detailed performance")
    left, right = st.columns(2)
    with left:
        st.dataframe(pd.DataFrame({"Metric": list(summary.keys()), "Value": list(summary.values())}), use_container_width=True, hide_index=True)
    with right:
        st.dataframe(df, use_container_width=True, height=350)
    st.download_button("⬇️ Download daily simulation results (CSV)", df.to_csv(index=False).encode("utf-8"),
                       file_name="smartstock_daily_results.csv", mime="text/csv")

with tab2:
    st.subheader("Find a lower-cost inventory policy")
    st.write("Compare target levels M and review intervals N. Each policy is simulated repeatedly with independent random seeds.")
    col1, col2, col3 = st.columns(3)
    with col1:
        m_min = st.number_input("Minimum M", 20, 5000, max(20, int(target * 0.6)), 10)
        m_max = st.number_input("Maximum M", int(m_min), 10000, max(int(m_min) + 10, int(target * 1.6)), 10)
        m_step = st.number_input("M step", 1, 1000, 20, 1)
    with col2:
        n_min = st.number_input("Minimum N (days)", 1, 30, 1)
        n_max = st.number_input("Maximum N (days)", int(n_min), 60, 14)
        n_step = st.number_input("N step", 1, 30, 1)
    with col3:
        reps = st.slider("Replications per policy", 5, 100, 20, 5)
        min_service = st.slider("Minimum acceptable service level (%)", 50, 100, 95, 1)

    if st.button("▶ Run policy comparison", type="primary"):
        Ms = list(range(int(m_min), int(m_max) + 1, int(m_step)))
        Ns = list(range(int(n_min), int(n_max) + 1, int(n_step)))
        with st.spinner("Running policy experiments..."):
            st.session_state["comparison"] = compare_policies(cfg, Ms, Ns, int(reps))

    if "comparison" in st.session_state:
        comparison = st.session_state["comparison"]
        eligible = comparison[comparison["Average service level (%)"] >= min_service]
        if len(eligible):
            best = eligible.iloc[0]
            st.success(f"Lowest-cost policy meeting the service-level target: M={int(best['Target M'])}, N={int(best['Review interval N'])}, average cost={best['Average total cost']:,.2f}")
        else:
            st.warning("No tested policy meets the selected service-level target. Expand M or reduce N.")
        st.dataframe(comparison, use_container_width=True, hide_index=True)
        heat = comparison.pivot(index="Target M", columns="Review interval N", values="Average total cost")
        fig = px.imshow(heat, aspect="auto", color_continuous_scale="Blues",
                        labels=dict(x="Review interval N (days)", y="Target level M", color="Average cost"),
                        title="Average total cost by inventory policy")
        st.plotly_chart(fig, use_container_width=True)
        st.download_button("⬇️ Download policy comparison (CSV)", comparison.to_csv(index=False).encode("utf-8"),
                           file_name="smartstock_policy_comparison.csv", mime="text/csv")

with tab3:
    st.subheader("Conceptual model")
    st.markdown("""
**System:** A warehouse sells one product over a finite planning horizon.

**Random input distributions**
- **Daily demand:** select Poisson (rate λ), Normal (mean μ and standard deviation σ), discrete Uniform (minimum and maximum), Triangular (minimum, mode, maximum), or Exponential (mean/scale).
- **Supplier lead time:** select Constant, discrete Uniform, Normal, or Triangular. Lead times are rounded to whole days and clipped at zero.
- Normal demand and lead-time samples are rounded to integers; negative values are clipped to zero.

**State variables**
- On-hand inventory: physical stock currently available.
- On-order inventory: stock ordered but not yet received.
- Inventory position: on-hand + on-order stock.

**Periodic-review policy**
Every N days, calculate the order quantity to raise inventory position toward M:

`Q_i = max(0, M - inventory_position)`

Unmet demand is counted as lost sales. Orders arrive after the sampled lead time.

**Cost model**
Total cost = ordering + delivery + holding + shortage + expiry costs.

**Performance measures**
Service level = fulfilled demand / total demand × 100, plus stockout days, expired units, order count, average inventory, and total cost.
""")
    st.subheader("Suggested experiments")
    st.markdown("""
1. Compare Poisson and Normal demand using similar means; compare shortages and service levels.
2. Compare Uniform and Triangular lead time with the same range.
3. Increase demand variability while keeping its mean fixed.
4. Increase lead-time variability and observe the effect on inventory cost and service level.
5. Compare expiry disabled versus a short shelf life.
""")
    st.info("Use a fixed seed to reproduce one run. Policy comparison uses multiple replications with different seeds.")
