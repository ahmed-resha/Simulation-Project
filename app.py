import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from simulation import Config, simulate, compare_policies

st.set_page_config(page_title="SmartStock | Inventory Simulator", page_icon="📦", layout="wide")
st.title("📦 SmartStock")
st.caption("Stochastic inventory and warehouse management simulator")
st.markdown("Explore how demand uncertainty, supplier lead time, review frequency, and target stock affect service level and total inventory cost.")

with st.sidebar:
    st.header("Simulation settings")
    days = st.slider("Simulation horizon (days)", 30, 365, 180, 15)
    initial_stock = st.number_input("Initial inventory (units)", 0, 10000, 100, 10)
    mean_demand = st.slider("Mean daily demand (units)", 1.0, 100.0, 10.0, 1.0)
    target = st.number_input("Target inventory level M", 1, 20000, 120, 5)
    review = st.slider("Review interval N (days)", 1, 30, 7)
    lead = st.slider("Average supplier lead time (days)", 0, 30, 3)
    lead_var = st.slider("Lead-time variation (+/- days)", 0, 10, 1)
    buffer = st.number_input("Buffer stock (reference value)", 0, 5000, 20, 5)
    st.caption("Buffer stock is displayed as a planning parameter; the order-up-to policy uses M as its target.")
    st.subheader("Cost parameters")
    c_order = st.number_input("Ordering cost per order", 0.0, 100000.0, 40.0, 5.0)
    c_delivery = st.number_input("Delivery cost per order", 0.0, 100000.0, 15.0, 5.0)
    c_hold = st.number_input("Holding cost / unit / day", 0.0, 1000.0, 0.15, 0.05, format="%.2f")
    c_short = st.number_input("Shortage cost / unit", 0.0, 10000.0, 8.0, 1.0)
    c_expiry = st.number_input("Expiry cost / unit", 0.0, 10000.0, 2.0, 0.5)
    shelf = st.number_input("Shelf life (days; 0 disables expiry)", 0, 365, 60, 5)
    seed = st.number_input("Random seed", 0, 999999, 42)

cfg = Config(days=int(days), initial_stock=int(initial_stock), target_level=int(target),
             review_interval=int(review), mean_daily_demand=float(mean_demand),
             lead_time_days=int(lead), lead_time_variation=int(lead_var),
             buffer_stock=int(buffer), ordering_cost=float(c_order),
             delivery_cost=float(c_delivery), holding_cost_per_unit_day=float(c_hold),
             shortage_cost_per_unit=float(c_short), expiry_cost_per_unit=float(c_expiry),
             shelf_life_days=int(shelf), seed=int(seed))

tab1, tab2, tab3 = st.tabs(["📊 Simulation", "🔍 Policy optimization", "📘 Model explanation"])

with tab1:
    df, s = simulate(cfg)
    st.subheader("Performance overview")
    metrics = [
        ("Total cost", f"{s['Total cost']:,.2f}"),
        ("Service level", f"{s['Service level (%)']:.1f}%"),
        ("Orders placed", f"{s['Orders placed']}"),
        ("Unmet demand", f"{s['Unmet demand']:,}"),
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

    c1, c2 = st.columns(2)
    with c1:
        demand_fig = px.bar(df, x="Day", y=["Demand", "Fulfilled"], title="Daily demand vs fulfilled demand", barmode="group")
        st.plotly_chart(demand_fig, use_container_width=True)
    with c2:
        cost_data = pd.DataFrame({"Cost component": ["Ordering", "Delivery", "Holding", "Shortage", "Expiry"],
                                  "Cost": [s["Ordering cost"], s["Delivery cost"], s["Holding cost"], s["Shortage cost"], s["Expiry cost"]]})
        cost_fig = px.pie(cost_data, names="Cost component", values="Cost", title="Total cost breakdown", hole=0.35)
        st.plotly_chart(cost_fig, use_container_width=True)

    st.subheader("Detailed performance")
    left, right = st.columns(2)
    with left:
        st.dataframe(pd.DataFrame({"Metric": list(s.keys()), "Value": list(s.values())}), use_container_width=True, hide_index=True)
    with right:
        st.dataframe(df, use_container_width=True, height=350)
    st.download_button("⬇️ Download daily simulation results (CSV)", df.to_csv(index=False).encode("utf-8"),
                       file_name="smartstock_daily_results.csv", mime="text/csv")

with tab2:
    st.subheader("Find a lower-cost inventory policy")
    st.write("Compare multiple target levels (M) and review intervals (N). Each policy is simulated repeatedly with different random seeds.")
    col1, col2, col3 = st.columns(3)
    with col1:
        m_min = st.number_input("Minimum M", 20, 5000, max(20, int(target * 0.6)), 10)
        m_max = st.number_input("Maximum M", int(m_min), 10000, max(int(m_min)+10, int(target * 1.6)), 10)
        m_step = st.number_input("M step", 1, 1000, 20, 1)
    with col2:
        n_min = st.number_input("Minimum N (days)", 1, 30, 1)
        n_max = st.number_input("Maximum N (days)", int(n_min), 60, 14)
        n_step = st.number_input("N step", 1, 30, 1)
    with col3:
        reps = st.slider("Replications per policy", 5, 100, 20, 5)
        min_service = st.slider("Minimum acceptable service level (%)", 50, 100, 95, 1)

    if st.button("▶ Run policy comparison", type="primary"):
        Ms = list(range(int(m_min), int(m_max)+1, int(m_step)))
        Ns = list(range(int(n_min), int(n_max)+1, int(n_step)))
        with st.spinner("Running policy experiments..."):
            comparison = compare_policies(cfg, Ms, Ns, int(reps))
        st.session_state["comparison"] = comparison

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
        fig = px.imshow(heat, aspect="auto", color_continuous_scale="Blues", labels=dict(x="Review interval N (days)", y="Target level M", color="Average cost"), title="Average total cost by inventory policy")
        st.plotly_chart(fig, use_container_width=True)
        st.download_button("⬇️ Download policy comparison (CSV)", comparison.to_csv(index=False).encode("utf-8"),
                           file_name="smartstock_policy_comparison.csv", mime="text/csv")

with tab3:
    st.subheader("Conceptual model")
    st.markdown("""
**System:** A warehouse sells one product over a finite planning horizon.

**State variables**
- On-hand inventory: physical stock currently available.
- On-order inventory: stock ordered but not yet received.
- Inventory position: on-hand + on-order stock.

**Random input**
- Daily customer demand is sampled from a Poisson distribution with the selected mean.
- Supplier lead time varies uniformly around the selected average.

**Periodic-review policy**
- Every N days, calculate the order quantity to raise inventory position toward M:

  `Q_i = max(0, M - inventory_position)`

- Orders arrive after the sampled lead time.
- Demand that cannot be fulfilled is counted as lost sales.

**Cost model**
- Total cost = ordering + delivery + holding + shortage + expiry costs.

**Performance measures**
- Service level = fulfilled demand / total demand × 100.
- Stockout days, expired units, number of orders, average inventory, and total cost.

**Important modeling assumption:** The lecture introduces M as the target inventory level and N as the review interval. This implementation includes outstanding orders in inventory position to prevent duplicate orders while a shipment is in transit. This is an explicit implementation refinement.
""")
    st.subheader("Suggested experiments")
    st.markdown("""
1. Keep M fixed and increase N. Observe the trade-off between ordering frequency and inventory-related costs.
2. Keep N fixed and increase M. Observe the effect on shortages, holding cost, and expiry.
3. Increase demand while keeping the policy unchanged. Measure the reduction in service level.
4. Increase lead-time variability. Measure how much additional buffer/target stock is needed.
5. Disable expiry, then enable a short shelf life. Compare total cost and expired units.
""")
    st.info("Use the same random seed when demonstrating one policy repeatedly. Use multiple replications when comparing policies.")
