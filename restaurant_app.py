import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def fmt(value):
    return ", ".join(map(str, value)) if isinstance(value, (tuple, list)) else str(value)

from restaurant_simulation import (
    RestaurantConfig, simulate_restaurant, compare_restaurant_configurations,
    find_optimal_restaurant_configuration, distribution_profile,
)

st.set_page_config(page_title="SmartRestaurant | Restaurant Simulator", page_icon="", layout="wide")
st.title("SmartRestaurant")
st.caption("Discrete-event full-service restaurant simulator")
st.markdown("Model customer groups, table assignment, waiter service, kitchen preparation, dining, and table turnover. Experiment with staffing and seating capacity to identify service bottlenecks.")

def distribution_controls(label, prefix, defaults):
    choices = ["Normal", "Fixed", "Uniform", "Custom"]
    kind = st.selectbox(label + " distribution", choices, index=choices.index(defaults[0]), key=prefix+"_dist")
    mean, std, low, high, values, probs = defaults[1:]
    if kind == "Fixed":
        mean = st.number_input(label+" fixed duration (min)", 0.1, None, float(mean), 0.5, key=prefix+"_fixed")
    elif kind == "Normal":
        mean = st.number_input(label+" mean (min)", 0.1, None, float(mean), 0.5, key=prefix+"_mean")
        std = st.number_input(label+" standard deviation (min)", 0.0, None, float(std), 0.5, key=prefix+"_std")
    elif kind == "Uniform":
        low = st.number_input(label+" minimum (min)", 0.1, None, float(low), 0.5, key=prefix+"_min")
        high = st.number_input(label+" maximum (min)", float(low), None, max(float(low),float(high)), 0.5, key=prefix+"_max")
    else:
        v = st.text_input(label+" custom values (min)", ", ".join(map(str,values)), key=prefix+"_values")
        p = st.text_input(label+" custom probabilities", ", ".join(map(str,probs)), key=prefix+"_probs")
        try:
            values = tuple(float(x.strip()) for x in v.split(",") if x.strip())
            probs = tuple(float(x.strip()) for x in p.split(",") if x.strip())
        except ValueError:
            st.error(label+": custom values and probabilities must be numeric.")
            st.stop()
    return (kind, float(mean), float(std), float(low), float(high), tuple(values), tuple(probs))

with st.sidebar:
    st.header("Simulation settings")
    seed = st.number_input("Random seed", 0, None, 42, key="restaurant_seed")
    horizon_hours = st.number_input("Restaurant operating period (hours)", 1, None, 8, 1)
    st.header("Restaurant resources")
    small_tables = st.number_input("2-seat tables", 0, None, 4)
    medium_tables = st.number_input("4-seat tables", 0, None, 5)
    large_tables = st.number_input("6-seat tables", 0, None, 2)
    waiters = st.number_input("Number of waiters", 1, None, 3)
    chefs = st.number_input("Number of chefs", 1, None, 3)
    st.header("Staffing costs")
    waiter_cost = st.number_input("Cost per waiter / shift", 0.0, None, 100.0, 5.0, key="restaurant_waiter_cost")
    chef_cost = st.number_input("Cost per chef / shift", 0.0, None, 120.0, 5.0, key="restaurant_chef_cost")
    st.header("Customer arrivals")
    arrivals = distribution_controls("Time between group arrivals", "restaurant_arrival", ("Normal",5.0,1.5,2.0,8.0,(2,4,6,8),(0.1,0.4,0.4,0.1)))
    party_values_text = st.text_input("Possible group sizes", "1, 2, 3, 4, 5, 6")
    party_probs_text = st.text_input("Group-size probabilities", "0.1, 0.15, 0.25, 0.25, 0.15, 0.1")
    try:
        party_values = tuple(int(x.strip()) for x in party_values_text.split(",") if x.strip())
        party_probs = tuple(float(x.strip()) for x in party_probs_text.split(",") if x.strip())
    except ValueError:
        st.error("Group sizes must be integers and probabilities numeric.")
        st.stop()
    st.caption("Group inter-arrival times use the selected probability distribution. Groups are seated at the smallest available table that fits.")
    st.header("Service-time distributions")
    order = distribution_controls("Order taking", "restaurant_order", ("Normal",3.0,0.7,1.0,5.0,(2,3,4,5),(0.2,0.4,0.3,0.1)))
    cook = distribution_controls("Food preparation", "restaurant_cook", ("Normal",12.0,3.0,6.0,18.0,(8,10,12,16),(0.15,0.3,0.4,0.15)))
    serve = distribution_controls("Food serving", "restaurant_serve", ("Normal",2.0,0.5,1.0,4.0,(1,2,3),(0.2,0.6,0.2)))
    dining = distribution_controls("Dining", "restaurant_dining", ("Normal",35.0,8.0,20.0,55.0,(25,35,45,55),(0.15,0.4,0.3,0.15)))
    cleaning = distribution_controls("Table cleaning", "restaurant_clean", ("Normal",4.0,1.0,2.0,6.0,(3,4,5),(0.25,0.5,0.25)))

def make_config(**overrides):
    kind, mean, std, low, high, values, probs = arrivals
    args = dict(horizon=float(horizon_hours * 60), seed=int(seed), arrival_distribution=kind,
        arrival_mean=mean, arrival_std=std, arrival_min=low, arrival_max=high,
        arrival_custom_values=values, arrival_custom_probabilities=probs,
        group_values=party_values, group_probabilities=party_probs,
        tables_2=int(small_tables), tables_4=int(medium_tables), tables_6=int(large_tables),
        waiters=int(waiters), chefs=int(chefs))
    for prefix, spec in (("order",order),("cook",cook),("serve",serve),("dining",dining),("cleaning",cleaning)):
        kind, mean, std, low, high, values, probs = spec
        args.update({prefix+"_distribution":kind, prefix+"_mean":mean, prefix+"_std":std,
            prefix+"_min":low, prefix+"_max":high, prefix+"_custom_values":values,
            prefix+"_custom_probabilities":probs})
    args.update(overrides)
    return RestaurantConfig(**args)

cfg = make_config()
tab1, tab2, tab3, tab4, tab5 = st.tabs(["Simulation & results", "Input distributions", "Policy comparison", "Optimal policy finder", "Model explanation"])

with tab1:
    try:
        event_log, customer_data, table_data, resource_data, queue_data, summary = simulate_restaurant(cfg)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    st.subheader("Performance overview")
    metrics = [("Groups served", f"{summary['Groups completed']:,}"),
        ("Customers served", f"{summary['Customers served']:,}"),
        ("Average table wait", f"{summary['Average table waiting time (min)']:.1f} min"),
        ("Throughput", f"{summary['Throughput (groups/hour)']:.1f} groups/hr")]
    cols = st.columns(4)
    for col,(label,value) in zip(cols,metrics):
        col.metric(label,value)
    st.subheader("Resource utilization")
    left,right = st.columns(2)
    with left:
        fig=px.bar(resource_data,x="Resource",y="Utilization (%)",title="Resource utilization")
        fig.update_yaxes(range=[0,100])
        st.plotly_chart(fig,use_container_width=True)
    with right:
        fig=px.bar(queue_data,x="Queue",y="Time-weighted average length",title="Average queue length")
        st.plotly_chart(fig,use_container_width=True)
    left,right=st.columns(2)
    with left:
        fig=px.bar(table_data,x="Table",y="Utilization (%)",color="Capacity",title="Table utilization by capacity")
        st.plotly_chart(fig,use_container_width=True)
    with right:
        labels=["Groups completed","Groups unable to be seated","Groups still in process"]
        values=[summary["Groups completed"],summary["Groups unable to be seated"],
            max(0,summary["Groups arrived"]-summary["Groups completed"]-summary["Groups unable to be seated"])]
        fig=px.pie(pd.DataFrame({"Outcome":labels,"Groups":values}),names="Outcome",values="Groups",title="Customer-group outcomes",hole=.35)
        st.plotly_chart(fig,use_container_width=True)
    st.subheader("Detailed results")
    st.dataframe(pd.DataFrame({"Metric":list(summary.keys()),"Value":list(summary.values())}),hide_index=True,use_container_width=True)
    st.download_button("Download event log (CSV)",event_log.to_csv(index=False).encode("utf-8"),"smartrestaurant_event_log.csv","text/csv")
    st.download_button("Download customer results (CSV)",customer_data.to_csv(index=False).encode("utf-8"),"smartrestaurant_customer_results.csv","text/csv")
    st.download_button("Download table statistics (CSV)",table_data.to_csv(index=False).encode("utf-8"),"smartrestaurant_table_statistics.csv","text/csv")
    with st.expander("Inspect event log"):
        st.dataframe(event_log,use_container_width=True,height=350)
    with st.expander("Inspect customer-group records"):
        st.dataframe(customer_data,use_container_width=True,height=350)


with tab2:
    st.subheader("Input distribution validation")
    st.caption("The charts display the theoretical input profiles used by the simulation.")

    st.markdown("### Customer group-size distribution")
    st.caption("Possible party sizes and their normalized probabilities. These values determine how many customers arrive together in each group.")
    if len(party_values) != len(party_probs) or not party_values or any(size <= 0 for size in party_values) or any(prob < 0 for prob in party_probs) or sum(party_probs) <= 0:
        st.error("Group sizes must be positive integers with matching non-negative probabilities whose sum is greater than zero.")
    else:
        normalized_party_probs = [prob / sum(party_probs) for prob in party_probs]
        group_profile = pd.DataFrame({
            "Group size (customers)": party_values,
            "Theoretical probability": normalized_party_probs,
        })
        group_fig = px.bar(
            group_profile, x="Group size (customers)", y="Theoretical probability",
            title="Possible customer group sizes",
        )
        group_fig.update_layout(xaxis=dict(dtick=1), yaxis=dict(tickformat=".0%"))
        st.plotly_chart(group_fig, use_container_width=True)
        st.dataframe(group_profile, hide_index=True, use_container_width=True)

    profiles=[("Group inter-arrival",arrivals),( "Order taking",order),("Food preparation",cook),("Food serving",serve),("Dining",dining),("Table cleaning",cleaning)]
    for label,spec in profiles:
        kind,mean,std,low,high,values,probs=spec
        profile=distribution_profile(kind,mean,std,low,high,values,probs)
        fig=px.line(profile,x="Value",y="Theoretical probability",markers=(kind=="Custom"),title=f"{label} — {kind}")
        if kind in ("Uniform","Custom","Fixed"):
            fig=px.bar(profile,x="Value",y="Theoretical probability",title=f"{label} — {kind}")
        st.plotly_chart(fig,use_container_width=True)
        st.dataframe(profile,hide_index=True,use_container_width=True)

with tab3:
    st.subheader("Policy comparison")
    st.write("Define two complete restaurant policies independently. Each policy includes its operating period, seating capacity, staffing, customer group-size model, arrival model, and all service-time distributions. Both policies use matched replication seeds for a fair comparison.")

    def restaurant_policy_editor(label, prefix, defaults):
        with st.expander(label, expanded=False):
            left, right = st.columns(2)
            with left:
                st.markdown("**Operating setup and resources**")
                p_horizon_hours = st.number_input("Operating period (hours)", 1, None, int(defaults.horizon / 60), 1, key=f"{prefix}_horizon")
                p_tables2 = st.number_input("2-seat tables", 0, None, int(defaults.tables_2), key=f"{prefix}_tables2")
                p_tables4 = st.number_input("4-seat tables", 0, None, int(defaults.tables_4), key=f"{prefix}_tables4")
                p_tables6 = st.number_input("6-seat tables", 0, None, int(defaults.tables_6), key=f"{prefix}_tables6")
                p_waiters = st.number_input("Waiters", 1, None, int(defaults.waiters), key=f"{prefix}_waiters")
                p_chefs = st.number_input("Chefs", 1, None, int(defaults.chefs), key=f"{prefix}_chefs")
                st.markdown("**Customer arrivals and group sizes**")
                arrival_defaults = (defaults.arrival_distribution, defaults.arrival_mean, defaults.arrival_std, defaults.arrival_min, defaults.arrival_max, defaults.arrival_custom_values, defaults.arrival_custom_probabilities)
                p_arrival = distribution_controls("Group inter-arrival time", f"{prefix}_arrival", arrival_defaults)
                gv = st.text_input("Possible group sizes", ", ".join(map(str, defaults.group_values)), key=f"{prefix}_group_values")
                gp = st.text_input("Group-size probabilities", ", ".join(map(str, defaults.group_probabilities)), key=f"{prefix}_group_probs")
                try:
                    p_group_values = tuple(int(x.strip()) for x in gv.split(",") if x.strip())
                    p_group_probs = tuple(float(x.strip()) for x in gp.split(",") if x.strip())
                except ValueError:
                    st.error(f"{label}: group sizes must be integers and probabilities numeric.")
                    st.stop()
            with right:
                st.markdown("**Service-time distributions**")
                service_specs = {}
                for field, title in (("order", "Order taking"), ("cook", "Food preparation"), ("serve", "Food serving"), ("dining", "Dining"), ("cleaning", "Table cleaning")):
                    d = {
                        "order": (defaults.order_distribution, defaults.order_mean, defaults.order_std, defaults.order_min, defaults.order_max, defaults.order_custom_values, defaults.order_custom_probabilities),
                        "cook": (defaults.cook_distribution, defaults.cook_mean, defaults.cook_std, defaults.cook_min, defaults.cook_max, defaults.cook_custom_values, defaults.cook_custom_probabilities),
                        "serve": (defaults.serve_distribution, defaults.serve_mean, defaults.serve_std, defaults.serve_min, defaults.serve_max, defaults.serve_custom_values, defaults.serve_custom_probabilities),
                        "dining": (defaults.dining_distribution, defaults.dining_mean, defaults.dining_std, defaults.dining_min, defaults.dining_max, defaults.dining_custom_values, defaults.dining_custom_probabilities),
                        "cleaning": (defaults.cleaning_distribution, defaults.cleaning_mean, defaults.cleaning_std, defaults.cleaning_min, defaults.cleaning_max, defaults.cleaning_custom_values, defaults.cleaning_custom_probabilities),
                    }[field]
                    service_specs[field] = distribution_controls(title, f"{prefix}_{field}", d)
            updates = {
                "horizon": float(p_horizon_hours * 60), "tables_2": int(p_tables2), "tables_4": int(p_tables4),
                "tables_6": int(p_tables6), "waiters": int(p_waiters), "chefs": int(p_chefs),
                "group_values": p_group_values, "group_probabilities": p_group_probs,
                "arrival_distribution": p_arrival[0], "arrival_mean": p_arrival[1], "arrival_std": p_arrival[2],
                "arrival_min": p_arrival[3], "arrival_max": p_arrival[4],
                "arrival_custom_values": p_arrival[5], "arrival_custom_probabilities": p_arrival[6],
            }
            for field, spec in service_specs.items():
                updates.update({
                    f"{field}_distribution": spec[0], f"{field}_mean": spec[1], f"{field}_std": spec[2],
                    f"{field}_min": spec[3], f"{field}_max": spec[4],
                    f"{field}_custom_values": spec[5], f"{field}_custom_probabilities": spec[6],
                })
            return RestaurantConfig(**{**defaults.__dict__, **updates, "seed": int(seed)})

    policy_a = restaurant_policy_editor("Policy A", "restaurant_policy_a", cfg)
    policy_b_defaults = RestaurantConfig(**{
        **cfg.__dict__,
        "tables_2": max(0, cfg.tables_2 + 1),
        "waiters": min(50, cfg.waiters + 1),
        "chefs": min(50, cfg.chefs + 1),
    })
    policy_b = restaurant_policy_editor("Policy B", "restaurant_policy_b", policy_b_defaults)
    reps_compare = st.number_input("Replications for each policy", 5, None, 30, 5, key="restaurant_policy_reps")

    if st.button("Compare policies", type="primary", key="restaurant_compare"):
        try:
            with st.spinner("Running both policies with matched random seeds..."):
                result = compare_restaurant_configurations({"Policy A": policy_a, "Policy B": policy_b}, int(reps_compare))
            st.session_state["restaurant_comparison"] = result
        except ValueError as exc:
            st.error(str(exc))

    if "restaurant_comparison" in st.session_state:
        result = st.session_state["restaurant_comparison"]
        st.subheader("Policy inputs and average results")
        st.dataframe(result, use_container_width=True, hide_index=True)
        comparison_metrics = [
            "Mean Groups completed", "Mean Customers served", "Mean Average table waiting time (min)",
            "Mean Average total time in restaurant (min)", "Mean Table utilization (%)",
            "Mean Waiter utilization (%)", "Mean Chef utilization (%)", "Mean Throughput (groups/hour)",
        ]
        available_metrics = [m for m in comparison_metrics if m in result.columns]
        plot_data = result[["Configuration"] + available_metrics].melt(id_vars="Configuration", var_name="Metric", value_name="Value")
        fig = px.bar(plot_data, x="Metric", y="Value", color="Configuration", barmode="group", title="Policy performance comparison")
        st.plotly_chart(fig, use_container_width=True)
        st.download_button("Download policy comparison (CSV)", result.to_csv(index=False).encode("utf-8"),
                           "smartrestaurant_policy_comparison.csv", "text/csv")

with tab4:
    st.subheader("Optimal resource variables finder")
    st.write("The current restaurant settings are treated as fixed inputs. The finder changes only the number of tables, waiters, and chefs, then selects the lowest-cost combination that meets the service requirements.")

    st.markdown("**Fixed inputs used in the search**")
    fixed_inputs = [
        ("Operating period (hours)", cfg.horizon / 60),
        ("Random seed", cfg.seed),
        ("Cost per waiter / shift", waiter_cost),
        ("Cost per chef / shift", chef_cost),
        ("Group inter-arrival distribution", cfg.arrival_distribution),
        ("Group inter-arrival mean / fixed value (min)", cfg.arrival_mean),
        ("Group inter-arrival standard deviation (min)", cfg.arrival_std),
        ("Group inter-arrival minimum / maximum (min)", f"{cfg.arrival_min:g} / {cfg.arrival_max:g}"),
        ("Group inter-arrival custom values (min)", fmt(cfg.arrival_custom_values)),
        ("Group inter-arrival custom probabilities", fmt(cfg.arrival_custom_probabilities)),
        ("Possible group sizes", fmt(cfg.group_values)),
        ("Group-size probabilities", fmt(cfg.group_probabilities)),
    ]
    for field, label in (("order", "Order taking"), ("cook", "Food preparation"),
                         ("serve", "Food serving"), ("dining", "Dining"),
                         ("cleaning", "Table cleaning")):
        fixed_inputs.extend([
            (f"{label} distribution", getattr(cfg, f"{field}_distribution")),
            (f"{label} mean / fixed value (min)", getattr(cfg, f"{field}_mean")),
            (f"{label} standard deviation (min)", getattr(cfg, f"{field}_std")),
            (f"{label} minimum / maximum (min)", f"{getattr(cfg, f'{field}_min'):g} / {getattr(cfg, f'{field}_max'):g}"),
            (f"{label} custom values (min)", fmt(getattr(cfg, f"{field}_custom_values"))),
            (f"{label} custom probabilities", fmt(getattr(cfg, f"{field}_custom_probabilities"))),
        ])
    st.dataframe(pd.DataFrame(fixed_inputs, columns=["Input", "Value"]), hide_index=True, use_container_width=True)

    st.markdown("**Resource search ranges**")
    table_cols = st.columns(3)
    with table_cols[0]:
        table2_min = st.number_input("Minimum 2-seat tables", 0, None, 2, key="opt_table2_min")
        table2_max = st.number_input("Maximum 2-seat tables", int(table2_min), None, 8, key="opt_table2_max")
        table2_step = st.number_input("2-seat table step", 1, None, 1, key="opt_table2_step")
    with table_cols[1]:
        table4_min = st.number_input("Minimum 4-seat tables", 0, None, 2, key="opt_table4_min")
        table4_max = st.number_input("Maximum 4-seat tables", int(table4_min), None, 10, key="opt_table4_max")
        table4_step = st.number_input("4-seat table step", 1, None, 1, key="opt_table4_step")
    with table_cols[2]:
        table6_min = st.number_input("Minimum 6-seat tables", 0, None, 0, key="opt_table6_min")
        table6_max = st.number_input("Maximum 6-seat tables", int(table6_min), None, 5, key="opt_table6_max")
        table6_step = st.number_input("6-seat table step", 1, None, 1, key="opt_table6_step")

    staff_cols = st.columns(2)
    with staff_cols[0]:
        waiter_min = st.number_input("Minimum waiters", 1, None, 1, key="opt_waiter_min")
        waiter_max = st.number_input("Maximum waiters", int(waiter_min), None, 6, key="opt_waiter_max")
        waiter_step = st.number_input("Waiter step", 1, None, 1, key="opt_waiter_step")
    with staff_cols[1]:
        chef_min = st.number_input("Minimum chefs", 1, None, 1, key="opt_chef_min")
        chef_max = st.number_input("Maximum chefs", int(chef_min), None, 6, key="opt_chef_max")
        chef_step = st.number_input("Chef step", 1, None, 1, key="opt_chef_step")

    st.markdown("**Service requirements and operating costs**")
    target1, target2 = st.columns(2)
    with target1:
        max_wait_target = st.number_input("Maximum average table wait (min)", 0.0, None, 10.0, 0.5, key="opt_max_wait")
        min_throughput_target = st.number_input("Minimum throughput (groups/hour)", 0.0, None, 5.0, 0.5, key="opt_min_throughput")
    with target2:
        opt_reps = st.number_input("Replications per candidate", min_value=1, value=20, step=5, key="opt_reps")

    table2_candidates = list(range(int(table2_min), int(table2_max) + 1, int(table2_step)))
    table4_candidates = list(range(int(table4_min), int(table4_max) + 1, int(table4_step)))
    table6_candidates = list(range(int(table6_min), int(table6_max) + 1, int(table6_step)))
    waiter_candidates = list(range(int(waiter_min), int(waiter_max) + 1, int(waiter_step)))
    chef_candidates = list(range(int(chef_min), int(chef_max) + 1, int(chef_step)))
    combinations = (len(table2_candidates) * len(table4_candidates) *
                    len(table6_candidates) * len(waiter_candidates) * len(chef_candidates))
    st.caption(f"Search size: {combinations:,} resource combinations × {opt_reps} replications = {combinations * opt_reps:,} simulation runs.")

    if st.button("Find optimal resource combination", type="primary", key="restaurant_optimize"):
        progress = st.progress(0, text="Starting restaurant resource search...")
        def update_restaurant_progress(completed, total):
            progress.progress(completed / total, text=f"Evaluating resource combinations: {completed:,} / {total:,}")
        try:
            optimal_result = find_optimal_restaurant_configuration(
                cfg, (table2_candidates, table4_candidates, table6_candidates), waiter_candidates, chef_candidates,
                replications=int(opt_reps),
                waiter_cost=float(waiter_cost), chef_cost=float(chef_cost),
                max_table_wait=float(max_wait_target),
                min_throughput=float(min_throughput_target),
                progress_callback=update_restaurant_progress)
            progress.progress(1.0, text="Restaurant resource search complete.")
                st.session_state["restaurant_optimal_result"] = optimal_result
                st.session_state["restaurant_optimal_targets"] = {
                    "wait": float(max_wait_target),
                    "throughput": float(min_throughput_target)}
            except ValueError as exc:
                st.error(str(exc))

    if "restaurant_optimal_result" in st.session_state:
        optimal_result = st.session_state["restaurant_optimal_result"]
        if "restaurant_optimal_targets" in st.session_state:
            targets = st.session_state["restaurant_optimal_targets"]
            eligible = optimal_result[
                (optimal_result["Mean table wait (min)"] <= targets["wait"]) &
                (optimal_result["Mean throughput (groups/hour)"] >= targets["throughput"])]
        else:
            eligible = optimal_result[optimal_result["Feasible"]]
        if not eligible.empty:
            best = eligible.sort_values(
                ["Operating cost / shift", "Mean table wait (min)"]).iloc[0]
            st.success(
                f"Best feasible combination: {int(best['2-seat tables'])} small, "
                f"{int(best['4-seat tables'])} medium, {int(best['6-seat tables'])} large tables; "
                f"{int(best['Waiters'])} waiters and {int(best['Chefs'])} chefs. "
                f"Estimated operating cost = {best['Operating cost / shift']:,.2f}; "
                f"average table wait = {best['Mean table wait (min)']:.2f} min; "
                f"throughput = {best['Mean throughput (groups/hour)']:.2f} groups/hour.")
        else:
            st.warning("No tested combination satisfies both service requirements. Expand the search ranges or relax the targets.")

        st.dataframe(optimal_result, use_container_width=True, hide_index=True)
        heat_data = optimal_result.copy()
        heat_data["Staffing"] = heat_data.apply(
            lambda row: f"{int(row['Waiters'])}W / {int(row['Chefs'])}C", axis=1)
        heat = heat_data.pivot_table(
            index="Total tables", columns="Staffing",
            values="Operating cost / shift", aggfunc="min")
        fig = px.imshow(
            heat, aspect="auto", color_continuous_scale="Blues",
            labels={"x": "Staffing combination", "y": "Total tables",
                    "color": "Operating cost"},
            title="Operating cost by table count and staffing")
        st.plotly_chart(fig, use_container_width=True)
        st.download_button("Download optimization results (CSV)",
            optimal_result.to_csv(index=False).encode("utf-8"),
            "smartrestaurant_optimal_variables.csv", "text/csv")

with tab5:
    st.subheader("Model explanation and assumptions")
    st.markdown(r"""
### 1. Customer arrival and seating
Customer groups arrive according to a Poisson process. Inter-arrival times are Exponential with mean $1/\lambda$. Each group has a configurable size distribution (1–6 people). The smallest available table that can accommodate the group is assigned. Groups wait in a FIFO table queue when no suitable table is available.

### 2. Service process
A seated group joins the waiter queue for order taking. The order is transferred to the kitchen FIFO queue, where one available chef prepares it. When ready, the group joins the waiter queue for food serving. Waiters are shared resources: they are occupied only while performing an activity, not throughout the meal.

### 3. Dining and table turnover
After food is served, the group occupies its table for a sampled dining duration. When dining ends, table cleaning takes place and the table becomes available only after cleaning is complete.

### 4. Random input models
Group inter-arrival times and order taking, cooking, serving, dining, and cleaning times can use Fixed, Normal (positive-truncated), Uniform, or Custom discrete distributions. Custom probabilities are normalized before sampling.

### 5. Performance measures
The model reports table, waiter, and chef utilization; time-weighted queue lengths; average table and waiter waiting times; throughput; completed groups; groups not seated by the end of the shift; and total time in the restaurant.

### 6. Experimental design
Use repeated replications with different random seeds to compare staffing levels and table layouts. Keep the arrival and service assumptions fixed when testing one resource change at a time.
""")
    st.subheader("Suggested experiments")
    st.markdown("""
1. Increase the arrival rate and identify when the table queue begins to grow.
2. Add waiters while keeping the number of chefs and tables fixed.
3. Add chefs and observe whether the kitchen queue or waiter queue is the bottleneck.
4. Compare more small tables with fewer large tables for different party-size mixes.
5. Compare average waiting time, throughput, and resource utilization as staffing levels change.
""")
    st.info("A fixed random seed reproduces a run. Configuration comparison uses repeated replications.")

