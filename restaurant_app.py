import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from restaurant_simulation import (
    RestaurantConfig, simulate_restaurant, compare_restaurant_configurations,
    find_optimal_restaurant_configuration, distribution_profile,
)

st.set_page_config(page_title="SmartRestaurant | Restaurant Simulator", page_icon="", layout="wide")
st.title("SmartRestaurant")
st.caption("Discrete-event full-service restaurant simulator")
st.markdown("Model customer groups, table assignment, waiter service, kitchen preparation, dining, and table turnover. Experiment with staffing and seating capacity to identify service bottlenecks.")

def distribution_controls(label, prefix, defaults):
    choices = ["Fixed", "Normal", "Uniform", "Custom"]
    kind = st.selectbox(label + " distribution", choices, index=choices.index(defaults[0]), key=prefix+"_dist")
    mean, std, low, high, values, probs = defaults[1:]
    if kind == "Fixed":
        mean = st.number_input(label+" fixed duration (min)", 0.1, 300.0, float(mean), 0.5, key=prefix+"_fixed")
    elif kind == "Normal":
        mean = st.number_input(label+" mean (min)", 0.1, 300.0, float(mean), 0.5, key=prefix+"_mean")
        std = st.number_input(label+" standard deviation (min)", 0.0, 100.0, float(std), 0.5, key=prefix+"_std")
    elif kind == "Uniform":
        low = st.number_input(label+" minimum (min)", 0.1, 300.0, float(low), 0.5, key=prefix+"_min")
        high = st.number_input(label+" maximum (min)", float(low), 600.0, max(float(low),float(high)), 0.5, key=prefix+"_max")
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
    seed = st.number_input("Random seed", 0, 999999, 42, key="restaurant_seed")
    horizon = st.slider("Restaurant operating period (minutes)", 60, 1440, 480, 30)
    st.header("Restaurant resources")
    small_tables = st.number_input("2-seat tables", 0, 50, 4)
    medium_tables = st.number_input("4-seat tables", 0, 50, 5)
    large_tables = st.number_input("6-seat tables", 0, 50, 2)
    waiters = st.number_input("Number of waiters", 1, 50, 3)
    chefs = st.number_input("Number of chefs", 1, 50, 3)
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
    cleaning = distribution_controls("Table cleaning", "restaurant_clean", ("Fixed",4.0,0.0,2.0,6.0,(3,4,5),(0.25,0.5,0.25)))

def make_config(**overrides):
    kind, mean, std, low, high, values, probs = arrivals
    args = dict(horizon=float(horizon), seed=int(seed), arrival_distribution=kind,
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
tab1, tab2, tab3, tab4, tab5 = st.tabs(["Simulation & results", "Input distributions", "Configuration comparison", "Optimal policy finder", "Model explanation"])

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


with tab4:
    st.subheader("Optimal resource variables finder")
    st.write("The current restaurant settings are treated as fixed inputs. The finder changes only the number of tables, waiters, and chefs, then selects the lowest-cost combination that meets the service requirements.")

    st.markdown("**Fixed inputs used in the search**")
    fixed_inputs = {
        "Operating period": f"{cfg.horizon:g} min",
        "Arrival distribution": cfg.arrival_distribution,
        "Group sizes": ", ".join(map(str, cfg.group_values)),
        "Group-size probabilities": ", ".join(f"{p:g}" for p in cfg.group_probabilities),
        "Order / cooking distributions": f"{cfg.order_distribution} / {cfg.cook_distribution}",
        "Serving / dining distributions": f"{cfg.serve_distribution} / {cfg.dining_distribution}",
        "Cleaning distribution": cfg.cleaning_distribution,
    }
    st.dataframe(pd.DataFrame({"Input": list(fixed_inputs.keys()),
                               "Value": list(fixed_inputs.values())}),
                 hide_index=True, use_container_width=True)

    st.markdown("**Resource search ranges**")
    col1, col2, col3 = st.columns(3)
    with col1:
        table_min = st.number_input("Minimum total tables", 1, 100, 6, key="opt_table_min")
        table_max = st.number_input("Maximum total tables", int(table_min), 100, 18, key="opt_table_max")
        table_step = st.number_input("Table step", 1, 25, 2, key="opt_table_step")
    with col2:
        waiter_min = st.number_input("Minimum waiters", 1, 50, 1, key="opt_waiter_min")
        waiter_max = st.number_input("Maximum waiters", int(waiter_min), 50, 6, key="opt_waiter_max")
        waiter_step = st.number_input("Waiter step", 1, 10, 1, key="opt_waiter_step")
    with col3:
        chef_min = st.number_input("Minimum chefs", 1, 50, 1, key="opt_chef_min")
        chef_max = st.number_input("Maximum chefs", int(chef_min), 50, 6, key="opt_chef_max")
        chef_step = st.number_input("Chef step", 1, 10, 1, key="opt_chef_step")

    st.markdown("**Service requirements and operating costs**")
    target1, target2, target3 = st.columns(3)
    with target1:
        max_wait_target = st.number_input("Maximum average table wait (min)", 0.0, 300.0, 10.0, 0.5, key="opt_max_wait")
        min_throughput_target = st.number_input("Minimum throughput (groups/hour)", 0.0, 500.0, 5.0, 0.5, key="opt_min_throughput")
    with target2:
        cost_table = st.number_input("Cost per table / shift", 0.0, 100000.0, 10.0, 1.0, key="opt_cost_table")
        cost_waiter = st.number_input("Cost per waiter / shift", 0.0, 100000.0, 100.0, 5.0, key="opt_cost_waiter")
    with target3:
        cost_chef = st.number_input("Cost per chef / shift", 0.0, 100000.0, 120.0, 5.0, key="opt_cost_chef")
        opt_reps = st.slider("Replications per candidate", 5, 100, 20, 5, key="opt_reps")

    table_candidates = list(range(int(table_min), int(table_max) + 1, int(table_step)))
    waiter_candidates = list(range(int(waiter_min), int(waiter_max) + 1, int(waiter_step)))
    chef_candidates = list(range(int(chef_min), int(chef_max) + 1, int(chef_step)))
    combinations = len(table_candidates) * len(waiter_candidates) * len(chef_candidates)
    st.caption(f"Search size: {combinations:,} resource combinations × {opt_reps} replications = {combinations * opt_reps:,} simulation runs. The table-size mix preserves the proportions in the current sidebar settings.")

    if st.button("Find optimal resource combination", type="primary", key="restaurant_optimize"):
        with st.spinner("Evaluating resource combinations using the fixed inputs above..."):
            try:
                optimal_result = find_optimal_restaurant_configuration(
                    cfg, table_candidates, waiter_candidates, chef_candidates,
                    replications=int(opt_reps), table_cost=float(cost_table),
                    waiter_cost=float(cost_waiter), chef_cost=float(cost_chef),
                    max_table_wait=float(max_wait_target),
                    min_throughput=float(min_throughput_target))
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
    st.subheader("Configuration comparison")
    st.write("Compare two independently configured restaurant layouts and staffing plans. Replications use matched seed offsets for repeatable comparisons.")
    col1,col2=st.columns(2)
    with col1:
        st.markdown("**Configuration A**")
        a_tables=st.number_input("A — total tables",1,100,11)
        a_waiters=st.number_input("A — waiters",1,50,3)
        a_chefs=st.number_input("A — chefs",1,50,3)
        a_arrival=st.number_input("A — mean arrival interval",0.1,120.0,5.0,0.5)
        a_cook=st.number_input("A — mean cooking time",0.1,300.0,12.0,0.5)
    with col2:
        st.markdown("**Configuration B**")
        b_tables=st.number_input("B — total tables",1,100,14)
        b_waiters=st.number_input("B — waiters",1,50,4)
        b_chefs=st.number_input("B — chefs",1,50,4)
        b_arrival=st.number_input("B — mean arrival interval",0.1,120.0,5.0,0.5)
        b_cook=st.number_input("B — mean cooking time",0.1,300.0,12.0,0.5)
    reps=st.slider("Replications per configuration",5,100,30,5,key="restaurant_reps")
    if st.button("Compare configurations",type="primary",key="restaurant_compare"):
        def split_tables(total):
            return (max(0,int(total)//3), max(0,int(total)*2//3), 0)
        ta=split_tables(a_tables); tb=split_tables(b_tables)
        ca=make_config(tables_2=ta[0],tables_4=ta[1],tables_6=ta[2],waiters=int(a_waiters),chefs=int(a_chefs),arrival_mean=float(a_arrival),cook_mean=float(a_cook))
        cb=make_config(tables_2=tb[0],tables_4=tb[1],tables_6=tb[2],waiters=int(b_waiters),chefs=int(b_chefs),arrival_mean=float(b_arrival),cook_mean=float(b_cook))
        with st.spinner("Running matched replications..."):
            result=compare_restaurant_configurations({"Configuration A":ca,"Configuration B":cb},int(reps))
        st.session_state["restaurant_comparison"]=result
    if "restaurant_comparison" in st.session_state:
        result=st.session_state["restaurant_comparison"]
        st.dataframe(result,use_container_width=True,hide_index=True)
        metric=st.selectbox("Performance measure",["Groups completed","Average table waiting time (min)","Average total time in restaurant (min)","Table utilization (%)","Waiter utilization (%)","Chef utilization (%)","Throughput (groups/hour)"],key="restaurant_metric")
        plot=result[["Configuration",f"Mean {metric}",f"Std. dev. {metric}"]].rename(columns={f"Mean {metric}":"Average",f"Std. dev. {metric}":"Standard deviation"})
        fig=px.bar(plot,x="Configuration",y="Average",error_y="Standard deviation",title=f"Configuration comparison — {metric}")
        st.plotly_chart(fig,use_container_width=True)
        st.download_button("Download comparison (CSV)",result.to_csv(index=False).encode("utf-8"),"smartrestaurant_configuration_comparison.csv","text/csv")

with tab4:
    st.subheader("Optimal resource variables finder")
    st.write("The current restaurant settings are treated as fixed inputs. The finder changes only the number of tables, waiters, and chefs, then selects the lowest-cost combination that meets the service requirements.")

    st.markdown("**Fixed inputs used in the search**")
    fixed_inputs = {
        "Operating period": f"{cfg.horizon:g} min",
        "Arrival distribution": cfg.arrival_distribution,
        "Group sizes": ", ".join(map(str, cfg.group_values)),
        "Group-size probabilities": ", ".join(f"{p:g}" for p in cfg.group_probabilities),
        "Order / cooking distributions": f"{cfg.order_distribution} / {cfg.cook_distribution}",
        "Serving / dining distributions": f"{cfg.serve_distribution} / {cfg.dining_distribution}",
        "Cleaning distribution": cfg.cleaning_distribution,
    }
    st.dataframe(pd.DataFrame({"Input": list(fixed_inputs.keys()),
                               "Value": list(fixed_inputs.values())}),
                 hide_index=True, use_container_width=True)

    st.markdown("**Resource search ranges**")
    col1, col2, col3 = st.columns(3)
    with col1:
        table_min = st.number_input("Minimum total tables", 1, 100, 6, key="opt_table_min")
        table_max = st.number_input("Maximum total tables", int(table_min), 100, 18, key="opt_table_max")
        table_step = st.number_input("Table step", 1, 25, 2, key="opt_table_step")
    with col2:
        waiter_min = st.number_input("Minimum waiters", 1, 50, 1, key="opt_waiter_min")
        waiter_max = st.number_input("Maximum waiters", int(waiter_min), 50, 6, key="opt_waiter_max")
        waiter_step = st.number_input("Waiter step", 1, 10, 1, key="opt_waiter_step")
    with col3:
        chef_min = st.number_input("Minimum chefs", 1, 50, 1, key="opt_chef_min")
        chef_max = st.number_input("Maximum chefs", int(chef_min), 50, 6, key="opt_chef_max")
        chef_step = st.number_input("Chef step", 1, 10, 1, key="opt_chef_step")

    st.markdown("**Service requirements and operating costs**")
    target1, target2, target3 = st.columns(3)
    with target1:
        max_wait_target = st.number_input("Maximum average table wait (min)", 0.0, 300.0, 10.0, 0.5, key="opt_max_wait")
        min_throughput_target = st.number_input("Minimum throughput (groups/hour)", 0.0, 500.0, 5.0, 0.5, key="opt_min_throughput")
    with target2:
        cost_table = st.number_input("Cost per table / shift", 0.0, 100000.0, 10.0, 1.0, key="opt_cost_table")
        cost_waiter = st.number_input("Cost per waiter / shift", 0.0, 100000.0, 100.0, 5.0, key="opt_cost_waiter")
    with target3:
        cost_chef = st.number_input("Cost per chef / shift", 0.0, 100000.0, 120.0, 5.0, key="opt_cost_chef")
        opt_reps = st.slider("Replications per candidate", 5, 100, 20, 5, key="opt_reps")

    table_candidates = list(range(int(table_min), int(table_max) + 1, int(table_step)))
    waiter_candidates = list(range(int(waiter_min), int(waiter_max) + 1, int(waiter_step)))
    chef_candidates = list(range(int(chef_min), int(chef_max) + 1, int(chef_step)))
    combinations = len(table_candidates) * len(waiter_candidates) * len(chef_candidates)
    st.caption(f"Search size: {combinations:,} resource combinations × {opt_reps} replications = {combinations * opt_reps:,} simulation runs. The table-size mix preserves the proportions in the current sidebar settings.")

    if st.button("Find optimal resource combination", type="primary", key="restaurant_optimize"):
        with st.spinner("Evaluating resource combinations using the fixed inputs above..."):
            try:
                optimal_result = find_optimal_restaurant_configuration(
                    cfg, table_candidates, waiter_candidates, chef_candidates,
                    replications=int(opt_reps), table_cost=float(cost_table),
                    waiter_cost=float(cost_waiter), chef_cost=float(cost_chef),
                    max_table_wait=float(max_wait_target),
                    min_throughput=float(min_throughput_target))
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

