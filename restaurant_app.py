import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from restaurant_simulation import (
    RestaurantConfig, simulate_restaurant, compare_restaurant_configurations,
    distribution_profile,
)

st.set_page_config(page_title="SmartRestaurant | Restaurant Simulator", page_icon="", layout="wide")
st.title("SmartRestaurant")
st.caption("Discrete-event full-service restaurant simulator")
st.markdown("Model customer groups, table assignment, waiter service, kitchen preparation, dining, and table turnover. Experiment with staffing and seating capacity to identify service bottlenecks.")

def distribution_controls(label, prefix, defaults, allow_exponential=False, allow_fixed=False):
    choices = (["Fixed"] if allow_fixed else []) + ["Normal", "Uniform", "Custom"] + (["Exponential"] if allow_exponential else [])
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
    elif kind == "Exponential":
        mean = st.number_input(label+" mean (min)", 0.1, 300.0, float(mean), 0.5, key=prefix+"_mean")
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
    arrival_mean = st.number_input("Mean time between group arrivals (min)", 0.1, 120.0, 5.0, 0.5)
    party_values_text = st.text_input("Possible group sizes", "1, 2, 3, 4, 5, 6")
    party_probs_text = st.text_input("Group-size probabilities", "0.1, 0.15, 0.25, 0.25, 0.15, 0.1")
    try:
        party_values = tuple(int(x.strip()) for x in party_values_text.split(",") if x.strip())
        party_probs = tuple(float(x.strip()) for x in party_probs_text.split(",") if x.strip())
    except ValueError:
        st.error("Group sizes must be integers and probabilities numeric.")
        st.stop()
    st.caption("Arrivals follow an Exponential inter-arrival model (Poisson process). Groups are seated at the smallest available table that fits.")
    st.header("Service-time distributions")
    order = distribution_controls("Order taking", "restaurant_order", ("Normal",3.0,0.7,1.0,5.0,(2,3,4,5),(0.2,0.4,0.3,0.1)))
    cook = distribution_controls("Food preparation", "restaurant_cook", ("Normal",12.0,3.0,6.0,18.0,(8,10,12,16),(0.15,0.3,0.4,0.15)))
    serve = distribution_controls("Food serving", "restaurant_serve", ("Normal",2.0,0.5,1.0,4.0,(1,2,3),(0.2,0.6,0.2)))
    dining = distribution_controls("Dining", "restaurant_dining", ("Normal",35.0,8.0,20.0,55.0,(25,35,45,55),(0.15,0.4,0.3,0.15)))
    cleaning = distribution_controls("Table cleaning", "restaurant_clean", ("Fixed",4.0,0.0,2.0,6.0,(3,4,5),(0.25,0.5,0.25)), allow_fixed=True)
    st.header("Operating costs")
    waiter_cost = st.number_input("Waiter cost per hour", 0.0, 10000.0, 12.0, 1.0)
    chef_cost = st.number_input("Chef cost per hour", 0.0, 10000.0, 15.0, 1.0)
    table_cost = st.number_input("Table cost per hour", 0.0, 10000.0, 1.0, 0.5)

def make_config(**overrides):
    args = dict(horizon=float(horizon), seed=int(seed), arrival_mean=float(arrival_mean),
        group_values=party_values, group_probabilities=party_probs,
        tables_2=int(small_tables), tables_4=int(medium_tables), tables_6=int(large_tables),
        waiters=int(waiters), chefs=int(chefs),
        waiter_hourly_cost=float(waiter_cost), chef_hourly_cost=float(chef_cost), table_hourly_cost=float(table_cost))
    for prefix, spec in (("order",order),("cook",cook),("serve",serve),("dining",dining),("cleaning",cleaning)):
        kind, mean, std, low, high, values, probs = spec
        args.update({prefix+"_distribution":kind, prefix+"_mean":mean, prefix+"_std":std,
            prefix+"_min":low, prefix+"_max":high, prefix+"_custom_values":values,
            prefix+"_custom_probabilities":probs})
    args.update(overrides)
    return RestaurantConfig(**args)

cfg = make_config()
tab1, tab2, tab3, tab4 = st.tabs(["Simulation & results", "Input distributions", "Configuration comparison", "Model explanation"])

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
    profiles=[("Order taking",order),("Food preparation",cook),("Food serving",serve),("Dining",dining),("Table cleaning",cleaning)]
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
    st.subheader("Model explanation and assumptions")
    st.markdown(r"""
### 1. Customer arrival and seating
Customer groups arrive according to a Poisson process. Inter-arrival times are Exponential with mean $1/\lambda$. Each group has a configurable size distribution (1–6 people). The smallest available table that can accommodate the group is assigned. Groups wait in a FIFO table queue when no suitable table is available.

### 2. Service process
A seated group joins the waiter queue for order taking. The order is transferred to the kitchen FIFO queue, where one available chef prepares it. When ready, the group joins the waiter queue for food serving. Waiters are shared resources: they are occupied only while performing an activity, not throughout the meal.

### 3. Dining and table turnover
After food is served, the group occupies its table for a sampled dining duration. When dining ends, table cleaning takes place and the table becomes available only after cleaning is complete.

### 4. Random input models
Order taking, cooking, serving, dining, and cleaning times can use Fixed, Normal (positive-truncated), Uniform, or Custom discrete distributions. Custom probabilities are normalized before sampling. Arrival intervals use an Exponential distribution.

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
5. Compare average waiting time and throughput against staffing cost.
""")
    st.info("A fixed random seed reproduces a run. Configuration comparison uses repeated replications.")

