import streamlit as st
import pandas as pd
import plotly.express as px
from hospital_simulation import HospitalConfig, simulate_hospital, compare_hospital_configs, distribution_profile

st.set_page_config(page_title="SmartER | Emergency Department Simulator", page_icon="🏥", layout="wide")
st.title("SmartER")
st.caption("Discrete-event hospital emergency department simulator")
st.markdown("Model patient arrivals, triage priorities, shared clinical resources, treatment queues, and discharge. Compare staffing and operating policies with reproducible stochastic experiments.")

def config_editor(prefix, base):
    with st.expander("Configuration " + prefix, expanded=(prefix == "A")):
        left,right=st.columns(2)
        with left:
            hours=st.number_input("Simulation horizon (hours)",1.,48.,float(base.hours),1.,key=prefix+"_hours")
            doctors=st.number_input("Number of doctors",1,30,int(base.doctors),key=prefix+"_doctors")
            nurses=st.number_input("Number of nurses",1,40,int(base.nurses),key=prefix+"_nurses")
            critical=st.slider("Critical patient probability",0.,1.,float(base.critical_probability),.05,key=prefix+"_critical")
            urgent=st.slider("Urgent patient probability",0.,1.-critical,float(base.urgent_probability),.05,key=prefix+"_urgent")
            triage_mean=st.number_input("Mean triage duration (min)",.1,60.,float(base.triage_mean),.5,key=prefix+"_triage")
            triage_std=st.number_input("Triage standard deviation (min)",0.,30.,float(base.triage_std),.5,key=prefix+"_triage_sd")
        with right:
            arrival_kind=st.selectbox("Patient inter-arrival distribution",["Exponential","Normal","Uniform","Custom"],index=["Exponential","Normal","Uniform","Custom"].index(base.arrival_distribution),key=prefix+"_arrival_kind")
            arrival_mean=st.number_input("Inter-arrival mean (min)",.1,240.,float(base.arrival_mean),.5,key=prefix+"_arrival_mean")
            arrival_std=st.number_input("Inter-arrival standard deviation",0.,120.,float(base.arrival_std),.5,key=prefix+"_arrival_std")
            arrival_min=st.number_input("Inter-arrival minimum",.1,240.,float(base.arrival_min),.5,key=prefix+"_arrival_min")
            arrival_max=st.number_input("Inter-arrival maximum",float(arrival_min),480.,max(float(arrival_min),float(base.arrival_max)),.5,key=prefix+"_arrival_max")
            av=st.text_input("Custom inter-arrival values",", ".join(map(str,base.arrival_values)),key=prefix+"_arrival_values")
            ap=st.text_input("Custom inter-arrival probabilities",", ".join(map(str,base.arrival_probabilities)),key=prefix+"_arrival_probs")
        st.markdown("**Treatment duration model**")
        treatment_kind=st.selectbox("Treatment distribution",["Normal","Uniform","Custom"],index=["Normal","Uniform","Custom"].index(base.treatment_distribution),key=prefix+"_treatment_kind")
        a,b,c=st.columns(3)
        with a: critical_mean=st.number_input("Critical treatment mean (min)",.1,300.,float(base.critical_mean),1.,key=prefix+"_critical_mean")
        with b: urgent_mean=st.number_input("Urgent treatment mean (min)",.1,300.,float(base.urgent_mean),1.,key=prefix+"_urgent_mean")
        with c: standard_mean=st.number_input("Standard treatment mean (min)",.1,300.,float(base.standard_mean),1.,key=prefix+"_standard_mean")
        treatment_std=st.number_input("Treatment standard deviation (min)",0.,120.,float(base.treatment_std),.5,key=prefix+"_treatment_std")
        a,b=st.columns(2)
        with a: treatment_min=st.number_input("Uniform treatment minimum (min)",.1,300.,float(base.treatment_min),1.,key=prefix+"_treatment_min")
        with b: treatment_max=st.number_input("Uniform treatment maximum (min)",float(treatment_min),600.,max(float(treatment_min),float(base.treatment_max)),1.,key=prefix+"_treatment_max")
        tv=st.text_input("Custom treatment values (min)",", ".join(map(str,base.treatment_values)),key=prefix+"_treatment_values")
        tp=st.text_input("Custom treatment probabilities",", ".join(map(str,base.treatment_probabilities)),key=prefix+"_treatment_probs")
        try:
            av=tuple(float(x.strip()) for x in av.split(",") if x.strip()); ap=tuple(float(x.strip()) for x in ap.split(",") if x.strip())
            tv=tuple(float(x.strip()) for x in tv.split(",") if x.strip()); tp=tuple(float(x.strip()) for x in tp.split(",") if x.strip())
        except ValueError:
            st.error("Custom values and probabilities must be numeric."); st.stop()
        return HospitalConfig(hours=float(hours),arrival_distribution=arrival_kind,arrival_mean=float(arrival_mean),arrival_std=float(arrival_std),arrival_min=float(arrival_min),arrival_max=float(arrival_max),arrival_values=av,arrival_probabilities=ap,critical_probability=float(critical),urgent_probability=float(urgent),doctors=int(doctors),nurses=int(nurses),triage_mean=float(triage_mean),triage_std=float(triage_std),treatment_distribution=treatment_kind,critical_mean=float(critical_mean),urgent_mean=float(urgent_mean),standard_mean=float(standard_mean),treatment_std=float(treatment_std),treatment_min=float(treatment_min),treatment_max=float(treatment_max),treatment_values=tv,treatment_probabilities=tp,seed=int(seed))

with st.sidebar:
    st.header("Simulation settings")
    seed=st.number_input("Random seed",0,999999,42)
    st.caption("Configure staffing, arrivals, triage, and treatment in Configuration A.")
base=HospitalConfig(seed=int(seed))
cfg=config_editor("A",base)
tabs=st.tabs(["Simulation & results","Input distributions","Configuration comparison","Model explanation"])
with tabs[0]:
    try: patients,events,summary=simulate_hospital(cfg)
    except ValueError as exc: st.error(str(exc)); st.stop()
    st.subheader("Performance overview")
    metrics=[("Patients arrived",summary["Patients arrived"]),("Patients discharged",summary["Patients discharged"]),("Average treatment wait",f'{summary["Average treatment waiting time (min)"]:.1f} min'),("Doctor utilization",f'{summary["Doctor utilization (%)"]:.1f}%')]
    cols=st.columns(4)
    for col,(label,value) in zip(cols,metrics): col.metric(label,value)
    left,right=st.columns(2)
    with left:
        if not patients.empty: st.plotly_chart(px.histogram(patients,x="Treatment wait (min)",color="Triage",nbins=25,title="Treatment waiting-time distribution"),use_container_width=True)
        else: st.info("No patients were discharged within this simulation horizon.")
    with right:
        triage=pd.DataFrame({"Triage":["Critical","Urgent","Standard"],"Arrived":[summary["Critical arrivals"],summary["Urgent arrivals"],summary["Standard arrivals"]],"Discharged":[summary["Critical discharged"],summary["Urgent discharged"],summary["Standard discharged"]]})
        st.plotly_chart(px.bar(triage,x="Triage",y=["Arrived","Discharged"],barmode="group",title="Patients by triage category"),use_container_width=True)
    st.subheader("System performance")
    st.dataframe(pd.DataFrame({"Metric":list(summary.keys()),"Value":list(summary.values())}),use_container_width=True,hide_index=True)
    st.subheader("Patient-level results")
    st.dataframe(patients,use_container_width=True,height=300)
    st.download_button("Download patient results (CSV)",patients.to_csv(index=False).encode("utf-8"),"smarter_patient_results.csv","text/csv")
    st.subheader("Event log")
    st.dataframe(events,use_container_width=True,height=250)
    st.download_button("Download event log (CSV)",events.to_csv(index=False).encode("utf-8"),"smarter_event_log.csv","text/csv")
with tabs[1]:
    st.subheader("Input distribution profiles")
    for label,kind,mean,std,low,high,values,probs in [
        ("Patient inter-arrival time",cfg.arrival_distribution,cfg.arrival_mean,cfg.arrival_std,cfg.arrival_min,cfg.arrival_max,cfg.arrival_values,cfg.arrival_probabilities),
        ("Treatment duration (Urgent baseline)",cfg.treatment_distribution,cfg.urgent_mean,cfg.treatment_std,cfg.treatment_min,cfg.treatment_max,cfg.treatment_values,cfg.treatment_probabilities)]:
        try:
            profile=distribution_profile(kind,mean,std,low,high,values,probs)
            fig=px.bar(profile,x="Value",y="Probability",title=label) if "Probability" in profile else px.line(profile,x="Value",y="Density",title=label)
            st.plotly_chart(fig,use_container_width=True); st.dataframe(profile,use_container_width=True,hide_index=True)
        except ValueError as exc: st.warning(str(exc))
    st.info("Triage category is sampled categorically: Critical = pC, Urgent = pU, Standard = 1 − pC − pU.")
with tabs[2]:
    st.subheader("Configuration comparison")
    st.write("Compare independently configured staffing and operating policies using matched random seeds.")
    cfg_b_defaults=HospitalConfig(**{**cfg.__dict__,"doctors":cfg.doctors+1,"nurses":cfg.nurses+1})
    cfg_b=config_editor("B",cfg_b_defaults)
    reps=st.slider("Replications per configuration",5,100,30,5,key="comparison_reps")
    if st.button("Compare configurations",type="primary"):
        with st.spinner("Running matched-seed replications..."):
            result=compare_hospital_configs(cfg,cfg_b,int(reps))
        st.session_state["hospital_comparison"]=result
    if "hospital_comparison" in st.session_state:
        result=st.session_state["hospital_comparison"]
        st.dataframe(result,use_container_width=True,hide_index=True)
        metric=st.selectbox("Metric to visualize",["Mean Patients discharged","Mean Average treatment waiting time (min)","Mean Average total time in ED (min)","Mean Average queue length","Mean Doctor utilization (%)","Mean Nurse utilization (%)"])
        st.plotly_chart(px.bar(result,x="Configuration",y=metric,color="Configuration",title=metric),use_container_width=True)
        st.download_button("Download comparison (CSV)",result.to_csv(index=False).encode("utf-8"),"smarter_configuration_comparison.csv","text/csv")
with tabs[3]:
    st.subheader("Model explanation and equations")
    st.markdown(r"""
### 1. Discrete-event flow
Patient arrival → triage → priority queue → treatment (doctor + nurse) → discharge.

### 2. Random inputs
Inter-arrival time uses Exponential, Normal, Uniform, or custom discrete distributions. Triage category is categorical:
$$P(C)=p_C,\quad P(U)=p_U,\quad P(S)=1-p_C-p_U.$$
Treatment duration depends on triage category and is sampled from the selected distribution.

### 3. Priority and shared resources
Patients are served non-preemptively in Critical, Urgent, Standard order. Treatment starts only when both one doctor and one nurse are available. A patient already receiving treatment is not interrupted.

### 4. Performance measures
$$W_q=\frac{1}{N_d}\sum_{i=1}^{N_d}(t_{i,start}-t_{i,triage})$$
$$L_q=\frac{1}{T}\int_0^T Q(t)\,dt$$
$$U_D=100\frac{\text{doctor busy minutes}}{D\,T},\quad U_N=100\frac{\text{nurse busy minutes}}{N\,T}.$$

Patients not discharged by the simulation horizon are counted as remaining.
""")
    st.subheader("Suggested experiments")
    st.markdown("1. Increase arrival intensity and observe waiting-time and queue growth.\n2. Compare doctor staffing while holding nurse staffing constant.\n3. Change critical and urgent proportions.\n4. Increase treatment-time variability.\n5. Compare staffing configurations over repeated runs.")
    st.info("A fixed seed reproduces the same run. Configuration comparison uses consecutive matched seeds.")
