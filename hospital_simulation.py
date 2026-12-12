from dataclasses import dataclass
from typing import Tuple
import heapq
import numpy as np
import pandas as pd

LEVELS = ("Critical", "Urgent", "Standard")
PRIORITY = {name: i for i, name in enumerate(LEVELS)}

@dataclass
class HospitalConfig:
    hours: float = 12.0
    arrival_distribution: str = "Exponential"
    arrival_mean: float = 8.0
    arrival_std: float = 2.0
    arrival_min: float = 3.0
    arrival_max: float = 15.0
    arrival_values: Tuple[float, ...] = (4., 6., 8., 12.)
    arrival_probabilities: Tuple[float, ...] = (.15, .35, .35, .15)
    critical_probability: float = .10
    urgent_probability: float = .30
    doctors: int = 3
    nurses: int = 4
    triage_mean: float = 5.0
    triage_std: float = 1.5
    treatment_distribution: str = "Normal"
    critical_mean: float = 45.0
    urgent_mean: float = 25.0
    standard_mean: float = 15.0
    treatment_std: float = 5.0
    treatment_min: float = 8.0
    treatment_max: float = 60.0
    treatment_values: Tuple[float, ...] = (10., 15., 25., 40., 55.)
    treatment_probabilities: Tuple[float, ...] = (.1, .2, .35, .25, .1)
    seed: int = 42

def _custom(values, probs, label):
    if not values or len(values) != len(probs) or any(not np.isfinite(v) or v <= 0 for v in values) or any(not np.isfinite(p) or p < 0 for p in probs) or sum(probs) <= 0:
        raise ValueError(f"{label}: provide matching positive values and non-negative probabilities with a positive sum.")

def _sample(rng, kind, mean, std, low, high, values, probs, label):
    kind = kind.lower()
    if kind == "exponential":
        if mean <= 0: raise ValueError(f"{label} mean must be positive.")
        return max(.05, float(rng.exponential(mean)))
    if kind == "normal":
        if std < 0: raise ValueError(f"{label} standard deviation cannot be negative.")
        return max(.05, float(rng.normal(mean, std)))
    if kind == "uniform":
        if low <= 0 or high < low: raise ValueError(f"{label}: invalid Uniform bounds.")
        return float(rng.uniform(low, high))
    if kind == "custom":
        _custom(values, probs, label)
        p = np.asarray(probs, dtype=float); p /= p.sum()
        return float(rng.choice(np.asarray(values, dtype=float), p=p))
    raise ValueError(f"Unsupported {label} distribution: {kind}.")

def _validate(c):
    if c.hours <= 0 or c.doctors < 1 or c.nurses < 1 or min(c.triage_mean,c.critical_mean,c.urgent_mean,c.standard_mean) <= 0 or c.triage_std < 0:
        raise ValueError("Horizon, staffing, and service-time parameters must be valid and positive.")
    if not 0 <= c.critical_probability <= 1 or not 0 <= c.urgent_probability <= 1 or c.critical_probability+c.urgent_probability > 1:
        raise ValueError("Critical and urgent probabilities must be between zero and one and sum to at most one.")
    if c.arrival_distribution.lower()=="custom": _custom(c.arrival_values,c.arrival_probabilities,"Inter-arrival")
    if c.treatment_distribution.lower()=="custom": _custom(c.treatment_values,c.treatment_probabilities,"Treatment")

def simulate_hospital(cfg: HospitalConfig):
    _validate(cfg); rng=np.random.default_rng(cfg.seed)
    events=[]; sequence=0
    def schedule(t, kind, pid):
        nonlocal sequence
        sequence+=1; heapq.heappush(events,(t,sequence,kind,pid))
    patients={}; queue=[]; logs=[]; completed_rows=[]
    doctor_busy=nurse_busy=0; busy_minutes=0.; queue_area=0.; last=0.; max_queue=0
    arrived={x:0 for x in LEVELS}; discharged={x:0 for x in LEVELS}
    next_pid=0
    def dispatch(now):
        nonlocal doctor_busy,nurse_busy,busy_minutes
        while queue and doctor_busy<cfg.doctors and nurse_busy<cfg.nurses:
            queue.sort(key=lambda pid:(PRIORITY[patients[pid]["Triage"]],patients[pid]["Arrival (min)"],pid))
            pid=queue.pop(0); p=patients[pid]
            p["Treatment start (min)"]=now
            p["Treatment wait (min)"]=now-p["Triage end (min)"]
            mean={"Critical":cfg.critical_mean,"Urgent":cfg.urgent_mean,"Standard":cfg.standard_mean}[p["Triage"]]
            duration=_sample(rng,cfg.treatment_distribution,mean,cfg.treatment_std,cfg.treatment_min,cfg.treatment_max,cfg.treatment_values,cfg.treatment_probabilities,"Treatment")
            p["Treatment duration (min)"]=duration
            doctor_busy+=1; nurse_busy+=1; busy_minutes+=min(duration,max(0.0,cfg.hours*60-now))
            schedule(now+duration,"discharge",pid)
            logs.append({"Time (min)":now,"Event":"Treatment started","Patient":pid,"Triage":p["Triage"],"Queue length":len(queue)})
    t=_sample(rng,cfg.arrival_distribution,cfg.arrival_mean,cfg.arrival_std,cfg.arrival_min,cfg.arrival_max,cfg.arrival_values,cfg.arrival_probabilities,"Inter-arrival")
    if t<=cfg.hours: schedule(t,"arrival",0)
    while events:
        now,_,kind,pid=heapq.heappop(events)
        if now>cfg.hours: break
        queue_area+=len(queue)*(now-last); last=now
        if kind=="arrival":
            next_pid+=1; pid=next_pid; u=rng.random()
            triage="Critical" if u<cfg.critical_probability else ("Urgent" if u<cfg.critical_probability+cfg.urgent_probability else "Standard")
            patients[pid]={"Patient":pid,"Triage":triage,"Arrival (min)":now}
            arrived[triage]+=1
            triage_duration=max(.05,float(rng.normal(cfg.triage_mean,cfg.triage_std)))
            schedule(now+triage_duration,"triage_done",pid)
            logs.append({"Time (min)":now,"Event":"Patient arrived","Patient":pid,"Triage":triage,"Queue length":len(queue)})
            nxt=now+_sample(rng,cfg.arrival_distribution,cfg.arrival_mean,cfg.arrival_std,cfg.arrival_min,cfg.arrival_max,cfg.arrival_values,cfg.arrival_probabilities,"Inter-arrival")
            if nxt<=cfg.hours: schedule(nxt,"arrival",0)
        elif kind=="triage_done":
            patients[pid]["Triage end (min)"]=now; queue.append(pid); max_queue=max(max_queue,len(queue))
            logs.append({"Time (min)":now,"Event":"Triage completed","Patient":pid,"Triage":patients[pid]["Triage"],"Queue length":len(queue)})
            dispatch(now)
        else:
            p=patients[pid]; doctor_busy-=1; nurse_busy-=1; discharged[p["Triage"]]+=1
            p["Discharge (min)"]=now
            p["Total time in ED (min)"]=now-p["Arrival (min)"]
            completed_rows.append(p.copy())
            logs.append({"Time (min)":now,"Event":"Patient discharged","Patient":pid,"Triage":p["Triage"],"Queue length":len(queue)})
            dispatch(now)
    queue_area+=len(queue)*(cfg.hours-last)
    df=pd.DataFrame(completed_rows)
    arrived_n=len(patients); done=len(df)
    avg=lambda col: float(df[col].mean()) if done else 0.
    summary={"Patients arrived":arrived_n,"Patients discharged":done,"Patients remaining":arrived_n-done,
      "Average treatment waiting time (min)":avg("Treatment wait (min)"),
      "Average total time in ED (min)":avg("Total time in ED (min)"),
      "Average queue length":queue_area/cfg.hours,"Maximum treatment queue":max_queue,
      "Doctor utilization (%)":min(100.,busy_minutes/(cfg.doctors*cfg.hours*60)*100),
      "Nurse utilization (%)":min(100.,busy_minutes/(cfg.nurses*cfg.hours*60)*100),
      "Critical arrivals":arrived["Critical"],"Urgent arrivals":arrived["Urgent"],"Standard arrivals":arrived["Standard"],
      "Critical discharged":discharged["Critical"],"Urgent discharged":discharged["Urgent"],"Standard discharged":discharged["Standard"]}
    return df,pd.DataFrame(logs),summary

def compare_hospital_configs(a,b,replications=30):
    metrics=["Patients discharged","Average treatment waiting time (min)","Average total time in ED (min)","Average queue length","Doctor utilization (%)","Nurse utilization (%)","Patients remaining"]
    rows=[]
    for label,base in (("Configuration A",a),("Configuration B",b)):
        vals={m:[] for m in metrics}
        for r in range(replications):
            _,_,s=simulate_hospital(HospitalConfig(**{**base.__dict__,"seed":base.seed+r}))
            for m in metrics: vals[m].append(s[m])
        row={"Configuration":label}
        for m,v in vals.items(): row["Mean "+m]=float(np.mean(v)); row["SD "+m]=float(np.std(v,ddof=1)) if len(v)>1 else 0.
        rows.append(row)
    return pd.DataFrame(rows)

def distribution_profile(kind,mean,std,low,high,values=(),probabilities=()):
    kind=kind.lower()
    if kind=="exponential":
        if mean<=0: raise ValueError("Mean must be positive.")
        x=np.linspace(0,mean*5,150); return pd.DataFrame({"Value":x,"Density":np.exp(-x/mean)/mean})
    if kind=="normal":
        if std<0: raise ValueError("Standard deviation cannot be negative.")
        x=np.linspace(max(0,mean-4*std),mean+4*std,150); y=np.zeros_like(x) if std==0 else np.exp(-.5*((x-mean)/std)**2)/(std*np.sqrt(2*np.pi))
        return pd.DataFrame({"Value":x,"Density":y})
    if kind=="uniform":
        if low<=0 or high<low: raise ValueError("Invalid Uniform bounds.")
        x=np.linspace(low,high,100); y=np.full_like(x,1/(high-low)) if high>low else np.ones_like(x)
        return pd.DataFrame({"Value":x,"Density":y})
    _custom(values,probabilities,"Custom distribution"); p=np.asarray(probabilities,dtype=float); p/=p.sum()
    return pd.DataFrame({"Value":values,"Probability":p})
