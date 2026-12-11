# Simulation Project

This repository contains two simulation course applications built with Python and Streamlit.

## 1. FactoryFlow — Smart Manufacturing Production Line

A discrete-event simulation of a four-stage manufacturing line:

**Cutting → Drilling → Assembly → Inspection**

### Run FactoryFlow
```bash
pip install -r requirements.txt
streamlit run manufacturing_app.py
```

### Features
- Event-driven product arrivals and FIFO queues at each station.
- Stochastic processing times with configurable means and variability.
- Machine breakdowns, repair times, and interrupted-operation restart.
- Final inspection with configurable defect/scrap probability.
- Machine utilization, downtime, failures, average queue lengths, throughput, flow time, WIP, and bottleneck estimates.
- Event-log and station-statistics CSV exports.
- Replicated scenario comparison: baseline, lower arrival pressure, improved reliability, and faster drilling.
- Reproducible random seeds.

### Model assumptions
- One machine per station and unlimited intermediate buffers.
- Exponential inter-arrival times (Poisson arrivals).
- Positive Normal processing durations, controlled by a coefficient of variation.
- Exponential time-to-failure and repair durations.
- A failed operation restarts from the beginning after repair; no partial progress is retained.
- Products failing final inspection are scrapped.
- No preventive maintenance or shift calendars. Work unfinished at the horizon remains in work-in-process.

### Suggested experiments
1. Reduce the mean inter-arrival time to increase production pressure and observe queue growth.
2. Increase drilling time to create a bottleneck, then reduce it and compare throughput.
3. Increase MTBF or reduce repair time to measure the impact of reliability improvements.
4. Increase processing-time variability while keeping means fixed.
5. Change the defect probability and observe good output versus scrap.

### Tests
Run the simulation-engine tests with:
```bash
python -m unittest discover -s tests -v
```

## 2. SmartStock — Inventory Management Simulator

The original inventory simulation remains available in `app.py`.

### Run SmartStock
```bash
pip install -r requirements.txt
streamlit run app.py
```

### Features
- Interactive stochastic inventory simulation.
- Normal or Uniform probability distributions for daily customer demand.
- Normal or Uniform probability distributions for supplier lead time.
- Distribution plots comparing observed simulation frequencies with theoretical probability masses.
- Periodic-review order-up-to policy with target level M and review interval N.
- Repeated policy comparison subject to a service-level target.
- FIFO inventory aging and optional expiry.
- Ordering, delivery, holding, shortage, and expiry costs.
- CSV export of daily results and policy-comparison results.

## Dependencies
See `requirements.txt` for Streamlit, NumPy, pandas, and Plotly.
