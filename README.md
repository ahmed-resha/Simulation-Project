# Simulation Project

This repository contains two simulation course applications built with Python and Streamlit.

## 1. SmartFactory — Smart Manufacturing Production Line

A discrete-event simulation of a four-stage manufacturing line:

**Cutting → Drilling → Assembly → Inspection**

### Run SmartFactory
```bash
pip install -r requirements.txt # only needed once
streamlit run factory_app.py
streamlit run inventory_app.py
streamlit run restaurant_app.py
```

### Features
- Event-driven product arrivals and FIFO queues at each station.
- Configurable Fixed, Normal, Uniform, or custom discrete probability distributions for inter-arrival times and each station's processing durations.
- Custom distributions accept comma-separated values and matching probabilities; probabilities are normalized automatically.
- Each station has its own processing mean, distribution type, and parameters (Fixed value, Normal mean and standard deviation, Uniform bounds, or Custom values and probabilities). Normal samples at or below zero are rejected.
- Distribution profile charts and probability tables for both random inputs.
- Independent per-station MTBF and repair-duration distributions: Fixed, positive-truncated Normal, Uniform, or custom discrete values with configurable parameters (Exponential is not available).
- Independent per-station quality models: Fixed, bounded Normal, Uniform, or custom discrete defect-probability distributions (0–100%), with defect checks performed only at final inspection.
- Machine utilization, downtime, failures, average queue lengths, throughput, flow time, WIP, and bottleneck estimates.
- Per-stage machine purchase cost, working cost per busy machine-hour, and repair cost per downtime-hour, with station-level and total cost breakdowns.
- Event-log and station-statistics CSV exports.
- Configurable parallel machine counts (1–50) for each stage.
- A cost-aware machine-allocation finder that enumerates machine-count combinations and recommends the lowest-cost allocation meeting a throughput target; ties are resolved by fewer machines, lower throughput variability, then higher mean throughput.
- Side-by-side comparison of two independently configurable factory setups, using matched random seeds across repeated replications.
- Mean and standard deviation for throughput, completed/scrapped products, flow time, completion rate, and work-in-process.
- Full configuration-input comparison table, selectable performance charts, CSV export, and reproducible random seeds.

### Model assumptions
- A configurable number of parallel machines at each station (1–50) sharing an unlimited FIFO input buffer.
- Inter-arrival intervals are sampled from the selected distribution (Fixed, Normal, Uniform, or custom discrete PMF).
- Processing durations are sampled from the selected distribution (Fixed, Normal, Uniform, or custom discrete PMF).
- Custom values must be positive; custom probabilities must be non-negative and have a positive sum. The simulator normalizes them before sampling.
- MTBF and repair durations use the distribution selected independently for each station; Normal durations are sampled conditionally on being positive.
- Machine purchase cost is counted once per machine as capital expenditure. Working cost is charged per busy machine-hour, and repair cost per downtime-hour; all three are reported per station and summed for the run.
- A failed operation is returned to the front of that station's queue and restarts from the beginning after its machine is repaired.
- Products failing final inspection are scrapped.
- No preventive maintenance or shift calendars. Work unfinished at the horizon remains in work-in-process.

### Configuration comparison
Open the **Configuration comparison** tab to define Configuration A and Configuration B independently. Each setup includes the shift horizon, arrival distribution, each station's processing distribution and parameters, per-station MTBF, repair-duration, and defect-probability distributions and parameters, plus machine purchase, working, and repair cost rates. Run multiple replications to compare average performance and standard deviations with matched random seeds.

### Suggested experiments
1. Compare Normal, Uniform, and custom inter-arrival times while keeping other parameters fixed.
2. Compare Normal, Uniform, and custom processing-time distributions.
3. Use a custom distribution with a high probability of long processing times to study queue growth.
4. Compare Normal, Uniform, and custom distributions for MTBF and repair duration at each station.
5. Change each station's defect-probability distribution and observe good output versus scrap.

### Tests
Run the simulation-engine tests with:
```bash
python -m unittest discover -s tests -v
```

## 2. SmartStock — Inventory Management Simulator

The inventory simulation is available in `inventory_app.py`, with its model in `inventory_simulation.py`. Its navigation follows the same four-section structure as SmartFactory: **Simulation & results**, **Input distributions**, **Configuration comparison**, and **Model explanation**. The optimal M/N finder is included within Simulation & results.

### Run SmartStock
```bash
pip install -r requirements.txt
streamlit run inventory_app.py
```

### Features
- Interactive stochastic inventory simulation.
- Fixed, Normal, Uniform, or custom discrete probability distributions for daily customer demand.
- Fixed, Normal, Uniform, or custom discrete probability distributions for supplier lead time.
- Custom distributions accept comma-separated non-negative integer values and matching probabilities; probabilities are normalized automatically.
- Distribution plots comparing observed simulation frequencies with theoretical probability masses.
- Periodic-review order-up-to policy with target level M and review interval N.
- Repeated policy comparison subject to a service-level target, with matched seeds and full input reporting.
- Optimal M/N finder that searches for the lowest-cost policy meeting the selected service-level target.
- FIFO inventory aging and optional expiry.
- Ordering, delivery, holding, shortage, and expiry costs.
- CSV export of daily results and policy-comparison results.

## Dependencies
See `requirements.txt` for Streamlit, NumPy, pandas, and Plotly.


## 3. SmartRestaurant — Full-Service Restaurant Simulator

A discrete-event simulation of a full-service restaurant with customer groups, differently sized tables, waiters, and kitchen chefs.

### Run SmartRestaurant
```bash
pip install -r requirements.txt
streamlit run restaurant_app.py
```

### Features
- Configurable Fixed, Normal, Uniform, and custom discrete distributions for group inter-arrival times, plus configurable party-size probabilities.
- 2-, 4-, and 6-seat tables; each group is assigned the smallest available table that can accommodate it.
- Separate waiter and chef resource pools with FIFO service queues.
- Full service flow: arrival, seating, order taking, food preparation, serving, dining, cleaning, and table release.
- Fixed, Normal, Uniform, and custom discrete distributions for service durations.
- Table, waiter, and chef utilization; time-weighted queue lengths; average waiting times; throughput; and customer-flow statistics.
- Event log, customer-group records, table statistics, and configuration-comparison CSV exports.
- Repeated configuration comparisons with reproducible random seeds.
- Four-section interface matching the other project applications: **Simulation & results**, **Input distributions**, **Configuration comparison**, and **Model explanation**.

### Model assumptions
- Customer groups arrive during the configured operating horizon using the selected Fixed, Normal, Uniform, or Custom inter-arrival distribution.
- Group sizes are sampled from the configured discrete probability distribution.
- Tables are assigned in FIFO group-arrival order, using the smallest free table with sufficient capacity.
- Waiters are shared resources and are occupied only during order taking, food serving, and table cleaning.
- Chefs are shared resources and are occupied during food preparation.
- A table remains occupied through dining and cleaning; it becomes available only when cleaning is complete.
- The event engine drains customers who arrived before the end of the operating horizon so their service outcomes can be observed. Resource utilization and queue-length statistics are measured against the configured horizon.

### Suggested experiments
1. Increase the arrival rate and identify when table queues begin to grow.
2. Add waiters while keeping tables and chefs fixed.
3. Add chefs and observe whether the kitchen remains the bottleneck.
4. Compare table mixes for different party-size distributions.
5. Compare service performance and throughput against staffing and table operating costs.

The simulation engine is tested with the same command shown in the Tests section above.
