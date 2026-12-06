# SmartStock — Inventory Management Simulator

A Python/Streamlit course project for simulating a stochastic warehouse inventory system.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Features
- Interactive stochastic inventory simulation.
- Normal or Uniform probability distributions for daily customer demand.
- Normal or Uniform probability distributions for supplier lead time.
- Distribution plots comparing observed simulation frequencies with theoretical probability masses.
- Periodic-review order-up-to policy with target level M and review interval N.
- Repeated policy comparison subject to a service-level target.
- FIFO inventory aging and optional expiry.
- Ordering, delivery, holding, shortage, and expiry costs.
- CSV export of daily results and policy-comparison results.

## Random input distributions

Only Normal and Uniform distributions are available for both random inputs.

### Daily demand
| Distribution | Parameters | Sampling behavior |
|---|---|---|
| Normal | Mean μ, standard deviation σ | Rounded to a whole unit; negative values clipped to zero |
| Uniform | Minimum, maximum | Discrete uniform integer demand, inclusive of both limits |

### Supplier lead time
| Distribution | Parameters | Sampling behavior |
|---|---|---|
| Normal | Mean μ, standard deviation σ | Rounded to whole days; negative values clipped to zero |
| Uniform | Minimum, maximum | Discrete uniform integer number of days, inclusive of both limits |

## Inventory model
- Single-product warehouse and daily time steps.
- Demand and lead time are sampled independently from their selected distributions.
- Periodic review every N days; order-up-to target M.
- Inventory position includes on-hand stock and outstanding orders to avoid duplicate ordering.
- Lost-sales model: unmet demand is not backordered.
- FIFO stock aging and optional expiry.
- Total cost = ordering + delivery + holding + shortage + expiry costs.

## Suggested validation experiments
1. Compare Normal and Uniform demand with similar average values.
2. Compare Normal and Uniform lead time with similar means.
3. Increase Normal demand standard deviation while keeping its mean fixed.
4. Widen Uniform demand or lead-time ranges and observe service-level changes.
5. Disable expiry, then enable a short shelf life.
6. Increase M or reduce N and observe the service-level/cost trade-off.

## Dependencies
See `requirements.txt` for Streamlit, NumPy, pandas, and Plotly.


## Distribution plots

Plots use integer-valued probability masses rather than automatic continuous histogram bins. The theoretical probabilities match the simulator's transformation: Normal draws are rounded to integers and clipped at zero; Uniform draws are discrete integers with inclusive endpoints. Observed frequencies come from the current simulation run and may differ from theoretical probabilities, especially for short runs.
