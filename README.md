# SmartStock — Inventory Management Simulator

A Python/Streamlit course project for simulating a stochastic warehouse inventory system.

## Run locally

1. Install Python 3.10 or newer.
2. Create and activate a virtual environment (optional but recommended).
3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Start the app:

```bash
streamlit run app.py
```

## Features

- Interactive stochastic inventory simulation.
- Configurable probability distributions for daily customer demand.
- Configurable probability distributions for supplier lead time.
- Inventory and demand visualizations, including histograms of generated random inputs.
- Periodic-review order-up-to policy with target level M and review interval N.
- Repeated policy comparison and lowest-cost policy selection subject to a service-level target.
- FIFO inventory aging and optional expiry.
- Ordering, delivery, holding, shortage, and expiry costs.
- CSV export of daily results and policy-comparison results.

## Random input distributions

### Daily demand

| Distribution | Parameters | Sampling behavior |
|---|---|---|
| Poisson | Mean/rate λ | Nonnegative integer demand |
| Normal | Mean μ, standard deviation σ | Rounded to an integer and clipped at zero |
| Uniform | Minimum, maximum | Discrete uniform integer demand, inclusive |
| Triangular | Minimum, mode, maximum | Triangular sample rounded to an integer and clipped at zero |
| Exponential | Mean/scale | Sample rounded to an integer and clipped at zero |

### Supplier lead time

| Distribution | Parameters | Sampling behavior |
|---|---|---|
| Constant | Mean days | Same lead time for every order |
| Uniform | Minimum, maximum | Discrete uniform integer days, inclusive |
| Normal | Mean, standard deviation | Rounded to integer days and clipped at zero |
| Triangular | Minimum, mode, maximum | Sample rounded to integer days and clipped at zero |

All lead times are nonnegative. Demand is nonnegative. For Normal and Triangular distributions, values are rounded to whole units/days as appropriate.

## Inventory model

- Single-product warehouse and daily time steps.
- Daily demand is generated from the selected demand distribution.
- Supplier lead time is sampled independently for each replenishment order.
- Periodic review every N days.
- Order-up-to target M.
- Inventory position includes on-hand stock and outstanding orders to avoid duplicate ordering.
- Lost-sales model: unmet demand is not backordered.
- FIFO stock aging and optional expiry.
- Total cost = ordering + delivery + holding + shortage + expiry costs.

## Suggested validation experiments

1. Compare demand distributions with the same approximate mean.
2. Compare lead-time distributions with the same range or mean.
3. Increase demand standard deviation while keeping mean fixed.
4. Increase lead-time variability and measure service-level changes.
5. Disable expiry, then enable a short shelf life.
6. Increase M or reduce N and observe the trade-off between service level and cost.

## Dependencies

See `requirements.txt` for Streamlit, NumPy, pandas, and Plotly.
