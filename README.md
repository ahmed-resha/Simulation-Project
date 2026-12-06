# SmartStock — Inventory Management Simulator

A Python/Streamlit course project for simulating a stochastic warehouse inventory system.

## Run locally

1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Create a virtual environment (only once):

```bash
python -m venv venv
```

4. Activate the virtual environment:

- Windows:
```bash
venv\Scripts\activate
```

- Linux/Mac:
```bash
source venv/bin/activate
```

5. Install packages:

```bash
pip install -r requirements.txt
```

6. Start the app:

```bash
streamlit run app.py
```

## Files
- `app.py` — Streamlit user interface, charts, controls, and policy comparison.
- `simulation.py` — simulation engine and repeated policy experiments.
- `requirements.txt` — Python dependencies.

## Model summary
- Dynamic, stochastic, daily inventory simulation.
- Poisson customer demand.
- Periodic review every N days.
- Order-up-to target M.
- Random supplier lead time.
- FIFO stock aging and optional expiry.
- Lost-sales shortage model.
- Total cost includes ordering, delivery, holding, shortage, and expiry.

## Assumptions and limitations
- Single-product warehouse.
- Daily time step.
- Lost sales rather than backorders.
- Demand follows a Poisson distribution.
- Lead time is uniformly distributed over the configured range.
- No supplier capacity limit or quantity discount.
- Outstanding orders are included in inventory position to avoid duplicate orders.

## Suggested team work split
1. Simulation logic and random input generation.
2. Cost model and performance measures.
3. Streamlit dashboard and visualization.
4. Experiment design, validation, and report.
5. Integration, testing, and presentation.

## Suggested validation checks
- With zero demand, stock should not decrease except through expiry.
- With zero lead time, an order should be received on the next simulation-day processing cycle after the review.
- With a very high target M, shortages should generally decrease while holding cost may increase.
- Increasing review interval N should reduce review opportunities and may increase stockout risk.
- With shelf life set to zero, expired units and expiry cost should remain zero.
