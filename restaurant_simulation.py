from dataclasses import dataclass
from collections import deque
import heapq
from typing import Dict, Tuple
import numpy as np
import pandas as pd


@dataclass
class RestaurantConfig:
    horizon: float = 480.0
    seed: int = 42
    arrival_distribution: str = "Normal"
    arrival_mean: float = 5.0
    arrival_std: float = 1.5
    arrival_min: float = 2.0
    arrival_max: float = 8.0
    arrival_custom_values: Tuple[float, ...] = (2.0, 4.0, 6.0, 8.0)
    arrival_custom_probabilities: Tuple[float, ...] = (0.1, 0.4, 0.4, 0.1)
    delivery_arrival_distribution: str = "Normal"
    delivery_arrival_mean: float = 8.0
    delivery_arrival_std: float = 2.0
    delivery_arrival_min: float = 3.0
    delivery_arrival_max: float = 13.0
    delivery_arrival_custom_values: Tuple[float, ...] = (4.0, 8.0, 12.0)
    delivery_arrival_custom_probabilities: Tuple[float, ...] = (0.25, 0.5, 0.25)
    tables: int = 11
    waiters: int = 3
    chefs: int = 3
    delivery_staff: int = 2
    order_distribution: str = "Normal"
    order_mean: float = 3.0
    order_std: float = 0.7
    order_min: float = 1.0
    order_max: float = 5.0
    order_custom_values: Tuple[float, ...] = (2.0, 3.0, 4.0, 5.0)
    order_custom_probabilities: Tuple[float, ...] = (0.2, 0.4, 0.3, 0.1)
    cook_distribution: str = "Normal"
    cook_mean: float = 12.0
    cook_std: float = 3.0
    cook_min: float = 6.0
    cook_max: float = 18.0
    cook_custom_values: Tuple[float, ...] = (8.0, 10.0, 12.0, 16.0)
    cook_custom_probabilities: Tuple[float, ...] = (0.15, 0.3, 0.4, 0.15)
    serve_distribution: str = "Normal"
    serve_mean: float = 2.0
    serve_std: float = 0.5
    serve_min: float = 1.0
    serve_max: float = 4.0
    serve_custom_values: Tuple[float, ...] = (1.0, 2.0, 3.0)
    serve_custom_probabilities: Tuple[float, ...] = (0.2, 0.6, 0.2)
    dining_distribution: str = "Normal"
    dining_mean: float = 35.0
    dining_std: float = 8.0
    dining_min: float = 20.0
    dining_max: float = 55.0
    dining_custom_values: Tuple[float, ...] = (25.0, 35.0, 45.0, 55.0)
    dining_custom_probabilities: Tuple[float, ...] = (0.15, 0.4, 0.3, 0.15)
    cleaning_distribution: str = "Normal"
    cleaning_mean: float = 4.0
    cleaning_std: float = 1.0
    cleaning_min: float = 2.0
    cleaning_max: float = 6.0
    cleaning_custom_values: Tuple[float, ...] = (3.0, 4.0, 5.0)
    cleaning_custom_probabilities: Tuple[float, ...] = (0.25, 0.5, 0.25)
    delivery_distribution: str = "Normal"
    delivery_mean: float = 20.0
    delivery_std: float = 5.0
    delivery_min: float = 10.0
    delivery_max: float = 30.0
    delivery_custom_values: Tuple[float, ...] = (15.0, 20.0, 25.0)
    delivery_custom_probabilities: Tuple[float, ...] = (0.25, 0.5, 0.25)


def _validate_weights(values, probabilities, label):
    if not values or len(values) != len(probabilities):
        raise ValueError(f"{label}: values and probabilities must have the same non-zero length.")
    if any(not np.isfinite(v) or v <= 0 for v in values):
        raise ValueError(f"{label}: durations and intervals must be positive.")
    if any(not np.isfinite(p) or p < 0 for p in probabilities) or sum(probabilities) <= 0:
        raise ValueError(f"{label}: probabilities must be non-negative with a positive sum.")


def sample_duration(rng, distribution, mean, std, minimum, maximum,
                    custom_values, custom_probabilities, label="Duration"):
    kind = distribution.lower()
    if kind == "fixed":
        value = mean
    elif kind == "normal":
        if mean <= 0 or std < 0:
            raise ValueError(f"{label}: Normal mean must be positive and standard deviation non-negative.")
        value = -1.0
        for _ in range(1000):
            value = float(rng.normal(mean, std))
            if value > 0:
                break
        if value <= 0:
            raise ValueError(f"{label}: could not sample a positive Normal value.")
    elif kind == "uniform":
        if minimum <= 0 or maximum < minimum:
            raise ValueError(f"{label}: Uniform bounds must be positive and maximum >= minimum.")
        value = float(rng.uniform(minimum, maximum))
    elif kind == "custom":
        _validate_weights(custom_values, custom_probabilities, label)
        p = np.asarray(custom_probabilities, dtype=float)
        p /= p.sum()
        value = float(rng.choice(np.asarray(custom_values, dtype=float), p=p))
    else:
        raise ValueError(f"{label}: choose Fixed, Normal, Uniform, or Custom.")
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{label}: sampled duration must be positive.")
    return float(value)


def _sample(cfg, rng, prefix):
    return sample_duration(
        rng, getattr(cfg, prefix + "_distribution"),
        getattr(cfg, prefix + "_mean"), getattr(cfg, prefix + "_std"),
        getattr(cfg, prefix + "_min"), getattr(cfg, prefix + "_max"),
        getattr(cfg, prefix + "_custom_values"),
        getattr(cfg, prefix + "_custom_probabilities"), prefix.title())


def _validate_config(cfg):
    if cfg.horizon <= 0:
        raise ValueError("Simulation horizon must be positive.")
    if cfg.tables < 0 or cfg.waiters < 1 or cfg.chefs < 1 or cfg.delivery_staff < 1:
        raise ValueError("The number of tables cannot be negative; at least one waiter, chef, and delivery worker is required.")
    for prefix in ("arrival", "delivery_arrival", "order", "cook", "serve", "dining", "cleaning", "delivery"):
        if getattr(cfg, prefix + "_distribution").lower() == "custom":
            _validate_weights(getattr(cfg, prefix + "_custom_values"),
                              getattr(cfg, prefix + "_custom_probabilities"), prefix.title())


def simulate_restaurant(cfg: RestaurantConfig):
    """Simulate individual dine-in customers and delivery orders; durations are minutes."""
    _validate_config(cfg)
    rng = np.random.default_rng(cfg.seed)
    events, sequence = [], 0
    customers = {}
    table_queue, waiter_queue, kitchen_queue, delivery_queue = deque(), deque(), deque(), deque()
    tables = [{"id": f"T{i+1}", "busy": False, "since": None, "busy_time": 0.0} for i in range(cfg.tables)]
    waiter_busy, chef_busy = [False] * cfg.waiters, [False] * cfg.chefs
    delivery_busy = [False] * cfg.delivery_staff
    waiter_time, chef_time, delivery_time = np.zeros(cfg.waiters), np.zeros(cfg.chefs), np.zeros(cfg.delivery_staff)
    queues = {"Table queue": 0.0, "Waiter queue": 0.0, "Kitchen queue": 0.0, "Delivery queue": 0.0}
    queue_last = 0.0
    waits_table, waits_waiter, waits_delivery, flow = [], [], [], []
    totals = {"arrived": 0, "dine_in": 0, "delivery": 0, "seated": 0, "dine_completed": 0, "delivered": 0, "left": 0}
    event_rows = []

    def push(t, kind, payload):
        nonlocal sequence
        sequence += 1
        heapq.heappush(events, (float(t), sequence, kind, payload))

    def update_areas(now):
        nonlocal queue_last
        now = min(float(now), cfg.horizon)
        elapsed = max(0.0, now - queue_last)
        queues["Table queue"] += len(table_queue) * elapsed
        queues["Waiter queue"] += len(waiter_queue) * elapsed
        queues["Kitchen queue"] += len(kitchen_queue) * elapsed
        queues["Delivery queue"] += len(delivery_queue) * elapsed
        queue_last = now

    def record(now, event, cid, detail=""):
        event_rows.append({"Time (min)": now, "Event": event, "Customer": cid, "Channel": customers.get(cid, {}).get("Channel", ""),
                           "Details": detail, **{name: len(q) for name, q in (("Table queue", table_queue), ("Waiter queue", waiter_queue), ("Kitchen queue", kitchen_queue), ("Delivery queue", delivery_queue))}})

    def start_waiters(now):
        update_areas(now)
        while waiter_queue and any(not busy for busy in waiter_busy):
            cid, task, queued = waiter_queue.popleft()
            worker = waiter_busy.index(False)
            waiter_busy[worker] = True
            waits_waiter.append(now - queued)
            prefix = {"Order taking": "order", "Serving": "serve", "Table cleaning": "cleaning"}[task]
            duration = _sample(cfg, rng, prefix)
            waiter_time[worker] += duration
            customers[cid][task + " start"] = now
            record(now, task + " started", cid, f"Waiter {worker+1}; {duration:.2f} min")
            push(now + duration, "waiter_done", (cid, worker, task))

    def start_chefs(now):
        update_areas(now)
        while kitchen_queue and any(not busy for busy in chef_busy):
            cid, queued = kitchen_queue.popleft()
            chef = chef_busy.index(False)
            chef_busy[chef] = True
            duration = _sample(cfg, rng, "cook")
            chef_time[chef] += duration
            customers[cid]["Cooking start"] = now
            customers[cid]["Kitchen wait"] = now - queued
            record(now, "Cooking started", cid, f"Chef {chef+1}; {duration:.2f} min")
            push(now + duration, "kitchen_done", (cid, chef))

    def start_delivery(now):
        update_areas(now)
        while delivery_queue and any(not busy for busy in delivery_busy):
            cid, queued = delivery_queue.popleft()
            worker = delivery_busy.index(False)
            delivery_busy[worker] = True
            waits_delivery.append(now - queued)
            duration = _sample(cfg, rng, "delivery")
            delivery_time[worker] += duration
            customers[cid]["Delivery start"] = now
            record(now, "Out for delivery", cid, f"Delivery worker {worker+1}; {duration:.2f} min")
            push(now + duration, "delivery_done", (cid, worker))

    def reject_waiting(now, reason):
        while table_queue:
            cid, queued = table_queue.popleft()
            totals["left"] += 1
            customers[cid]["Unable to get a table"] = now
            record(now, "Unable to get a table", cid, reason)

    def seat_waiting(now):
        update_areas(now)
        # The restaurant stops admitting dine-in customers at closing. Work already
        # in service may finish, but customers still waiting for a table are turned away.
        if now >= cfg.horizon:
            reject_waiting(cfg.horizon, "Still waiting when the restaurant closed")
            return
        while table_queue:
            table = next((t for t in tables if not t["busy"]), None)
            if table is None:
                break
            cid, queued = table_queue.popleft()
            waits_table.append(now - queued)
            table["busy"], table["since"] = True, now
            customers[cid]["Table"] = table["id"]
            customers[cid]["Seated"] = now
            totals["seated"] += 1
            record(now, "Customer seated", cid, table["id"])
            waiter_queue.append((cid, "Order taking", now))
            start_waiters(now)

    def arrive(now, cid, channel):
        customers[cid] = {"Arrival": now, "Channel": channel, "Table": None}
        totals["arrived"] += 1
        totals["delivery" if channel == "Delivery" else "dine_in"] += 1
        record(now, "Customer arrived", cid, channel)
        if channel == "Delivery":
            kitchen_queue.append((cid, now))
            start_chefs(now)
        elif not tables:
            totals["left"] += 1
            customers[cid]["Unable to get a table"] = now
            record(now, "Unable to get a table", cid, "The restaurant has no tables")
        else:
            table_queue.append((cid, now))
            if any(not t["busy"] for t in tables) and len(table_queue) == 1:
                seat_waiting(now)
            else:
                record(now, "Joined table queue", cid)
                seat_waiting(now)

    cid = 0
    for channel, prefix in (("Dine-in", "arrival"), ("Delivery", "delivery_arrival")):
        time = 0.0
        while True:
            time += _sample(cfg, rng, prefix)
            if time > cfg.horizon:
                break
            cid += 1
            push(time, "arrival", (cid, channel))

    while events:
        now, _, kind, payload = heapq.heappop(events)
        update_areas(now)
        if kind == "arrival":
            arrive(now, payload[0], payload[1])
        elif kind == "waiter_done":
            customer, worker, task = payload
            waiter_busy[worker] = False
            record(now, task + " completed", customer, f"Waiter {worker+1}")
            if task == "Order taking":
                kitchen_queue.append((customer, now))
                start_chefs(now)
            elif task == "Serving":
                customers[customer]["Food served"] = now
                duration = _sample(cfg, rng, "dining")
                record(now, "Dining started", customer, f"{duration:.2f} min")
                push(now + duration, "dining_done", customer)
            else:
                table = next(t for t in tables if t["id"] == customers[customer]["Table"])
                table["busy"] = False
                if table["since"] is not None:
                    table["busy_time"] += max(0.0, min(now, cfg.horizon) - min(table["since"], cfg.horizon))
                table["since"] = None
                customers[customer]["Departure"] = now
                totals["dine_completed"] += 1
                flow.append(now - customers[customer]["Arrival"])
                record(now, "Dine-in customer departed", customer)
                seat_waiting(now)
            start_waiters(now)
        elif kind == "kitchen_done":
            customer, chef = payload
            chef_busy[chef] = False
            record(now, "Food preparation completed", customer, f"Chef {chef+1}")
            if customers[customer]["Channel"] == "Delivery":
                delivery_queue.append((customer, now))
                start_delivery(now)
            else:
                waiter_queue.append((customer, "Serving", now))
                start_waiters(now)
            start_chefs(now)
        elif kind == "dining_done":
            record(now, "Dining completed", payload)
            waiter_queue.append((payload, "Table cleaning", now))
            start_waiters(now)
        elif kind == "delivery_done":
            customer, worker = payload
            delivery_busy[worker] = False
            customers[customer]["Delivered"] = now
            customers[customer]["Departure"] = now
            totals["delivered"] += 1
            flow.append(now - customers[customer]["Arrival"])
            record(now, "Order delivered", customer, f"Delivery worker {worker+1}")
            start_delivery(now)

    update_areas(cfg.horizon)
    reject_waiting(cfg.horizon, "Still waiting when the restaurant closed")
    table_util = sum(t["busy_time"] for t in tables) / (max(1, len(tables)) * cfg.horizon) * 100
    summary = {
        "Customers arrived": totals["arrived"],
        "Dine-in customers arrived": totals["dine_in"],
        "Delivery orders arrived": totals["delivery"],
        "Dine-in customers completed": totals["dine_completed"],
        "Delivery orders completed": totals["delivered"],
        "Total customers served": totals["dine_completed"] + totals["delivered"],
        "Customers unable to get a table": totals["left"],
        "Average table waiting time (min)": float(np.mean(waits_table)) if waits_table else 0.0,
        "Average waiter waiting time (min)": float(np.mean(waits_waiter)) if waits_waiter else 0.0,
        "Average delivery waiting time (min)": float(np.mean(waits_delivery)) if waits_delivery else 0.0,
        "Average time to completion (min)": float(np.mean(flow)) if flow else 0.0,
        "Average table queue length": queues["Table queue"] / cfg.horizon,
        "Average waiter queue length": queues["Waiter queue"] / cfg.horizon,
        "Average kitchen queue length": queues["Kitchen queue"] / cfg.horizon,
        "Average delivery queue length": queues["Delivery queue"] / cfg.horizon,
        "Table utilization (%)": float(min(100.0, table_util)),
        "Waiter utilization (%)": float(min(100.0, waiter_time.sum() / (cfg.waiters * cfg.horizon) * 100)),
        "Chef utilization (%)": float(min(100.0, chef_time.sum() / (cfg.chefs * cfg.horizon) * 100)),
        "Delivery staff utilization (%)": float(min(100.0, delivery_time.sum() / (cfg.delivery_staff * cfg.horizon) * 100)),
        "Throughput (customers/hour)": (totals["dine_completed"] + totals["delivered"]) / (cfg.horizon / 60),
    }
    table_data = pd.DataFrame([{"Table": t["id"], "Busy time (min)": t["busy_time"],
                                "Utilization (%)": min(100.0, t["busy_time"] / cfg.horizon * 100)} for t in tables],
                              columns=["Table", "Busy time (min)", "Utilization (%)"])
    customer_data = pd.DataFrame([{"Customer": k, **v,
        "Waiting for table (min)": v.get("Seated", v["Arrival"]) - v["Arrival"],
        "Time to completion (min)": v.get("Departure", np.nan) - v["Arrival"] if "Departure" in v else np.nan}
        for k, v in customers.items()])
    queue_data = pd.DataFrame([{"Queue": k, "Time-weighted average length": v / cfg.horizon} for k, v in queues.items()])
    resources = pd.DataFrame([
        {"Resource": "Tables", "Count": cfg.tables, "Utilization (%)": summary["Table utilization (%)"]},
        {"Resource": "Waiters", "Count": cfg.waiters, "Utilization (%)": summary["Waiter utilization (%)"]},
        {"Resource": "Chefs", "Count": cfg.chefs, "Utilization (%)": summary["Chef utilization (%)"]},
        {"Resource": "Delivery staff", "Count": cfg.delivery_staff, "Utilization (%)": summary["Delivery staff utilization (%)"]},
    ])
    return pd.DataFrame(event_rows), customer_data, table_data, resources, queue_data, summary


def compare_restaurant_configurations(configurations: Dict[str, RestaurantConfig], replications: int = 20):
    if replications < 1:
        raise ValueError("At least one replication is required.")
    metrics = ["Total customers served", "Dine-in customers completed", "Delivery orders completed",
        "Customers unable to get a table", "Average table waiting time (min)",
        "Average waiter waiting time (min)", "Average delivery waiting time (min)",
        "Average time to completion (min)", "Table utilization (%)", "Waiter utilization (%)",
        "Chef utilization (%)", "Delivery staff utilization (%)", "Throughput (customers/hour)"]
    rows = []
    for name, cfg in configurations.items():
        summaries = []
        for rep in range(replications):
            run_cfg = RestaurantConfig(**{**cfg.__dict__, "seed": cfg.seed + rep})
            *_, summary = simulate_restaurant(run_cfg)
            summaries.append(summary)
        row = {"Configuration": name}
        for field, value in cfg.__dict__.items():
            row[field.replace("_", " ").title()] = value
        for metric in metrics:
            values = np.asarray([s[metric] for s in summaries], dtype=float)
            row[f"Mean {metric}"] = float(values.mean())
            row[f"Std. dev. {metric}"] = float(values.std(ddof=1)) if replications > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def find_optimal_restaurant_configuration(base_config: RestaurantConfig, table_counts,
        waiter_counts, chef_counts, replications=5, waiter_cost=0.0, chef_cost=0.0,
        delivery_staff_cost=0.0, max_table_wait=10.0, min_throughput=0.0,
        progress_callback=None, delivery_staff_counts=None, max_staff_cost_per_hour=None,
        max_average_delivery_wait=10.0):
    from itertools import product
    if replications < 1:
        raise ValueError("At least one replication is required.")
    if min(waiter_cost, chef_cost, delivery_staff_cost) < 0:
        raise ValueError("Staffing costs cannot be negative.")
    if max_table_wait < 0 or max_average_delivery_wait < 0 or min_throughput < 0 or (max_staff_cost_per_hour is not None and max_staff_cost_per_hour < 0):
        raise ValueError("Performance targets and staff-cost limit cannot be negative.")
    if delivery_staff_counts is None:
        delivery_staff_counts = [base_config.delivery_staff]
    combinations = list(product(table_counts, waiter_counts, chef_counts, delivery_staff_counts))
    candidates = []
    total_runs = len(combinations) * replications
    completed_runs = 0
    for tables, waiters, chefs, delivery_staff in combinations:
        cfg = RestaurantConfig(**{**base_config.__dict__, "tables": int(tables),
            "waiters": int(waiters), "chefs": int(chefs),
            "delivery_staff": int(delivery_staff)})
        summaries = []
        for rep in range(replications):
            run_cfg = RestaurantConfig(**{**cfg.__dict__, "seed": cfg.seed + rep})
            *_, summary = simulate_restaurant(run_cfg)
            summaries.append(summary)
            completed_runs += 1
            if progress_callback:
                progress_callback(completed_runs, total_runs)
        mean_wait = float(np.mean([x["Average table waiting time (min)"] for x in summaries]))
        mean_delivery_wait = float(np.mean([x["Average delivery waiting time (min)"] for x in summaries]))
        throughput = float(np.mean([x["Throughput (customers/hour)"] for x in summaries]))
        served = float(np.mean([x["Total customers served"] for x in summaries]))
        cost_per_hour = waiters * waiter_cost + chefs * chef_cost + delivery_staff * delivery_staff_cost
        within_cost_limit = max_staff_cost_per_hour is None or cost_per_hour <= max_staff_cost_per_hour
        within_delivery_wait_limit = mean_delivery_wait <= max_average_delivery_wait
        feasible = (mean_wait <= max_table_wait and within_delivery_wait_limit
                    and throughput >= min_throughput and within_cost_limit)
        candidates.append({"Feasible": feasible, "Staff cost / hour": cost_per_hour,
            "Tables": int(tables), "Waiters": int(waiters), "Chefs": int(chefs),
            "Delivery workers": int(delivery_staff), "Mean table wait (min)": mean_wait,
            "Mean delivery wait (min)": mean_delivery_wait,
            "Mean throughput (customers/hour)": throughput, "Mean customers served": served,
            "Wait-target violation (min)": max(0.0, mean_wait - max_table_wait),
            "Delivery-wait-target violation (min)": max(0.0, mean_delivery_wait - max_average_delivery_wait),
            "Throughput-target violation": max(0.0, min_throughput - throughput)})
    if not candidates:
        raise ValueError("No valid resource combinations were supplied.")
    return pd.DataFrame(candidates).sort_values(
        ["Feasible", "Staff cost / hour", "Mean table wait (min)"],
        ascending=[False, True, True], kind="stable").reset_index(drop=True)

def distribution_profile(distribution, mean, std, minimum, maximum, custom_values=(), custom_probabilities=()):
    kind = distribution.lower()
    if kind == "fixed":
        return pd.DataFrame({"Value": [mean], "Theoretical probability": [1.0]})
    if kind == "uniform":
        if minimum <= 0 or maximum < minimum:
            raise ValueError("Uniform bounds must be positive and maximum >= minimum.")
        values = np.linspace(minimum, maximum, 100)
        return pd.DataFrame({"Value": values, "Theoretical probability": np.full(100, 1 / 100)})
    if kind == "custom":
        _validate_weights(custom_values, custom_probabilities, "Custom distribution")
        p = np.asarray(custom_probabilities, dtype=float)
        p /= p.sum()
        return pd.DataFrame({"Value": custom_values, "Theoretical probability": p})
    if kind == "normal":
        if mean <= 0 or std < 0:
            raise ValueError("Distribution mean must be positive and standard deviation non-negative.")
        x = np.linspace(max(0.001, mean - 4 * std), mean + 4 * std, 100) if std else np.array([mean])
        y = np.exp(-0.5 * ((x - mean) / max(std, 1e-9)) ** 2) / (max(std, 1e-9) * np.sqrt(2 * np.pi)) if std else np.array([1.0])
        return pd.DataFrame({"Value": x, "Theoretical probability": y})
    raise ValueError("Unsupported distribution.")
