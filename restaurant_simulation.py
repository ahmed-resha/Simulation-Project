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
    group_values: Tuple[int, ...] = (1, 2, 3, 4, 5, 6)
    group_probabilities: Tuple[float, ...] = (0.1, 0.15, 0.25, 0.25, 0.15, 0.1)
    tables_2: int = 4
    tables_4: int = 5
    tables_6: int = 2
    waiters: int = 3
    chefs: int = 3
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


def _validate_weights(values, probabilities, label):
    if not values or len(values) != len(probabilities):
        raise ValueError(f"{label}: values and probabilities must have the same non-zero length.")
    if any(not np.isfinite(v) or v <= 0 for v in values):
        raise ValueError(f"{label}: custom durations and intervals must be positive.")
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
    if min(cfg.tables_2, cfg.tables_4, cfg.tables_6) < 0:
        raise ValueError("Table counts cannot be negative.")
    if cfg.tables_2 + cfg.tables_4 + cfg.tables_6 < 1:
        raise ValueError("At least one table is required.")
    if cfg.waiters < 1 or cfg.chefs < 1:
        raise ValueError("At least one waiter and one chef are required.")
    if not cfg.group_values or len(cfg.group_values) != len(cfg.group_probabilities):
        raise ValueError("Group-size values and probabilities must have matching non-zero lengths.")
    if any(int(x) != x or x < 1 or x > 6 for x in cfg.group_values):
        raise ValueError("Group sizes must be whole numbers from 1 to 6.")
    if any(p < 0 for p in cfg.group_probabilities) or sum(cfg.group_probabilities) <= 0:
        raise ValueError("Group-size probabilities must be non-negative with a positive sum.")
    if cfg.arrival_distribution.lower() == "custom":
        _validate_weights(cfg.arrival_custom_values, cfg.arrival_custom_probabilities, "Arrival interval")
    for prefix in ("order", "cook", "serve", "dining", "cleaning"):
        if getattr(cfg, prefix + "_distribution").lower() == "custom":
            _validate_weights(getattr(cfg, prefix + "_custom_values"),
                              getattr(cfg, prefix + "_custom_probabilities"), prefix.title())


def simulate_restaurant(cfg: RestaurantConfig):
    """Run a terminating discrete-event restaurant model; all durations are minutes."""
    _validate_config(cfg)
    rng = np.random.default_rng(cfg.seed)
    event_heap, sequence = [], 0
    log, customers = [], {}
    table_queue, waiter_queue, kitchen_queue = deque(), deque(), deque()
    tables = [{"id": f"T{n+1}", "capacity": cap, "busy": False, "busy_since": None, "busy_time": 0.0}
              for cap, count in ((2, cfg.tables_2), (4, cfg.tables_4), (6, cfg.tables_6))
              for n in range(count)]
    waiter_busy = [False] * cfg.waiters
    chef_busy = [False] * cfg.chefs
    waiter_busy_time = np.zeros(cfg.waiters)
    chef_busy_time = np.zeros(cfg.chefs)
    queue_area = {"Table queue": 0.0, "Waiter queue": 0.0, "Kitchen queue": 0.0}
    queue_last = 0.0
    totals = {"arrived": 0, "seated": 0, "completed": 0, "left": 0}
    wait_table, wait_waiter, flow_times = [], [], []
    table_wait_by_group = []
    event_rows = []

    def push(time, kind, cid):
        nonlocal sequence
        sequence += 1
        heapq.heappush(event_heap, (float(time), sequence, kind, cid))

    def update_areas(now):
        nonlocal queue_last
        now = min(float(now), cfg.horizon)
        elapsed = max(0.0, now - queue_last)
        queue_area["Table queue"] += len(table_queue) * elapsed
        queue_area["Waiter queue"] += len(waiter_queue) * elapsed
        queue_area["Kitchen queue"] += len(kitchen_queue) * elapsed
        queue_last = now

    def record(now, event, cid=None, detail=""):
        event_rows.append({"Time (min)": now, "Event": event,
                           "Customer group": cid if cid is not None else "",
                           "Details": detail,
                           "Table queue": len(table_queue),
                           "Waiter queue": len(waiter_queue),
                           "Kitchen queue": len(kitchen_queue)})

    def available_table(group_size):
        candidates = [t for t in tables if not t["busy"] and t["capacity"] >= group_size]
        return min(candidates, key=lambda t: t["capacity"]) if candidates else None

    def queue_waiter(now, cid, task):
        update_areas(now)
        waiter_queue.append((cid, task, now))
        start_waiter_tasks(now)

    def start_waiter_tasks(now):
        update_areas(now)
        while waiter_queue and any(not x for x in waiter_busy):
            cid, task, queued_at = waiter_queue.popleft()
            worker = waiter_busy.index(False)
            waiter_busy[worker] = True
            wait = now - queued_at
            wait_waiter.append(wait)
            prefix = "order" if task == "Order taking" else "cleaning" if task == "Table cleaning" else "serve"
            duration = _sample(cfg, rng, prefix)
            customers[cid][task + " start"] = now
            customers[cid][task + " wait"] = wait
            record(now, task + " started", cid, f"Waiter {worker+1}; duration {duration:.2f} min")
            waiter_busy_time[worker] += duration
            push(now + duration, "waiter_done", (cid, worker, task))

    def start_kitchen_tasks(now):
        update_areas(now)
        while kitchen_queue and any(not x for x in chef_busy):
            cid, queued_at = kitchen_queue.popleft()
            chef = chef_busy.index(False)
            chef_busy[chef] = True
            duration = _sample(cfg, rng, "cook")
            customers[cid]["Cooking start"] = now
            customers[cid]["Kitchen wait"] = now - queued_at
            record(now, "Cooking started", cid, f"Chef {chef+1}; duration {duration:.2f} min")
            chef_busy_time[chef] += duration
            push(now + duration, "kitchen_done", (cid, chef))

    def seat_waiting_groups(now):
        update_areas(now)
        while table_queue:
            cid, queued_at = table_queue[0]
            table = available_table(customers[cid]["Group size"])
            if table is None:
                break
            table_queue.popleft()
            wait = now - queued_at
            wait_table.append(wait)
            table_wait_by_group.append({"Group size": customers[cid]["Group size"], "Table wait (min)": wait})
            table["busy"] = True
            table["busy_since"] = now
            customers[cid]["Table"] = table["id"]
            customers[cid]["Seated"] = now
            totals["seated"] += 1
            record(now, "Group seated", cid, f'{table["id"]} (capacity {table["capacity"]})')
            queue_waiter(now, cid, "Order taking")

    def arrive(now, cid):
        group = int(rng.choice(np.asarray(cfg.group_values, dtype=int),
                               p=np.asarray(cfg.group_probabilities, dtype=float) / sum(cfg.group_probabilities)))
        customers[cid] = {"Group size": group, "Arrival": now, "Table": None}
        totals["arrived"] += 1
        record(now, "Group arrived", cid, f"Group size {group}")
        update_areas(now)
        if available_table(group) is not None and not table_queue:
            table = available_table(group)
            table["busy"] = True
            table["busy_since"] = now
            customers[cid]["Table"] = table["id"]
            customers[cid]["Seated"] = now
            totals["seated"] += 1
            record(now, "Group seated", cid, f'{table["id"]} (capacity {table["capacity"]})')
            queue_waiter(now, cid, "Order taking")
        else:
            table_queue.append((cid, now))
            record(now, "Joined table queue", cid, "Waiting for a suitable table")
            seat_waiting_groups(now)

    # Schedule customer arrivals using the selected inter-arrival distribution.
    time, cid = 0.0, 0
    while True:
        interval = sample_duration(rng, cfg.arrival_distribution, cfg.arrival_mean,
            cfg.arrival_std, cfg.arrival_min, cfg.arrival_max,
            cfg.arrival_custom_values, cfg.arrival_custom_probabilities, "Arrival interval")
        time += interval
        if time > cfg.horizon:
            break
        cid += 1
        push(time, "arrival", cid)

    # Drain the system after the final in-horizon arrival so every admitted group is accounted for.
    while event_heap:
        now, _, kind, payload = heapq.heappop(event_heap)
        update_areas(now)
        if kind == "arrival":
            arrive(now, payload)
        elif kind == "waiter_done":
            customer_id, worker, task = payload
            waiter_busy[worker] = False
            record(now, task + " completed", customer_id, f"Waiter {worker+1}")
            if task == "Order taking":
                update_areas(now)
                kitchen_queue.append((customer_id, now))
                start_kitchen_tasks(now)
            elif task == "Serving":
                customers[customer_id]["Food served"] = now
                dining = _sample(cfg, rng, "dining")
                record(now, "Dining started", customer_id, f"Duration {dining:.2f} min")
                push(now + dining, "dining_done", customer_id)
            else:
                table_id = customers[customer_id]["Table"]
                table = next(t for t in tables if t["id"] == table_id)
                table["busy"] = False
                # A table may already have had its busy interval closed in an edge case;
                # only add utilization when a valid start timestamp is present.
                if table["busy_since"] is not None:
                    busy_start = min(float(table["busy_since"]), cfg.horizon)
                    busy_end = min(float(now), cfg.horizon)
                    table["busy_time"] += max(0.0, busy_end - busy_start)
                table["busy_since"] = None
                customers[customer_id]["Departure"] = now
                totals["completed"] += 1
                flow_times.append(now - customers[customer_id]["Arrival"])
                record(now, "Group departed; table available", customer_id, table_id)
                seat_waiting_groups(now)
            start_waiter_tasks(now)
        elif kind == "kitchen_done":
            customer_id, chef = payload
            chef_busy[chef] = False
            record(now, "Food preparation completed", customer_id, f"Chef {chef+1}")
            queue_waiter(now, customer_id, "Serving")
            start_kitchen_tasks(now)
        elif kind == "dining_done":
            customers[payload]["Dining completed"] = now
            record(now, "Dining completed", payload)
            queue_waiter(now, payload, "Table cleaning")

    update_areas(cfg.horizon)
    # Groups still waiting for a table at the end of the shift are counted as lost demand.
    for cid_waiting, _ in table_queue:
        totals["left"] += 1
        record(cfg.horizon, "Group left", cid_waiting, "No table became available before the simulation ended")
    table_util = sum(t["busy_time"] for t in tables) / (max(1, len(tables)) * cfg.horizon) * 100
    waiter_util = float(waiter_busy_time.sum() / (cfg.waiters * cfg.horizon) * 100)
    chef_util = float(chef_busy_time.sum() / (cfg.chefs * cfg.horizon) * 100)
    summary = {
        "Groups arrived": totals["arrived"], "Groups seated": totals["seated"],
        "Groups completed": totals["completed"], "Groups unable to be seated": totals["left"],
        "Customers served": sum(customers[c]["Group size"] for c in customers if "Departure" in customers[c]),
        "Average table waiting time (min)": float(np.mean(wait_table)) if wait_table else 0.0,
        "Average waiter waiting time (min)": float(np.mean(wait_waiter)) if wait_waiter else 0.0,
        "Average total time in restaurant (min)": float(np.mean(flow_times)) if flow_times else 0.0,
        "Average table queue length": queue_area["Table queue"] / cfg.horizon,
        "Average waiter queue length": queue_area["Waiter queue"] / cfg.horizon,
        "Average kitchen queue length": queue_area["Kitchen queue"] / cfg.horizon,
        "Table utilization (%)": float(min(100.0, table_util)),
        "Waiter utilization (%)": float(min(100.0, waiter_util)),
        "Chef utilization (%)": float(min(100.0, chef_util)),
        "Throughput (groups/hour)": totals["completed"] / (cfg.horizon / 60.0),
        "Average group size": float(np.mean([c["Group size"] for c in customers.values()])) if customers else 0.0,
    }
    table_rows = []
    for t in tables:
        busy = t["busy_time"]
        table_rows.append({"Table": t["id"], "Capacity": t["capacity"],
                           "Busy time (min)": busy,
                           "Utilization (%)": min(100.0, busy / cfg.horizon * 100)})
    customer_rows = []
    for customer_id, c in customers.items():
        customer_rows.append({"Group": customer_id, **c,
                              "Table waiting time (min)": (c.get("Seated", c["Arrival"]) - c["Arrival"]),
                              "Total time (min)": c.get("Departure", np.nan) - c["Arrival"] if "Departure" in c else np.nan})
    queue_rows = [{"Queue": name, "Time-weighted average length": area / cfg.horizon}
                  for name, area in queue_area.items()]
    resources = pd.DataFrame([
        {"Resource": "Tables", "Count": len(tables), "Utilization (%)": summary["Table utilization (%)"]},
        {"Resource": "Waiters", "Count": cfg.waiters, "Utilization (%)": summary["Waiter utilization (%)"]},
        {"Resource": "Chefs", "Count": cfg.chefs, "Utilization (%)": summary["Chef utilization (%)"]},
    ])
    return (pd.DataFrame(event_rows), pd.DataFrame(customer_rows), pd.DataFrame(table_rows),
            resources, pd.DataFrame(queue_rows), summary)


def compare_restaurant_configurations(configurations: Dict[str, RestaurantConfig], replications: int = 20):
    if replications < 1:
        raise ValueError("At least one replication is required.")
    metrics = ["Groups completed", "Customers served", "Groups unable to be seated",
               "Average table waiting time (min)", "Average waiter waiting time (min)",
               "Average total time in restaurant (min)", "Table utilization (%)",
               "Waiter utilization (%)", "Chef utilization (%)", "Throughput (groups/hour)"]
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
        waiter_counts, chef_counts, replications=5,
        waiter_cost=0.0, chef_cost=0.0, max_table_wait=10.0,
        min_throughput=0.0, progress_callback=None):
    """Enumerate table-type and staffing combinations using replicated results.

    table_counts may be total-table candidates (legacy) or three candidate
    sequences for 2-, 4-, and 6-seat tables respectively.
    """
    from itertools import product

    if replications < 1:
        raise ValueError("At least one replication is required.")
    if min(waiter_cost, chef_cost) < 0:
        raise ValueError("Staffing costs cannot be negative.")
    if max_table_wait < 0 or min_throughput < 0:
        raise ValueError("Performance targets cannot be negative.")

    explicit_mix = (isinstance(table_counts, (tuple, list)) and len(table_counts) == 3
                    and all(isinstance(x, (tuple, list, range)) for x in table_counts))
    if explicit_mix:
        combinations = ((int(a), int(b), int(c), int(w), int(ch))
                        for a, b, c, w, ch in product(
                            table_counts[0], table_counts[1], table_counts[2],
                            waiter_counts, chef_counts))
    else:
        original = np.asarray([base_config.tables_2, base_config.tables_4,
                               base_config.tables_6], dtype=float)
        proportions = original / original.sum() if original.sum() else np.asarray([0.4, 0.45, 0.15])
        def legacy_combinations():
            for total, w, ch in product(table_counts, waiter_counts, chef_counts):
                total = int(total)
                raw = proportions * total
                counts = np.floor(raw).astype(int)
                for idx in np.argsort(-(raw - counts))[:total - int(counts.sum())]:
                    counts[idx] += 1
                yield int(counts[0]), int(counts[1]), int(counts[2]), int(w), int(ch)
        combinations = legacy_combinations()

    candidates = []
    if explicit_mix:
        total_combinations = (len(table_counts[0]) * len(table_counts[1]) * len(table_counts[2]) *
                              len(waiter_counts) * len(chef_counts))
    else:
        total_combinations = len(table_counts) * len(waiter_counts) * len(chef_counts)
    completed_combinations = 0
    for tables_2, tables_4, tables_6, waiters, chefs in combinations:
        total_tables = tables_2 + tables_4 + tables_6
        if total_tables < 1 or waiters < 1 or chefs < 1:
            completed_combinations += 1
            if progress_callback:
                progress_callback(completed_combinations, total_combinations)
            continue
        cfg = RestaurantConfig(**{
            **base_config.__dict__, "tables_2": tables_2, "tables_4": tables_4,
            "tables_6": tables_6, "waiters": waiters, "chefs": chefs,
        })
        summaries = []
        for rep in range(replications):
            run_cfg = RestaurantConfig(**{**cfg.__dict__, "seed": cfg.seed + rep})
            *_, summary = simulate_restaurant(run_cfg)
            summaries.append(summary)
        mean_wait = float(np.mean([s["Average table waiting time (min)"] for s in summaries]))
        mean_throughput = float(np.mean([s["Throughput (groups/hour)"] for s in summaries]))
        mean_completed = float(np.mean([s["Groups completed"] for s in summaries]))
        cost = waiters * waiter_cost + chefs * chef_cost
        feasible = mean_wait <= max_table_wait and mean_throughput >= min_throughput
        candidates.append({
            "Feasible": feasible, "Operating cost / shift": cost,
            "2-seat tables": tables_2, "4-seat tables": tables_4,
            "6-seat tables": tables_6, "Total tables": total_tables,
            "Waiters": waiters, "Chefs": chefs,
            "Mean table wait (min)": mean_wait,
            "Mean throughput (groups/hour)": mean_throughput,
            "Mean groups completed": mean_completed,
            "Wait-target violation (min)": max(0.0, mean_wait - max_table_wait),
            "Throughput-target violation": max(0.0, min_throughput - mean_throughput),
        })
        completed_combinations += 1
        if progress_callback:
            progress_callback(completed_combinations, total_combinations)
    if not candidates:
        raise ValueError("No valid resource combinations were supplied.")
    result = pd.DataFrame(candidates)
    return result.sort_values(
        ["Feasible", "Operating cost / shift", "Mean table wait (min)"],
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
