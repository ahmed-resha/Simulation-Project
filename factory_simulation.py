from __future__ import annotations

from dataclasses import dataclass
import heapq
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FactoryConfig:
    horizon: float = 480.0
    arrival_distribution: str = "Normal"
    arrival_mean: float = 5.0
    arrival_std: float = 1.0
    arrival_min: float = 1.0
    arrival_max: float = 9.0
    arrival_custom_values: tuple[float, ...] = (2.0, 4.0, 6.0, 8.0)
    arrival_custom_probabilities: tuple[float, ...] = (0.1, 0.4, 0.4, 0.1)
    processing_distribution: str = "Normal"
    processing_cv: float = 0.20
    processing_min: float = 0.5
    processing_max: float = 10.0
    processing_custom_values: tuple[float, ...] = (1.0, 2.0, 4.0, 6.0, 8.0)
    processing_custom_probabilities: tuple[float, ...] = (0.1, 0.2, 0.4, 0.2, 0.1)
    cutting_mean: float = 3.0
    drilling_mean: float = 4.0
    assembly_mean: float = 5.0
    inspection_mean: float = 2.0
    mtbf: float = 240.0
    repair_mean: float = 20.0
    defect_probability: float = 0.04
    station_distributions: tuple[str, ...] = ("Normal",) * 4
    station_stds: tuple[float, ...] = (0.6, 0.8, 1.0, 0.4)
    station_uniform_min: tuple[float, ...] = (0.5,) * 4
    station_uniform_max: tuple[float, ...] = (10.0,) * 4
    station_custom_values: tuple[tuple[float, ...], ...] = ((1.0, 2.0, 4.0, 6.0, 8.0),) * 4
    station_custom_probabilities: tuple[tuple[float, ...], ...] = ((0.1, 0.2, 0.4, 0.2, 0.1),) * 4
    station_mtbf: tuple[float, ...] = (240.0,) * 4
    station_repair_mean: tuple[float, ...] = (20.0,) * 4
    station_defect_probabilities: tuple[float, ...] = (0.0, 0.0, 0.0, 0.04)
    station_machine_counts: tuple[int, ...] = (1, 1, 1, 1)
    station_machine_purchase_costs: tuple[float, ...] = (5000.0, 6000.0, 8000.0, 4000.0)
    station_working_cost_per_hour: tuple[float, ...] = (25.0, 30.0, 35.0, 20.0)
    station_repair_cost_per_hour: tuple[float, ...] = (40.0, 45.0, 50.0, 35.0)
    station_mtbf_distributions: tuple[str, ...] = ("Normal",) * 4
    station_mtbf_stds: tuple[float, ...] = (60.0,) * 4
    station_mtbf_uniform_min: tuple[float, ...] = (120.0,) * 4
    station_mtbf_uniform_max: tuple[float, ...] = (360.0,) * 4
    station_mtbf_custom_values: tuple[tuple[float, ...], ...] = ((120.0, 240.0, 360.0),) * 4
    station_mtbf_custom_probabilities: tuple[tuple[float, ...], ...] = ((0.25, 0.5, 0.25),) * 4
    station_repair_distributions: tuple[str, ...] = ("Normal",) * 4
    station_repair_stds: tuple[float, ...] = (5.0,) * 4
    station_repair_uniform_min: tuple[float, ...] = (10.0,) * 4
    station_repair_uniform_max: tuple[float, ...] = (30.0,) * 4
    station_repair_custom_values: tuple[tuple[float, ...], ...] = ((10.0, 20.0, 30.0),) * 4
    station_repair_custom_probabilities: tuple[tuple[float, ...], ...] = ((0.25, 0.5, 0.25),) * 4
    station_defect_distributions: tuple[str, ...] = ("Normal",) * 4
    station_defect_stds: tuple[float, ...] = (0.01,) * 4
    station_defect_uniform_min: tuple[float, ...] = (0.0,) * 4
    station_defect_uniform_max: tuple[float, ...] = (0.08,) * 4
    station_defect_custom_values: tuple[tuple[float, ...], ...] = ((0.0, 0.04, 0.08),) * 4
    station_defect_custom_probabilities: tuple[tuple[float, ...], ...] = ((0.25, 0.5, 0.25),) * 4
    seed: int = 42


STATIONS = ("Cutting", "Drilling", "Assembly", "Inspection")


def _validate_custom(values: tuple[float, ...], probabilities: tuple[float, ...], label: str) -> None:
    if len(values) == 0 or len(values) != len(probabilities):
        raise ValueError(f"{label}: provide the same non-zero number of values and probabilities.")
    if any(not np.isfinite(v) or v <= 0 for v in values):
        raise ValueError(f"{label}: all custom values must be positive finite numbers.")
    if any(not np.isfinite(p) or p < 0 for p in probabilities) or sum(probabilities) <= 0:
        raise ValueError(f"{label}: probabilities must be non-negative and have a positive sum.")


def sample_distribution(
    rng: np.random.Generator,
    distribution: str,
    mean: float,
    std: float,
    minimum: float,
    maximum: float,
    custom_values: tuple[float, ...],
    custom_probabilities: tuple[float, ...],
    label: str,
) -> float:
    """Sample a positive duration from Normal, Uniform, or a user-defined discrete PMF."""
    kind = distribution.strip().lower()
    if kind == "fixed":
        if not np.isfinite(mean) or mean <= 0:
            raise ValueError(f"{label}: fixed duration must be positive.")
        return float(mean)
    if kind == "normal":
        if std < 0:
            raise ValueError(f"{label}: standard deviation cannot be negative.")
        if std == 0:
            return max(0.01, float(mean))
        # Rejection sampling gives a Normal distribution truncated at zero.
        for _ in range(1000):
            value = float(rng.normal(mean, std))
            if value > 0:
                return value
        return max(0.01, float(mean))
    if kind == "uniform":
        if minimum <= 0 or maximum < minimum:
            raise ValueError(f"{label}: Uniform minimum must be positive and maximum >= minimum.")
        return float(rng.uniform(minimum, maximum))
    if kind == "custom":
        _validate_custom(custom_values, custom_probabilities, label)
        probs = np.asarray(custom_probabilities, dtype=float)
        probs /= probs.sum()
        return float(rng.choice(np.asarray(custom_values, dtype=float), p=probs))
    raise ValueError(f"{label}: choose Fixed, Normal, Uniform, or Custom.")



def sample_reliability_distribution(
    rng: np.random.Generator, distribution: str, mean: float, std: float,
    minimum: float, maximum: float, custom_values: tuple[float, ...],
    custom_probabilities: tuple[float, ...], label: str, bounded_probability: bool = False,
) -> float:
    """Sample a station failure interval, repair duration, or defect probability."""
    kind = distribution.strip().lower()
    if kind == "fixed":
        if bounded_probability:
            if not np.isfinite(mean) or not 0 <= mean <= 1:
                raise ValueError(f"{label}: fixed probability must be between 0 and 1.")
        elif not np.isfinite(mean) or mean <= 0:
            raise ValueError(f"{label}: fixed duration must be positive.")
        return float(mean)
    if kind == "normal":
        if std < 0:
            raise ValueError(f"{label}: standard deviation cannot be negative.")
        if bounded_probability and not 0 <= mean <= 1:
            raise ValueError(f"{label}: Normal mean must be between 0 and 1.")
        for _ in range(1000):
            value = float(rng.normal(mean, std))
            if (0 <= value <= 1) if bounded_probability else (value > 0):
                return value
        return float(mean) if bounded_probability else max(1e-6, float(mean))
    if kind == "uniform":
        lower, upper = (minimum, maximum)
        if upper < lower or (lower < 0 if bounded_probability else lower <= 0) or (bounded_probability and upper > 1):
            raise ValueError(f"{label}: invalid Uniform bounds.")
        return float(rng.uniform(lower, upper))
    if kind == "custom":
        if not custom_values or len(custom_values) != len(custom_probabilities):
            raise ValueError(f"{label}: provide matching non-empty custom values and probabilities.")
        if any((v < 0 if bounded_probability else v <= 0) or (bounded_probability and v > 1) for v in custom_values):
            raise ValueError(f"{label}: custom values are outside the allowed range.")
        weights = np.asarray(custom_probabilities, dtype=float)
        if np.any(weights < 0) or not np.isfinite(weights).all() or weights.sum() <= 0:
            raise ValueError(f"{label}: probabilities must be non-negative with a positive sum.")
        return float(rng.choice(np.asarray(custom_values, dtype=float), p=weights / weights.sum()))
    raise ValueError(f"{label}: unsupported distribution type '{distribution}'.")


def distribution_profile(
    distribution: str,
    mean: float,
    std: float,
    minimum: float,
    maximum: float,
    custom_values: tuple[float, ...],
    custom_probabilities: tuple[float, ...],
    label: str,
) -> pd.DataFrame:
    """Return an exact discrete PMF for Custom or a representative density grid otherwise."""
    kind = distribution.strip().lower()
    if kind == "fixed":
        if not np.isfinite(mean) or mean <= 0:
            raise ValueError(f"{label}: fixed value must be positive.")
        return pd.DataFrame({"Value": [mean], "Probability": [1.0]})
    if kind == "custom":
        _validate_custom(custom_values, custom_probabilities, label)
        probs = np.asarray(custom_probabilities, dtype=float)
        probs /= probs.sum()
        return pd.DataFrame({"Value": custom_values, "Probability": probs})
    if kind == "uniform":
        if minimum <= 0 or maximum < minimum:
            raise ValueError(f"{label}: Uniform minimum must be positive and maximum >= minimum.")
        return pd.DataFrame({"Value": [minimum, maximum], "Probability density": [1 / (maximum - minimum), 1 / (maximum - minimum)]})
    if kind == "normal":
        if std < 0:
            raise ValueError(f"{label}: standard deviation cannot be negative.")
        if std == 0:
            return pd.DataFrame({"Value": [max(0.01, mean)], "Probability mass": [1.0]})
        x = np.linspace(max(0.001, mean - 3 * std), mean + 3 * std, 100)
        density = np.exp(-0.5 * ((x - mean) / std) ** 2) / (std * np.sqrt(2 * np.pi))
        # The sampler truncates at zero; renormalize the displayed positive density.
        normalization = max(1e-12, 1.0 - 0.5 * (1 + __import__("math").erf(-mean / (std * np.sqrt(2)))))
        return pd.DataFrame({"Value": x, "Probability density": density / normalization})
    raise ValueError(f"{label}: choose Normal, Uniform, or Custom.")


def simulate_factory(cfg: FactoryConfig) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run a finite-horizon event-driven line with four FIFO stations."""
    if cfg.horizon <= 0:
        raise ValueError("Horizon must be positive.")
    means = [cfg.cutting_mean, cfg.drilling_mean, cfg.assembly_mean, cfg.inspection_mean]
    if any(len(getattr(cfg, name)) != 4 for name in ("station_distributions", "station_stds", "station_uniform_min", "station_uniform_max", "station_custom_values", "station_custom_probabilities", "station_mtbf", "station_repair_mean", "station_defect_probabilities", "station_mtbf_distributions", "station_mtbf_stds", "station_mtbf_uniform_min", "station_mtbf_uniform_max", "station_mtbf_custom_values", "station_mtbf_custom_probabilities", "station_repair_distributions", "station_repair_stds", "station_repair_uniform_min", "station_repair_uniform_max", "station_repair_custom_values", "station_repair_custom_probabilities", "station_defect_distributions", "station_defect_stds", "station_defect_uniform_min", "station_defect_uniform_max", "station_defect_custom_values", "station_defect_custom_probabilities", "station_machine_counts", "station_machine_purchase_costs", "station_working_cost_per_hour", "station_repair_cost_per_hour")):
        raise ValueError("Provide independent settings for all four stations.")
    if any(x <= 0 for x in means) or any(x <= 0 for x in cfg.station_mtbf) or any(x <= 0 for x in cfg.station_repair_mean):
        raise ValueError("Processing means, MTBF, and repair means must be positive.")
    if any(not isinstance(n, (int, np.integer)) or n < 1 for n in cfg.station_machine_counts):
        raise ValueError("Each stage must have at least one machine.")
    cost_inputs = cfg.station_machine_purchase_costs + cfg.station_working_cost_per_hour + cfg.station_repair_cost_per_hour
    if any(not np.isfinite(c) or c < 0 for c in cost_inputs):
        raise ValueError("Machine, working, and repair costs must be finite and non-negative.")
    if any(not 0 <= p <= 1 for p in cfg.station_defect_probabilities) or not 0 <= cfg.defect_probability <= 1:
        raise ValueError("Each station defect probability must be between 0 and 1.")
    # Validate distribution parameters before starting the event loop.
    sample_distribution(np.random.default_rng(1), cfg.arrival_distribution, cfg.arrival_mean,
                        cfg.arrival_std, cfg.arrival_min, cfg.arrival_max,
                        cfg.arrival_custom_values, cfg.arrival_custom_probabilities, "Arrival interval")
    for i, station in enumerate(STATIONS):
        sample_distribution(np.random.default_rng(1), cfg.station_distributions[i], means[i],
                            cfg.station_stds[i], cfg.station_uniform_min[i], cfg.station_uniform_max[i],
                            cfg.station_custom_values[i], cfg.station_custom_probabilities[i], f"{station} processing time")

    rng = np.random.default_rng(cfg.seed)
    events: list[tuple[float, int, str, dict[str, Any]]] = []
    seq = 0

    def schedule(t: float, kind: str, data: dict[str, Any]) -> None:
        nonlocal seq
        seq += 1
        heapq.heappush(events, (t, seq, kind, data))

    machines = [[{"busy": False, "down": False, "busy_time": 0.0,
                  "down_time": 0.0, "last_start": None, "completed": 0, "failures": 0,
                  "operation_id": 0, "current_product": None} for _ in range(count)] for count in cfg.station_machine_counts]
    queues = [[] for _ in STATIONS]
    products: dict[int, dict[str, Any]] = {}
    timeline: list[dict[str, Any]] = []
    product_id = arrivals = completed = scrapped = 0
    total_flow = 0.0
    queue_area = np.zeros(len(STATIONS), dtype=float)
    last_event_time = 0.0
    last_queue_lengths = np.zeros(len(STATIONS), dtype=float)

    def sample_arrival_interval() -> float:
        return sample_distribution(rng, cfg.arrival_distribution, cfg.arrival_mean, cfg.arrival_std,
                                   cfg.arrival_min, cfg.arrival_max, cfg.arrival_custom_values,
                                   cfg.arrival_custom_probabilities, "Arrival interval")

    def process_duration(station: int) -> float:
        mean = means[station]
        return sample_distribution(rng, cfg.station_distributions[station], mean, cfg.station_stds[station],
                                   cfg.station_uniform_min[station], cfg.station_uniform_max[station],
                                   cfg.station_custom_values[station], cfg.station_custom_probabilities[station],
                                   f"{STATIONS[station]} processing time")

    def dispatch_station(i: int, now: float) -> None:
        for machine_index, machine in enumerate(machines[i]):
            if not queues[i]:
                break
            if machine["busy"] or machine["down"]:
                continue
            pid = queues[i].pop(0)
            duration = process_duration(i)
            machine["busy"] = True
            machine["current_product"] = pid
            machine["last_start"] = now
            machine["operation_id"] += 1
            op_id = machine["operation_id"]
            schedule(now + duration, "finish", {"station": i, "machine": machine_index,
                    "product": pid, "duration": duration, "operation_id": op_id})
            mtbf = sample_reliability_distribution(rng, cfg.station_mtbf_distributions[i],
                    cfg.station_mtbf[i], cfg.station_mtbf_stds[i], cfg.station_mtbf_uniform_min[i],
                    cfg.station_mtbf_uniform_max[i], cfg.station_mtbf_custom_values[i],
                    cfg.station_mtbf_custom_probabilities[i], f"{STATIONS[i]} MTBF")
            schedule(now + mtbf, "failure", {"station": i, "machine": machine_index,
                    "operation_id": op_id})
            timeline.append({"Time": now, "Event": "Started", "Station": STATIONS[i],
                             "Machine": machine_index + 1, "Product": pid})

    schedule(sample_arrival_interval(), "arrival", {})
    while events:
        now, _, kind, data = heapq.heappop(events)
        if now > cfg.horizon:
            break
        queue_area += last_queue_lengths * (now - last_event_time)
        last_event_time = now

        if kind == "arrival":
            product_id += 1
            pid = product_id
            arrivals += 1
            products[pid] = {"arrival": now}
            queues[0].append(pid)
            timeline.append({"Time": now, "Event": "Arrived", "Station": "Input", "Product": pid})
            dispatch_station(0, now)
            next_arrival = now + sample_arrival_interval()
            if next_arrival <= cfg.horizon:
                schedule(next_arrival, "arrival", {})

        elif kind == "finish":
            i, pid, duration = data["station"], data["product"], data["duration"]
            machine = machines[i][data["machine"]]
            if not machine["busy"] or data["operation_id"] != machine["operation_id"]:
                continue
            machine["busy"] = False
            machine["current_product"] = None
            machine["busy_time"] += duration
            machine["completed"] += 1
            timeline.append({"Time": now, "Event": "Completed", "Station": STATIONS[i], "Product": pid})
            check_here = i == len(STATIONS) - 1
            defect_mean = cfg.station_defect_probabilities[i]
            # Preserve the legacy overall defect_probability setting for untouched defaults.
            if i == len(STATIONS) - 1 and cfg.station_defect_probabilities == (0.0, 0.0, 0.0, 0.04):
                defect_mean = cfg.defect_probability
            defect_probability = sample_reliability_distribution(rng, cfg.station_defect_distributions[i], defect_mean, cfg.station_defect_stds[i], cfg.station_defect_uniform_min[i], cfg.station_defect_uniform_max[i], cfg.station_defect_custom_values[i], cfg.station_defect_custom_probabilities[i], f"{STATIONS[i]} defect probability", bounded_probability=True) if check_here else 0.0
            is_defective = check_here and rng.random() < defect_probability
            if is_defective:
                scrapped += 1
                timeline.append({"Time": now, "Event": "Scrapped", "Station": STATIONS[i], "Product": pid})
                products.pop(pid, None)
            elif i == len(STATIONS) - 1:
                completed += 1
                total_flow += now - products[pid]["arrival"]
                timeline.append({"Time": now, "Event": "Finished", "Station": "Output", "Product": pid})
                products.pop(pid, None)
            else:
                queues[i + 1].append(pid)
                dispatch_station(i + 1, now)
            dispatch_station(i, now)

        elif kind == "failure":
            i = data["station"]
            machine = machines[i][data["machine"]]
            if machine["busy"] and not machine["down"] and data["operation_id"] == machine["operation_id"]:
                machine["down"] = True
                machine["busy"] = False
                interrupted_product = machine["current_product"]
                machine["current_product"] = None
                if interrupted_product is not None:
                    queues[i].insert(0, interrupted_product)
                machine["failures"] += 1
                if machine["last_start"] is not None:
                    machine["busy_time"] += max(0.0, now - machine["last_start"])
                repair = sample_reliability_distribution(rng, cfg.station_repair_distributions[i], cfg.station_repair_mean[i], cfg.station_repair_stds[i], cfg.station_repair_uniform_min[i], cfg.station_repair_uniform_max[i], cfg.station_repair_custom_values[i], cfg.station_repair_custom_probabilities[i], f"{STATIONS[i]} repair duration")
                schedule(now + repair, "repair", {"station": i, "machine": data["machine"], "repair": repair})
                timeline.append({"Time": now, "Event": "Breakdown", "Station": STATIONS[i], "Machine": data["machine"] + 1, "Product": interrupted_product})
                dispatch_station(i, now)

        elif kind == "repair":
            i = data["station"]
            machine = machines[i][data["machine"]]
            machine["down"] = False
            machine["down_time"] += data["repair"]
            timeline.append({"Time": now, "Event": "Repaired", "Station": STATIONS[i], "Machine": data["machine"] + 1, "Product": None})
            dispatch_station(i, now)

        last_queue_lengths = np.array([len(q) for q in queues], dtype=float)

    queue_area += last_queue_lengths * max(0.0, cfg.horizon - last_event_time)
    station_rows = []
    for i, name in enumerate(STATIONS):
        stage_machines = machines[i]
        busy_total = sum(m["busy_time"] for m in stage_machines)
        down_total = sum(m["down_time"] for m in stage_machines)
        failures_total = sum(m["failures"] for m in stage_machines)
        operations_total = sum(m["completed"] for m in stage_machines)
        count = len(stage_machines)
        machine_cost = count * cfg.station_machine_purchase_costs[i]
        working_cost = (busy_total / 60.0) * cfg.station_working_cost_per_hour[i]
        repair_cost = (down_total / 60.0) * cfg.station_repair_cost_per_hour[i]
        station_rows.append({"Station": name, "Machines": count,
                             "Machine purchase cost": machine_cost,
                             "Working cost": working_cost,
                             "Repair cost": repair_cost,
                             "Total cost": machine_cost + working_cost + repair_cost,
                             "Utilization (%)": min(100.0, busy_total / (cfg.horizon * count) * 100.0),
                             "Downtime (min)": min(cfg.horizon * count, down_total),
                             "Failures": failures_total, "Completed operations": operations_total,
                             "Average queue length": queue_area[i] / cfg.horizon})
    station_df = pd.DataFrame(station_rows)
    summary = {
        "Products arrived": arrivals, "Products completed": completed, "Products scrapped": scrapped,
        "Completion rate (%)": completed / arrivals * 100.0 if arrivals else 0.0,
        "Average flow time (min)": total_flow / completed if completed else 0.0,
        "WIP at horizon": len(products),
        "Throughput (products/hour)": completed / (cfg.horizon / 60.0),
        "Bottleneck station": str(station_df.sort_values("Average queue length", ascending=False).iloc[0]["Station"]),
        "Machine purchase cost": float(station_df["Machine purchase cost"].sum()),
        "Working cost": float(station_df["Working cost"].sum()),
        "Repair cost": float(station_df["Repair cost"].sum()),
        "Total operating and capital cost": float(station_df["Total cost"].sum()),
    }
    return pd.DataFrame(timeline).sort_values("Time").reset_index(drop=True), station_df, summary


def find_optimal_machine_counts(
    base: FactoryConfig, target_throughput: float, available_budget: float,
    available_hourly_budget: float, max_machines_per_stage: int | None = None,
    replications: int = 5,
    machine_ranges: tuple[tuple[int, int, int], ...] | None = None,
    progress_callback=None,
) -> tuple[pd.DataFrame, dict[str, Any] | None]:
    """Find the least-cost allocation meeting throughput and both budget limits."""
    from itertools import product
    if target_throughput <= 0:
        raise ValueError("Target throughput must be positive.")
    if not np.isfinite(available_budget) or available_budget < sum(base.station_machine_purchase_costs):
        raise ValueError("Available purchase budget must cover at least one machine at every station.")
    if not np.isfinite(available_hourly_budget) or available_hourly_budget < 0:
        raise ValueError("Available hourly manufacturing budget must be finite and non-negative.")
    if replications < 1:
        raise ValueError("At least one replication is required.")
    if max_machines_per_stage is None:
        cheapest_machine = min(base.station_machine_purchase_costs)
        max_machines_per_stage = int(available_budget // cheapest_machine)
    if max_machines_per_stage < 1:
        raise ValueError("Available budget is too low to allocate machines.")
    if machine_ranges is None:
        machine_ranges = tuple((1, max_machines_per_stage, 1) for _ in STATIONS)
    if len(machine_ranges) != len(STATIONS):
        raise ValueError("Provide a min/max/step range for every station.")
    search_ranges = []
    for low, high, step in machine_ranges:
        if low < 1 or high < low or step < 1:
            raise ValueError("Machine ranges require min >= 1, max >= min, and step >= 1.")
        search_ranges.append(range(low, high + 1, step))
    candidates = []
    seed = base.seed
    hours = base.horizon / 60.0
    total_allocations = int(np.prod([len(r) for r in search_ranges]))
    total_runs = total_allocations * replications
    completed_runs = 0
    for allocation in product(*search_ranges):
        purchase_cost = float(sum(n * cost for n, cost in zip(allocation, base.station_machine_purchase_costs)))
        if purchase_cost > available_budget:
            completed_runs += replications
            if progress_callback:
                progress_callback(completed_runs, total_runs)
            continue
        outcomes = []
        for rep in range(replications):
            run_cfg = FactoryConfig(**{**base.__dict__, "station_machine_counts": tuple(allocation),
                                       "seed": seed + rep})
            _, _, result = simulate_factory(run_cfg)
            outcomes.append(result)
            completed_runs += 1
            if progress_callback:
                progress_callback(completed_runs, total_runs)
        throughput = np.asarray([x["Throughput (products/hour)"] for x in outcomes], dtype=float)
        mean = float(throughput.mean())
        sd = float(throughput.std(ddof=1)) if replications > 1 else 0.0
        avg_working_cost = float(np.mean([x["Working cost"] for x in outcomes]))
        avg_repair_cost = float(np.mean([x["Repair cost"] for x in outcomes]))
        hourly_operating_cost = (avg_working_cost + avg_repair_cost) / hours
        avg_cost = purchase_cost + avg_working_cost + avg_repair_cost
        candidates.append({"Cutting machines": allocation[0], "Drilling machines": allocation[1],
                           "Assembly machines": allocation[2], "Inspection machines": allocation[3],
                           "Total machines": sum(allocation), "Machine purchase cost": purchase_cost,
                           "Mean working cost": avg_working_cost, "Mean repair cost": avg_repair_cost,
                           "Working + repair cost per hour": hourly_operating_cost,
                           "Mean throughput (products/hour)": mean, "Mean total cost": avg_cost,
                           "Std. dev. throughput": sd, "Target met": mean >= target_throughput,
                           "Purchase budget met": purchase_cost <= available_budget,
                           "Hourly budget met": hourly_operating_cost <= available_hourly_budget,
                           "All constraints met": mean >= target_throughput and hourly_operating_cost <= available_hourly_budget})
    results = pd.DataFrame(candidates)
    if results.empty:
        return results, None
    feasible = results[results["All constraints met"]].sort_values(
        ["Mean total cost", "Machine purchase cost", "Total machines", "Std. dev. throughput",
         "Mean throughput (products/hour)"],
        ascending=[True, True, True, True, False])
    if feasible.empty:
        return results.sort_values(["Mean throughput (products/hour)", "Working + repair cost per hour"],
                                   ascending=[False, True]).reset_index(drop=True), None
    recommendation = feasible.iloc[0].to_dict()
    return results.sort_values(["Mean total cost", "Machine purchase cost", "Total machines",
                                "Mean throughput (products/hour)"],
                               ascending=[True, True, True, False]).reset_index(drop=True), recommendation

def compare_factory_scenarios(base: FactoryConfig, scenarios: dict[str, FactoryConfig], replications: int = 20) -> pd.DataFrame:
    if replications < 1:
        raise ValueError("At least one replication is required.")
    rows = []
    for name, cfg in scenarios.items():
        metrics = []
        for rep in range(replications):
            run_cfg = FactoryConfig(**{**cfg.__dict__, "seed": base.seed + rep})
            _, _, result = simulate_factory(run_cfg)
            metrics.append(result)
        for key in ("Products completed", "Products scrapped", "Completion rate (%)",
                    "Average flow time (min)", "Throughput (products/hour)", "WIP at horizon"):
            values = [float(m[key]) for m in metrics]
            rows.append({"Scenario": name, "Metric": key, "Mean": float(np.mean(values)),
                         "Std. dev.": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0})
    return pd.DataFrame(rows)



def compare_factory_configurations(configurations: dict[str, FactoryConfig], replications: int = 30) -> pd.DataFrame:
    """Compare two or more complete factory configurations using matched replication seeds.

    Returns one row per configuration, including the configured inputs and the
    replication mean and sample standard deviation for each key performance metric.
    """
    if len(configurations) < 2:
        raise ValueError("Provide at least two factory configurations to compare.")
    if replications < 2:
        raise ValueError("Use at least two replications to calculate comparison variability.")

    metric_fields = (
        "Products arrived", "Products completed", "Products scrapped",
        "Completion rate (%)", "Average flow time (min)",
        "Throughput (products/hour)", "WIP at horizon",
    )
    input_fields = (
        "horizon", "arrival_distribution", "arrival_mean", "arrival_std",
        "arrival_min", "arrival_max", "arrival_custom_values",
        "arrival_custom_probabilities", "processing_distribution",
        "processing_cv", "processing_min", "processing_max",
        "processing_custom_values", "processing_custom_probabilities",
        "cutting_mean", "drilling_mean", "assembly_mean", "inspection_mean",
        "mtbf", "repair_mean", "defect_probability", "station_distributions", "station_stds",
        "station_uniform_min", "station_uniform_max", "station_custom_values",
        "station_custom_probabilities", "station_mtbf", "station_repair_mean",
        "station_defect_probabilities", "station_machine_counts", "station_mtbf_distributions", "station_mtbf_stds", "station_mtbf_uniform_min", "station_mtbf_uniform_max", "station_mtbf_custom_values", "station_mtbf_custom_probabilities", "station_repair_distributions", "station_repair_stds", "station_repair_uniform_min", "station_repair_uniform_max", "station_repair_custom_values", "station_repair_custom_probabilities", "station_defect_distributions", "station_defect_stds", "station_defect_uniform_min", "station_defect_uniform_max", "station_defect_custom_values", "station_defect_custom_probabilities", "station_machine_purchase_costs", "station_working_cost_per_hour", "station_repair_cost_per_hour",
    )
    rows = []
    seed_base = next(iter(configurations.values())).seed
    for name, cfg in configurations.items():
        rep_summaries = []
        for rep in range(replications):
            run_cfg = FactoryConfig(**{**cfg.__dict__, "seed": seed_base + rep})
            _, _, summary = simulate_factory(run_cfg)
            rep_summaries.append(summary)
        row = {"Configuration": name}
        for field in input_fields:
            row[field.replace("_", " ").title()] = getattr(cfg, field)
        for metric in metric_fields:
            values = np.asarray([summary[metric] for summary in rep_summaries], dtype=float)
            row[f"Mean {metric}"] = float(values.mean())
            row[f"Std. dev. {metric}"] = float(values.std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)
