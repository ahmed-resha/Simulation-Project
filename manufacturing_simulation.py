from __future__ import annotations

from dataclasses import dataclass
import heapq
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FactoryConfig:
    horizon: float = 480.0
    arrival_mean: float = 5.0
    cutting_mean: float = 3.0
    drilling_mean: float = 4.0
    assembly_mean: float = 5.0
    inspection_mean: float = 2.0
    processing_cv: float = 0.20
    mtbf: float = 240.0
    repair_mean: float = 20.0
    defect_probability: float = 0.04
    seed: int = 42


STATIONS = ("Cutting", "Drilling", "Assembly", "Inspection")


def _positive_normal(rng: np.random.Generator, mean: float, cv: float) -> float:
    if cv <= 0:
        return max(0.01, mean)
    return max(0.01, float(rng.normal(mean, mean * cv)))


def simulate_factory(cfg: FactoryConfig) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run a finite-horizon, event-driven, four-stage production line.

    Arrivals are Poisson (exponential inter-arrival times); processing durations
    are positive-normal and failure/repair intervals are exponential. Each station
    has one machine and a FIFO queue. A failed operation restarts after repair.
    Products failing final inspection are scrapped.
    """
    if cfg.horizon <= 0 or cfg.arrival_mean <= 0:
        raise ValueError("Horizon and mean inter-arrival time must be positive.")
    means = [cfg.cutting_mean, cfg.drilling_mean, cfg.assembly_mean, cfg.inspection_mean]
    if any(x <= 0 for x in means) or cfg.mtbf <= 0 or cfg.repair_mean <= 0:
        raise ValueError("Processing, MTBF, and repair means must be positive.")
    if not 0 <= cfg.defect_probability <= 1 or cfg.processing_cv < 0:
        raise ValueError("Defect probability must be 0–1 and processing CV non-negative.")

    rng = np.random.default_rng(cfg.seed)
    events: list[tuple[float, int, str, dict[str, Any]]] = []
    seq = 0

    def schedule(t: float, kind: str, data: dict[str, Any]) -> None:
        nonlocal seq
        seq += 1
        heapq.heappush(events, (t, seq, kind, data))

    machines = [{"busy": False, "down": False, "queue": [], "busy_time": 0.0,
                 "down_time": 0.0, "last_start": None, "completed": 0, "failures": 0,
                 "operation_id": 0}
                for _ in STATIONS]
    products: dict[int, dict[str, Any]] = {}
    timeline: list[dict[str, Any]] = []
    product_id = 0
    arrivals = completed = scrapped = 0
    total_flow = 0.0
    queue_area = np.zeros(len(STATIONS), dtype=float)
    last_event_time = 0.0
    last_queue_lengths = np.zeros(len(STATIONS), dtype=float)

    def process_duration(station: int) -> float:
        return _positive_normal(rng, means[station], cfg.processing_cv)

    def start_machine(i: int, now: float) -> None:
        machine = machines[i]
        if machine["busy"] or machine["down"] or not machine["queue"]:
            return
        pid = machine["queue"].pop(0)
        duration = process_duration(i)
        machine["busy"] = True
        machine["last_start"] = now
        machine["operation_id"] += 1
        op_id = machine["operation_id"]
        schedule(now + duration, "finish", {"station": i, "product": pid, "duration": duration, "operation_id": op_id})
        schedule(now + float(rng.exponential(cfg.mtbf)), "failure", {"station": i, "operation_id": op_id})
        timeline.append({"Time": now, "Event": "Started", "Station": STATIONS[i], "Product": pid})

    schedule(float(rng.exponential(cfg.arrival_mean)), "arrival", {})
    while events:
        now, _, kind, data = heapq.heappop(events)
        if now > cfg.horizon:
            break
        elapsed = now - last_event_time
        queue_area += last_queue_lengths * elapsed
        last_event_time = now

        if kind == "arrival":
            product_id += 1
            pid = product_id
            arrivals += 1
            products[pid] = {"arrival": now}
            machines[0]["queue"].append(pid)
            timeline.append({"Time": now, "Event": "Arrived", "Station": "Input", "Product": pid})
            start_machine(0, now)
            next_arrival = now + float(rng.exponential(cfg.arrival_mean))
            if next_arrival <= cfg.horizon:
                schedule(next_arrival, "arrival", {})

        elif kind == "finish":
            i, pid, duration = data["station"], data["product"], data["duration"]
            machine = machines[i]
            if not machine["busy"] or data["operation_id"] != machine["operation_id"]:
                continue
            machine["busy"] = False
            machine["busy_time"] += duration
            machine["completed"] += 1
            timeline.append({"Time": now, "Event": "Completed", "Station": STATIONS[i], "Product": pid})
            if i == len(STATIONS) - 1:
                if rng.random() < cfg.defect_probability:
                    scrapped += 1
                    timeline.append({"Time": now, "Event": "Scrapped", "Station": "Output", "Product": pid})
                else:
                    completed += 1
                    total_flow += now - products[pid]["arrival"]
                    timeline.append({"Time": now, "Event": "Finished", "Station": "Output", "Product": pid})
                products.pop(pid, None)
            else:
                machines[i + 1]["queue"].append(pid)
                start_machine(i + 1, now)
            start_machine(i, now)

        elif kind == "failure":
            i = data["station"]
            machine = machines[i]
            if machine["busy"] and not machine["down"] and data["operation_id"] == machine["operation_id"]:
                machine["down"] = True
                machine["busy"] = False
                machine["failures"] += 1
                if machine["last_start"] is not None:
                    machine["busy_time"] += max(0.0, now - machine["last_start"])
                repair = float(rng.exponential(cfg.repair_mean))
                schedule(now + repair, "repair", {"station": i, "repair": repair})
                timeline.append({"Time": now, "Event": "Breakdown", "Station": STATIONS[i], "Product": None})

        elif kind == "repair":
            i = data["station"]
            machine = machines[i]
            machine["down"] = False
            machine["down_time"] += data["repair"]
            timeline.append({"Time": now, "Event": "Repaired", "Station": STATIONS[i], "Product": None})
            start_machine(i, now)

        last_queue_lengths = np.array([len(m["queue"]) for m in machines], dtype=float)

    queue_area += last_queue_lengths * max(0.0, cfg.horizon - last_event_time)
    station_rows = []
    for i, name in enumerate(STATIONS):
        m = machines[i]
        station_rows.append({
            "Station": name,
            "Utilization (%)": min(100.0, m["busy_time"] / cfg.horizon * 100.0),
            "Downtime (min)": min(cfg.horizon, m["down_time"]),
            "Failures": m["failures"],
            "Completed operations": m["completed"],
            "Average queue length": queue_area[i] / cfg.horizon,
        })
    station_df = pd.DataFrame(station_rows)
    avg_flow = total_flow / completed if completed else 0.0
    summary = {
        "Products arrived": arrivals,
        "Products completed": completed,
        "Products scrapped": scrapped,
        "Completion rate (%)": completed / arrivals * 100.0 if arrivals else 0.0,
        "Average flow time (min)": avg_flow,
        "WIP at horizon": len(products),
        "Throughput (products/hour)": completed / (cfg.horizon / 60.0),
        "Bottleneck station": str(station_df.sort_values("Average queue length", ascending=False).iloc[0]["Station"]),
    }
    return pd.DataFrame(timeline).sort_values("Time").reset_index(drop=True), station_df, summary


def compare_factory_scenarios(base: FactoryConfig, scenarios: dict[str, FactoryConfig], replications: int = 20) -> pd.DataFrame:
    if replications < 1:
        raise ValueError("At least one replication is required.")
    rows = []
    for name, cfg in scenarios.items():
        metrics: list[dict[str, Any]] = []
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
