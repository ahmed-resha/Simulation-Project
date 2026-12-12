from dataclasses import dataclass
from statistics import NormalDist
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd


@dataclass
class Config:
    days: int = 180
    initial_stock: int = 100
    target_level: int = 120
    review_interval: int = 7
    demand_distribution: str = "Normal"
    demand_mean: float = 10.0
    demand_std: float = 3.0
    demand_min: int = 2
    demand_max: int = 18
    demand_custom_values: Tuple[int, ...] = (5, 10, 15, 20)
    demand_custom_probabilities: Tuple[float, ...] = (0.1, 0.4, 0.4, 0.1)
    lead_time_distribution: str = "Normal"
    lead_time_mean: float = 3.0
    lead_time_std: float = 1.0
    lead_time_min: int = 1
    lead_time_max: int = 5
    lead_time_custom_values: Tuple[int, ...] = (1, 2, 3, 4, 5)
    lead_time_custom_probabilities: Tuple[float, ...] = (0.1, 0.2, 0.4, 0.2, 0.1)
    ordering_cost: float = 40.0
    delivery_cost: float = 15.0
    holding_cost_per_unit_day: float = 0.15
    shortage_cost_per_unit: float = 8.0
    expiry_cost_per_unit: float = 2.0
    shelf_life_days: int = 60
    seed: int = 42


def _validate_custom(values, probabilities, label):
    if len(values) == 0 or len(values) != len(probabilities):
        raise ValueError(f"{label}: enter the same non-zero number of values and probabilities.")
    if any(not np.isfinite(v) or int(v) != v or v < 0 for v in values):
        raise ValueError(f"{label}: custom values must be non-negative whole numbers.")
    if any(not np.isfinite(p) or p < 0 for p in probabilities) or sum(probabilities) <= 0:
        raise ValueError(f"{label}: probabilities must be non-negative and have a positive sum.")


def _sample_integer(rng, distribution, mean, std, minimum, maximum,
                    custom_values, custom_probabilities, label):
    dist = distribution.lower()
    if dist == "fixed":
        if not np.isfinite(mean) or mean < 0 or int(mean) != mean:
            raise ValueError(f"{label}: Fixed value must be a non-negative whole number.")
        value = int(mean)
    elif dist == "normal":
        value = round(rng.normal(mean, max(0.0, std)))
    elif dist == "uniform":
        low, high = int(minimum), int(maximum)
        if low < 0 or high < low:
            raise ValueError(f"{label}: Uniform minimum must be non-negative and maximum >= minimum.")
        value = rng.integers(low, high + 1)
    elif dist == "custom":
        _validate_custom(custom_values, custom_probabilities, label)
        probabilities = np.asarray(custom_probabilities, dtype=float)
        probabilities /= probabilities.sum()
        value = rng.choice(np.asarray(custom_values, dtype=int), p=probabilities)
    else:
        raise ValueError(f"{label} distribution must be Fixed, Normal, Uniform, or Custom.")
    return max(0, int(value))


def sample_demand(rng: np.random.Generator, cfg: Config) -> int:
    return _sample_integer(rng, cfg.demand_distribution, cfg.demand_mean,
        cfg.demand_std, cfg.demand_min, cfg.demand_max,
        cfg.demand_custom_values, cfg.demand_custom_probabilities, "Demand")


def sample_lead_time(rng: np.random.Generator, cfg: Config) -> int:
    return _sample_integer(rng, cfg.lead_time_distribution, cfg.lead_time_mean,
        cfg.lead_time_std, cfg.lead_time_min, cfg.lead_time_max,
        cfg.lead_time_custom_values, cfg.lead_time_custom_probabilities, "Lead-time")


def distribution_profile(distribution: str, mean: float, std: float,
                         minimum: int, maximum: int,
                         custom_values=(), custom_probabilities=()) -> pd.DataFrame:
    """Exact discrete PMF after applying the simulator's integer sampling rules."""
    dist = distribution.lower()
    if dist == "fixed":
        if not np.isfinite(mean) or mean < 0 or int(mean) != mean:
            raise ValueError("Fixed value must be a non-negative whole number.")
        values = np.array([int(mean)], dtype=int)
        probabilities = np.array([1.0])
    elif dist == "uniform":
        low, high = int(minimum), int(maximum)
        if low < 0 or high < low:
            raise ValueError("Uniform minimum must be non-negative and maximum >= minimum.")
        values = np.arange(low, high + 1, dtype=int)
        probabilities = np.full(len(values), 1.0 / len(values))
    elif dist == "normal":
        if std < 0:
            raise ValueError("Normal standard deviation cannot be negative.")
        if std == 0:
            values = np.array([max(0, int(round(mean)))], dtype=int)
            probabilities = np.array([1.0])
        else:
            normal = NormalDist(mu=float(mean), sigma=float(std))
            upper = max(0, int(np.ceil(mean + 6 * std)))
            values = np.arange(0, upper + 1, dtype=int)
            probabilities = np.zeros(len(values), dtype=float)
            probabilities[0] = normal.cdf(0.5)
            for k in values[1:]:
                probabilities[k] = normal.cdf(k + 0.5) - normal.cdf(k - 0.5)
            probabilities /= probabilities.sum()
    elif dist == "custom":
        _validate_custom(custom_values, custom_probabilities, "Custom distribution")
        values = np.asarray(custom_values, dtype=int)
        probabilities = np.asarray(custom_probabilities, dtype=float)
        probabilities /= probabilities.sum()
    else:
        raise ValueError("Distribution must be Fixed, Normal, Uniform, or Custom.")
    return pd.DataFrame({"Value": values, "Theoretical probability": probabilities})


def simulate(config: Config) -> Tuple[pd.DataFrame, Dict]:
    # Validate custom inputs before consuming random numbers.
    if config.demand_distribution.lower() == "custom":
        _validate_custom(config.demand_custom_values, config.demand_custom_probabilities, "Demand")
    if config.lead_time_distribution.lower() == "custom":
        _validate_custom(config.lead_time_custom_values, config.lead_time_custom_probabilities, "Lead-time")
    rng = np.random.default_rng(config.seed)
    batches: List[List[int]] = []
    if config.initial_stock > 0:
        batches.append([int(config.initial_stock), 0])
    pipeline: Dict[int, int] = {}
    rows = []
    total_demand = total_fulfilled = total_shortage = 0
    total_ordering = total_delivery = total_holding = total_shortage_cost = total_expiry_cost = 0.0
    orders_placed = units_ordered = expired_units = stockout_days = 0
    sampled_lead_times = []
    max_inventory = config.initial_stock

    def on_hand():
        return sum(batch[0] for batch in batches)

    for day in range(1, config.days + 1):
        received = pipeline.pop(day, 0)
        if received:
            batches.append([received, 0])
        demand = sample_demand(rng, config)
        fulfilled = min(on_hand(), demand)
        remaining = fulfilled
        for batch in batches:
            take = min(batch[0], remaining)
            batch[0] -= take
            remaining -= take
            if remaining == 0:
                break
        batches = [batch for batch in batches if batch[0] > 0]
        shortage = demand - fulfilled

        current = on_hand()
        holding_cost = current * config.holding_cost_per_unit_day
        shortage_cost = shortage * config.shortage_cost_per_unit
        total_holding += holding_cost
        total_shortage_cost += shortage_cost
        total_demand += demand
        total_fulfilled += fulfilled
        total_shortage += shortage
        if shortage > 0:
            stockout_days += 1

        expired_today = 0
        if config.shelf_life_days > 0:
            for batch in batches:
                batch[1] += 1
            kept = []
            for qty, age in batches:
                if age >= config.shelf_life_days:
                    expired_today += qty
                else:
                    kept.append([qty, age])
            batches = kept
        expiry_cost = expired_today * config.expiry_cost_per_unit
        total_expiry_cost += expiry_cost
        expired_units += expired_today

        order_qty = 0
        lead_time_sampled = np.nan
        inventory_position = on_hand() + sum(pipeline.values())
        if day % max(1, config.review_interval) == 0:
            order_qty = max(0, int(config.target_level - inventory_position))
            if order_qty > 0:
                lead_time = sample_lead_time(rng, config)
                lead_time_sampled = lead_time
                sampled_lead_times.append(lead_time)
                arrival_day = day + lead_time
                if lead_time == 0:
                    batches.append([order_qty, 0])
                elif arrival_day <= config.days:
                    pipeline[arrival_day] = pipeline.get(arrival_day, 0) + order_qty
                orders_placed += 1
                units_ordered += order_qty
                total_ordering += config.ordering_cost
                total_delivery += config.delivery_cost

        max_inventory = max(max_inventory, on_hand() + sum(pipeline.values()))
        rows.append({
            "Day": day, "Demand": demand, "Fulfilled": fulfilled,
            "Unmet demand": shortage, "Received": received,
            "On-hand inventory": on_hand(), "On-order inventory": sum(pipeline.values()),
            "Inventory position": on_hand() + sum(pipeline.values()),
            "Order placed": order_qty, "Sampled lead time (days)": lead_time_sampled,
            "Expired units": expired_today, "Holding cost": holding_cost,
            "Shortage cost": shortage_cost, "Expiry cost": expiry_cost,
        })

    total_cost = total_ordering + total_delivery + total_holding + total_shortage_cost + total_expiry_cost
    service_level = total_fulfilled / total_demand * 100 if total_demand else 100.0
    summary = {
        "Total cost": total_cost, "Ordering cost": total_ordering,
        "Delivery cost": total_delivery, "Holding cost": total_holding,
        "Shortage cost": total_shortage_cost, "Expiry cost": total_expiry_cost,
        "Orders placed": orders_placed, "Units ordered": units_ordered,
        "Total demand": total_demand, "Units fulfilled": total_fulfilled,
        "Unmet demand": total_shortage, "Service level (%)": service_level,
        "Stockout days": stockout_days, "Expired units": expired_units,
        "Average ending inventory": float(np.mean([r["On-hand inventory"] for r in rows])),
        "Maximum inventory position": max_inventory,
        "Average sampled lead time (days)": float(np.mean(sampled_lead_times)) if sampled_lead_times else 0.0,
    }
    return pd.DataFrame(rows), summary


def compare_policies(base: Config, target_levels: List[int], review_intervals: List[int],
                     replications: int = 20, progress_callback=None) -> pd.DataFrame:
    results = []
    total_runs = len(target_levels) * len(review_intervals) * replications
    completed_runs = 0
    for m in target_levels:
        for n in review_intervals:
            totals, service_levels, orders = [], [], []
            for rep in range(replications):
                cfg = Config(**{**base.__dict__, "target_level": int(m),
                    "review_interval": int(n), "seed": base.seed + rep})
                _, summary = simulate(cfg)
                totals.append(summary["Total cost"])
                service_levels.append(summary["Service level (%)"])
                orders.append(summary["Orders placed"])
                completed_runs += 1
                if progress_callback:
                    progress_callback(completed_runs, total_runs)
            results.append({
                "Target M": m, "Review interval N": n,
                "Average total cost": float(np.mean(totals)),
                "Cost standard deviation": float(np.std(totals, ddof=1)) if len(totals) > 1 else 0.0,
                "Average service level (%)": float(np.mean(service_levels)),
                "Average orders": float(np.mean(orders)),
            })
    return pd.DataFrame(results).sort_values("Average total cost").reset_index(drop=True)
