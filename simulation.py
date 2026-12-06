from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass
class Config:
    days: int = 180
    initial_stock: int = 100
    target_level: int = 120
    review_interval: int = 7

    # Customer-demand distribution
    demand_distribution: str = "Poisson"
    demand_mean: float = 10.0
    demand_std: float = 3.0
    demand_min: int = 0
    demand_max: int = 20
    demand_mode: int = 10

    # Supplier lead-time distribution (days)
    lead_time_distribution: str = "Uniform"
    lead_time_mean: float = 3.0
    lead_time_std: float = 1.0
    lead_time_min: int = 2
    lead_time_max: int = 4
    lead_time_mode: int = 3

    buffer_stock: int = 20
    ordering_cost: float = 40.0
    delivery_cost: float = 15.0
    holding_cost_per_unit_day: float = 0.15
    shortage_cost_per_unit: float = 8.0
    expiry_cost_per_unit: float = 2.0
    shelf_life_days: int = 60
    seed: int = 42


def sample_demand(rng: np.random.Generator, cfg: Config) -> int:
    """Sample one nonnegative integer demand value from the selected distribution."""
    dist = cfg.demand_distribution.lower()
    if dist == "poisson":
        value = rng.poisson(max(0.0, cfg.demand_mean))
    elif dist == "normal":
        value = round(rng.normal(cfg.demand_mean, max(0.0, cfg.demand_std)))
    elif dist == "uniform":
        low = max(0, int(cfg.demand_min))
        high = max(low, int(cfg.demand_max))
        value = rng.integers(low, high + 1)
    elif dist == "triangular":
        low = max(0.0, float(cfg.demand_min))
        high = max(low, float(cfg.demand_max))
        mode = float(np.clip(cfg.demand_mode, low, high))
        value = round(rng.triangular(low, mode, high)) if high > low else int(low)
    elif dist == "exponential":
        value = round(rng.exponential(max(0.0, cfg.demand_mean)))
    else:
        raise ValueError(f"Unsupported demand distribution: {cfg.demand_distribution}")
    return max(0, int(value))


def sample_lead_time(rng: np.random.Generator, cfg: Config) -> int:
    """Sample a nonnegative integer supplier lead time in days."""
    dist = cfg.lead_time_distribution.lower()
    if dist == "constant":
        value = round(cfg.lead_time_mean)
    elif dist == "uniform":
        low = max(0, int(cfg.lead_time_min))
        high = max(low, int(cfg.lead_time_max))
        value = rng.integers(low, high + 1)
    elif dist == "normal":
        value = round(rng.normal(cfg.lead_time_mean, max(0.0, cfg.lead_time_std)))
    elif dist == "triangular":
        low = max(0.0, float(cfg.lead_time_min))
        high = max(low, float(cfg.lead_time_max))
        mode = float(np.clip(cfg.lead_time_mode, low, high))
        value = round(rng.triangular(low, mode, high)) if high > low else int(low)
    else:
        raise ValueError(f"Unsupported lead-time distribution: {cfg.lead_time_distribution}")
    return max(0, int(value))


def simulate(config: Config) -> Tuple[pd.DataFrame, Dict]:
    """Daily stochastic periodic-review inventory simulation."""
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
        for batch in batches:  # FIFO issue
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
                     replications: int = 20) -> pd.DataFrame:
    results = []
    for m in target_levels:
        for n in review_intervals:
            totals, service_levels, orders = [], [], []
            for rep in range(replications):
                cfg = Config(**{
                    **base.__dict__, "target_level": int(m),
                    "review_interval": int(n), "seed": base.seed + rep,
                })
                _, summary = simulate(cfg)
                totals.append(summary["Total cost"])
                service_levels.append(summary["Service level (%)"])
                orders.append(summary["Orders placed"])
            results.append({
                "Target M": m, "Review interval N": n,
                "Average total cost": float(np.mean(totals)),
                "Cost standard deviation": float(np.std(totals, ddof=1)) if len(totals) > 1 else 0.0,
                "Average service level (%)": float(np.mean(service_levels)),
                "Average orders": float(np.mean(orders)),
            })
    return pd.DataFrame(results).sort_values("Average total cost").reset_index(drop=True)
