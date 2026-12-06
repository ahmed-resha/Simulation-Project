from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

@dataclass
class Config:
    days: int = 180
    initial_stock: int = 100
    target_level: int = 120          # M: target inventory level
    review_interval: int = 7         # N: days between periodic reviews
    mean_daily_demand: float = 10.0
    demand_std: float = 3.0          # normal demand variation; Poisson is used for nonnegative counts
    lead_time_days: int = 3
    lead_time_variation: int = 1     # +/- days around mean lead time
    buffer_stock: int = 20
    ordering_cost: float = 40.0
    delivery_cost: float = 15.0
    holding_cost_per_unit_day: float = 0.15
    shortage_cost_per_unit: float = 8.0
    expiry_cost_per_unit: float = 2.0
    shelf_life_days: int = 60        # set to 0 to disable expiry
    seed: int = 42

def simulate(config: Config) -> Tuple[pd.DataFrame, Dict]:
    """Daily, stochastic periodic-review inventory simulation.

    Modeling conventions:
    - Demand is sampled from a Poisson distribution.
    - Orders are reviewed every N days and raise inventory position toward M.
    - Inventory position = on-hand + outstanding orders.
    - Supplier lead time is sampled uniformly around the configured mean.
    - Unmet demand is recorded as lost sales (not backordered).
    - Stock is managed FIFO for expiry accounting.
    """
    rng = np.random.default_rng(config.seed)
    on_hand_batches: List[List[int]] = []  # [quantity, age_in_days]
    if config.initial_stock > 0:
        on_hand_batches.append([int(config.initial_stock), 0])

    # arrival_day -> quantity; multiple orders can arrive on same day
    pipeline: Dict[int, int] = {}
    rows = []
    total_demand = total_fulfilled = total_shortage = 0
    total_ordering = total_delivery = total_holding = total_shortage_cost = total_expiry_cost = 0.0
    orders_placed = units_ordered = expired_units = 0
    stockout_days = 0
    max_inventory = config.initial_stock

    def on_hand():
        return sum(batch[0] for batch in on_hand_batches)

    for day in range(1, config.days + 1):
        # 1) Receive supplier deliveries at start of day
        received = pipeline.pop(day, 0)
        if received:
            on_hand_batches.append([received, 0])

        # 2) Generate and satisfy demand
        demand = int(rng.poisson(max(0.0, config.mean_daily_demand)))
        available = on_hand()
        fulfilled = min(available, demand)
        remaining_to_issue = fulfilled
        # FIFO issue: consume oldest stock first
        for batch in on_hand_batches:
            take = min(batch[0], remaining_to_issue)
            batch[0] -= take
            remaining_to_issue -= take
            if remaining_to_issue == 0:
                break
        on_hand_batches = [b for b in on_hand_batches if b[0] > 0]
        shortage = demand - fulfilled

        # 3) Daily costs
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

        # 4) Age remaining inventory and expire stock at end of day
        expired_today = 0
        if config.shelf_life_days > 0:
            for batch in on_hand_batches:
                batch[1] += 1
            kept = []
            for qty, age in on_hand_batches:
                if age >= config.shelf_life_days:
                    expired_today += qty
                else:
                    kept.append([qty, age])
            on_hand_batches = kept
        expiry_cost = expired_today * config.expiry_cost_per_unit
        total_expiry_cost += expiry_cost
        expired_units += expired_today

        # 5) Periodic review at end of each Nth day
        order_qty = 0
        inventory_position = on_hand() + sum(pipeline.values())
        if day % max(1, config.review_interval) == 0:
            # Lecture's order-up-to concept: Q_i = M - current inventory.
            # Outstanding orders are included here to avoid duplicate ordering.
            order_qty = max(0, int(config.target_level - inventory_position))
            if order_qty > 0:
                lt_low = max(0, config.lead_time_days - config.lead_time_variation)
                lt_high = max(lt_low, config.lead_time_days + config.lead_time_variation)
                lead_time = int(rng.integers(lt_low, lt_high + 1))
                arrival_day = day + lead_time
                if lead_time == 0:
                    # Immediate delivery: add the shipment to on-hand stock now.
                    on_hand_batches.append([order_qty, 0])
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
            "Order placed": order_qty, "Expired units": expired_today,
            "Holding cost": holding_cost, "Shortage cost": shortage_cost,
            "Expiry cost": expiry_cost
        })

    total_cost = total_ordering + total_delivery + total_holding + total_shortage_cost + total_expiry_cost
    service_level = (total_fulfilled / total_demand * 100) if total_demand else 100.0
    summary = {
        "Total cost": total_cost,
        "Ordering cost": total_ordering,
        "Delivery cost": total_delivery,
        "Holding cost": total_holding,
        "Shortage cost": total_shortage_cost,
        "Expiry cost": total_expiry_cost,
        "Orders placed": orders_placed,
        "Units ordered": units_ordered,
        "Total demand": total_demand,
        "Units fulfilled": total_fulfilled,
        "Unmet demand": total_shortage,
        "Service level (%)": service_level,
        "Stockout days": stockout_days,
        "Expired units": expired_units,
        "Average ending inventory": float(np.mean([r["On-hand inventory"] for r in rows])),
        "Maximum inventory position": max_inventory
    }
    return pd.DataFrame(rows), summary

def compare_policies(base: Config, target_levels: List[int], review_intervals: List[int],
                     replications: int = 20) -> pd.DataFrame:
    results = []
    for m in target_levels:
        for n in review_intervals:
            totals, service_levels, orders = [], [], []
            for rep in range(replications):
                cfg = Config(**{**base.__dict__, "target_level": int(m),
                                "review_interval": int(n), "seed": base.seed + rep})
                _, s = simulate(cfg)
                totals.append(s["Total cost"])
                service_levels.append(s["Service level (%)"])
                orders.append(s["Orders placed"])
            results.append({
                "Target M": m, "Review interval N": n,
                "Average total cost": float(np.mean(totals)),
                "Cost standard deviation": float(np.std(totals, ddof=1)) if len(totals) > 1 else 0.0,
                "Average service level (%)": float(np.mean(service_levels)),
                "Average orders": float(np.mean(orders))
            })
    return pd.DataFrame(results).sort_values("Average total cost").reset_index(drop=True)
