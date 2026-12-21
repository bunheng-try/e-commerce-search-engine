"""Stages 4-5: product comparison and purchase recommendations (owner: Ki Arifin)."""
import re
from collections import Counter

from .text import tokenize

MISSING = "Not specified"
POOL_SIZE = 30
POOL_MIN_SCORE = 0.6

NUMERIC_SPECS = {
    "Battery Capacity": "mah", "RAM": "gb", "Memory": "gb", "Storage": "gb", "Wireless Speed": "mbps",
    "Number of USB Ports": "", "Number of LAN ports": "", "Number of Antennae": "",
    "Power Output": "w", "Speed": "ghz", "Water Resistance Depth": "m",
    "Number Of Cells": "",
}
FEATURE_SPECS = ("Water Resistant", "Scratch Resistant", "Chronograph", "Luminous",
                 "Date Display", "Alarm Clock", "Calendar", "Removable Insole", "LED Indicator")

VALUE_WEIGHTS = {"price": 0.4, "specifications": 0.3, "discount": 0.15, "rating": 0.15}


def warranty_months(specs: dict) -> float | None:
    text = specs.get("Warranty Summary", "").lower()
    match = re.search(r"(\d+)\s*-?\s*(year|yr|month|day)", text)
    if match:
        return int(match[1]) * {"year": 12, "yr": 12, "month": 1, "day": 1 / 30}[match[2]]
    return 0.0 if "no warranty" in text else None


def processor_tier(specs: dict) -> float | None:
    """3, 5, 7 or 9 from names such as Core i7, Core Ultra 5 or Ryzen 7."""
    match = re.search(r"\b(?:core(?: ultra)?|ryzen(?: ai)?)\s*i?([3579])\b", specs.get("Processor", "").lower())
    return float(match[1]) if match else None


def numeric_attributes(product: dict) -> dict[str, float]:
    """Comparable numbers found in a product's specifications."""
    specs, found = product["specifications"], {}
    for name, unit in NUMERIC_SPECS.items():
        match = re.search(rf"(\d+(?:\.\d+)?)\s*{unit}", specs.get(name, "").lower())
        if match:
            found[name] = float(match[1])
    match = re.search(r"(\d+(?:\.\d+)?)\s*(gb|tb)", specs.get("Storage", "").lower())
    if match:
        found["Storage"] = float(match[1]) * (1024 if match[2] == "tb" else 1)
    tier = processor_tier(specs)
    if tier:
        found["Processor"] = tier
    for name in FEATURE_SPECS:
        value = specs.get(name, "").lower()
        if value.startswith(("yes", "no")):
            found[name] = float(value.startswith("yes"))
    months = warranty_months(specs)
    if months is not None:
        found["Warranty"] = months
    return found


def spec_scores(pool: list[dict]) -> tuple[list[float], list[str]]:
    """Score 0-1 per product, and the attributes that decided it."""
    values = [numeric_attributes(p) for p in pool]
    names = []
    for name in dict.fromkeys(n for v in values for n in v):
        column = [v.get(name, 0.0) for v in values]
        if max(column) > min(column) and sum(name in v for v in values) * 2 >= len(pool):
            names.append(name)
    top = {n: max(v.get(n, 0.0) for v in values) for n in names}
    most = max((len(p["specifications"]) for p in pool), default=0) or 1
    scores = []
    for product, v in zip(pool, values):
        complete = len(product["specifications"]) / most
        if names:
            rated = [n for n in names if n in v or n != "Processor"] or names
            quality = sum(v.get(n, 0.0) / top[n] for n in rated) / len(rated)
            scores.append(0.7 * quality + 0.3 * complete)
        else:
            scores.append(complete)
    return scores, names


def discount(product: dict) -> float:
    return 1 - product["price"] / product["retail_price"]


def value_scores(pool: list[dict], specs: list[float]) -> list[float]:
    prices = [p["price"] for p in pool]
    low, span = min(prices), (max(prices) - min(prices)) or 1.0
    out = []
    for product, spec in zip(pool, specs):
        parts = {"price": 1 - (product["price"] - low) / span,
                 "specifications": spec, "discount": discount(product)}
        if product["rating"] is not None:
            parts["rating"] = product["rating"] / 5
        total = sum(VALUE_WEIGHTS[k] for k in parts)
        out.append(sum(VALUE_WEIGHTS[k] * v for k, v in parts.items()) / total)
    return out


def candidate_pool(results: list[dict], shown: int = 5) -> list[dict]:
    """Results that answer the query and are the same kind of product."""
    if not results:
        return []
    weight: Counter = Counter()
    for product in results[:shown]:
        weight[product["category"]] += product["score"]
    category = weight.most_common(1)[0][0]
    floor = results[0]["score"] * POOL_MIN_SCORE
    return [p for p in results[:POOL_SIZE] if p["category"] == category and p["score"] >= floor]


def recommend(results: list[dict], pool: list[dict] | None = None) -> dict[str, dict]:
    """{'cheapest' | 'best_specs' | 'best_value': {'product', 'reason'}}"""
    pool = pool or candidate_pool(results)
    if not pool:
        return {}
    specs, names = spec_scores(pool)
    values = value_scores(pool, specs)
    n = len(pool)
    cheapest = min(range(n), key=lambda i: (pool[i]["price"], i))
    best_spec = max(range(n), key=lambda i: (specs[i], -i))
    best_value = max(range(n), key=lambda i: (values[i], -i))
    scope = f"{n} matching products in {pool[0]['category']}" if n > 1 else "the only close match"
    if names:
        own = numeric_attributes(pool[best_spec])
        lead = [x for x in names if own.get(x, 0) > 0][:3]
        spec_reason = f"Strongest on {', '.join(lead)} among {scope}" if lead else \
            f"Highest specification score among {scope}"
    else:
        spec_reason = (f"Most complete specifications ({len(pool[best_spec]['specifications'])} listed) "
                       f"among {scope}; no measurable specs to rank")
    why = [f"{discount(pool[best_value]):.0%} off"] if discount(pool[best_value]) >= 0.01 else []
    if pool[best_value]["rating"] is not None:
        why.append(f"rated {pool[best_value]['rating']:g}/5")
    value_reason = f"Best balance of price, specifications and discount among {scope}"
    return {
        "cheapest": {"product": pool[cheapest], "reason": f"Lowest price among {scope}"},
        "best_specs": {"product": pool[best_spec], "reason": spec_reason},
        "best_value": {"product": pool[best_value],
                       "reason": value_reason + (f" ({', '.join(why)})" if why else "")},
    }


def alternatives(product: dict, catalogue: list[dict], exclude: set[str] = frozenset(),
                 limit: int = 5) -> list[dict]:
    """Similar products from the same category: similar attributes and price,"""
    title = set(tokenize(product["title"])) - set(tokenize(product["brand"]))
    specs = {(k, v.lower()) for k, v in product["specifications"].items()}
    scored = []
    for other in catalogue:
        if (other["category"] != product["category"] or other["product_id"] == product["product_id"]
                or other["product_id"] in exclude):
            continue
        words = set(tokenize(other["title"])) - set(tokenize(other["brand"]))
        other_specs = {(k, v.lower()) for k, v in other["specifications"].items()}
        similarity = len(title & words) / (len(title | words) or 1)
        shared = len(specs & other_specs) / (len(specs | other_specs) or 1)
        price = min(product["price"], other["price"]) / max(product["price"], other["price"])
        scored.append((0.35 * similarity + 0.25 * shared + 0.3 * price
                       + 0.1 * (other["brand"] != product["brand"]), other))
    scored.sort(key=lambda x: (-x[0], x[1]["product_id"]))
    return [p for _, p in scored[:limit]]


def compare(products: list[dict]) -> list[tuple[str, list[str]]]:
    """Comparison table as (attribute, one value per product)."""
    coverage = Counter(k for p in products for k in p["specifications"])
    rows = [
        ("Brand", [p["brand"] for p in products]),
        ("Category", [p["category"] for p in products]),
        ("Discount", [f"{discount(p):.0%}" if discount(p) >= 0.005 else "None" for p in products]),
        ("Rating", [f"{p['rating']:g} / 5" if p["rating"] is not None else "Not rated" for p in products]),
    ]
    for name, _ in sorted(coverage.items(), key=lambda x: (-x[1], x[0].lower())):
        rows.append((name, [p["specifications"].get(name, MISSING) for p in products]))
    return rows
