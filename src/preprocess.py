"""Stage 1: data ingestion and cleaning (owner: Sorn Leang)."""
import csv
import html
import json
import re
from collections import Counter

from .config import BDT_PER_USD, CLEAN_JSON, DEVICES_CSV, INR_PER_USD, RAW_CSV
from .text import normalise, strip_boilerplate

DEPARTMENTS = {
    "Mobiles & Accessories": "Electronics",
    "Computers": "Electronics",
    "Cameras & Accessories": "Electronics",
    "Gaming": "Electronics",
    "Home Entertainment": "Electronics",
    "Watches": "Electronics",
    "Health & Personal Care Appliances": "Electronics",
    "Footwear": "Footwear",
    "Clothing": "Apparel",
}

EXCLUDED = re.compile(
    r"lingerie|inner ?wear|sports bras|^fabric$|dress materials|vaping", re.I
)

SPEC_ALIASES = {
    "color": "Color", "shade": "Color",
    "model id": "Model ID", "model number": "Model ID", "style code": "Model ID",
    "part number": "Model ID",
    "designed for": "Designed For", "suitable for": "Designed For",
    "in the box": "In the Box", "sales package": "In the Box",
    "number of contents in sales package": "Pack Size",
    "output power": "Power Output", "upper material": "Outer Material",
}
EMPTY = {"", "na", "n/a", "none", "null", "nan", "-", "not applicable"}

DESCRIPTORS = frozenset(
    """men mens women womens woman man boy boys girl girls kid kids baby unisex couple
    analog digital solid printed striped checkered plain floral graphic self embroidered
    casual formal party sports running walking canvas leather cotton silk denim woven
    full half sleeve sleeveless round v neck slim fit regular black white blue red green
    pink brown grey gray beige yellow purple orange gold silver maroon navy multicolor tan
    shoes shoe boots sandals heels flats bellies wedges loafers sneakers slippers watch
    watches shirt tshirt top dress kurta kurti saree jeans trousers jacket sweater
    sweatshirt shorts skirt leggings tie cap socks combo pack set of and for with the
    stylish fashion designer new trendy elegant genuine premium classic""".split()
)


def parse_levels(raw: str) -> list[str]:
    try:
        return [p.strip() for p in json.loads(raw)[0].split(">>") if p.strip()]
    except (ValueError, IndexError, TypeError):
        return []


def parse_price(raw: str) -> float | None:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def parse_rating(*raws: str) -> float | None:
    for raw in raws:
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if 0 < value <= 5:
            return value
    return None


def parse_specs(raw: str) -> dict[str, str]:
    """The source is a Ruby hash: {"product_specification"=>[{"key"=>..., "value"=>...}]}"""
    try:
        items = json.loads((raw or "").replace('"=>', '":'))["product_specification"]
    except (ValueError, KeyError, TypeError):
        return {}
    if isinstance(items, dict):
        items = [items]
    specs: dict[str, str] = {}
    for item in items or []:
        key = clean_space(str(item.get("key", "")))
        value = clean_space(str(item.get("value", "")))
        if key.lower() in EMPTY or value.lower() in EMPTY:
            continue
        key = SPEC_ALIASES.get(key.lower(), key)
        if key == "Capacity" and "mah" in value.lower():
            key = "Battery Capacity"
        if key == "Ideal For":
            value = ", ".join(v.strip().removesuffix("'s") for v in value.split(","))
        specs.setdefault(key, value)
    return specs


def clean_space(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(text or "")).strip()


def is_brand_leaf(levels: list[str], i: int) -> bool:
    """True for 'Maxima Wrist Watches' below 'Wrist Watches'."""
    return i > 0 and levels[i] != levels[i - 1] and levels[i].endswith(" " + levels[i - 1])


def category_label(levels: list[str], support: Counter) -> str:
    """Deepest category level that is a real product type, not a brand or a title."""
    depth = min(1, len(levels) - 1)
    for i in range(2, min(len(levels), 4)):
        if is_brand_leaf(levels, i) or support[tuple(levels[: i + 1])] < 5:
            break
        depth = i
    label = levels[depth]
    if levels[0] not in ("Clothing", "Footwear") or len(levels) < 2:
        return label
    section = levels[1]
    if "Infants Wear" in levels[:4]:
        return "Infants Wear"
    group = "Men's" if section.startswith("Men") else "Women's" if section.startswith("Women") else "Kids'"
    if group == "Kids'" and len(levels) > 2:
        if "Boys" in levels[2]:
            group = "Boys'"
        elif "Girls" in levels[2]:
            group = "Girls'"
    if depth == 1 or label in ("For Boys", "For Girls", "Boys Wear", "Girls Wear"):
        return f"{group} {'Footwear' if levels[0] == 'Footwear' else 'Clothing'}"
    return f"{group} {label}"


def brand_from_category(levels: list[str], title: str) -> str:
    for i in range(2, len(levels)):
        if is_brand_leaf(levels, i):
            words = levels[i][: -len(levels[i - 1])].split()
            while words and normalise(words[-1]) in DESCRIPTORS:
                words.pop()
            name = " ".join(words)
            return name if name and name.lower() in title.lower() else ""
    return ""


def is_real_brand(name: str, title: str) -> bool:
    """The source often stores the fit ("Regular", "Slim") in the brand column."""
    return name.lower() not in EMPTY and name.split()[0].lower() in title.lower()


def brand_from_title(title: str, known: dict[str, str]) -> str:
    words = title.split()
    for n in range(min(4, len(words)), 0, -1):
        hit = known.get(" ".join(words[:n]).lower())
        if hit:
            return hit
    lead = []
    for word in words:
        if normalise(word) in DESCRIPTORS or any(c.isdigit() for c in word):
            break
        lead.append(word)
    return " ".join(lead) if 1 <= len(lead) <= 3 else "Unknown"


def load_devices(csv_path=DEVICES_CSV) -> list[dict]:
    """Laptops, phones and tablets. Prices are the lowest in-stock shop price."""
    categories = {"laptop": "Laptops", "phone": "Mobile Phones", "tablet": "Tablets"}
    products = []
    with open(csv_path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            title, taka = clean_space(row["model"]), parse_price(row["lowest_price_bdt"])
            if not title or taka is None:
                continue
            ram, storage = clean_space(row["ram"]), clean_space(row["storage"])
            if row["category"] == "laptop" and not (ram and storage):
                sizes = re.search(r"\b(\d+) ?GB, ?(\d+) ?(GB|TB)\b", title)
                if sizes:
                    ram = ram or f"{sizes[1]} GB"
                    storage = storage or f"{sizes[2]} {sizes[3]}"
            specs = {
                "Processor": clean_space(row["processor"]), "RAM": ram, "Storage": storage,
                "Display Size": f"{row['display_inch']} inch" if row["display_inch"] else "",
                "Graphics": clean_space(row["graphics"]),
                "Battery Capacity": f"{row['battery_mah']} mAh" if row["battery_mah"] else "",
            }
            price = round(taka / BDT_PER_USD, 2)
            products.append({
                "product_id": "KP-" + row["slug"],
                "title": title,
                "description": "",
                "brand": clean_space(row["brand"]),
                "brand_inferred": False,
                "department": "Electronics",
                "category": categories[row["category"]],
                "price": price,
                "retail_price": price,
                "original_price": f"\u09f3{taka:,.0f}",
                "rating": None,
                "specifications": {k: v for k, v in specs.items() if v},
                "source": "KotoPorbe, December 2026",
                "source_url": row["kotoporbe_url"],
            })
    return products


def preprocess(csv_path=RAW_CSV, out_path=CLEAN_JSON) -> tuple[list[dict], Counter]:
    csv.field_size_limit(10**7)
    stats: Counter = Counter()
    rows = []
    with open(csv_path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            stats["raw rows"] += 1
            levels = parse_levels(row["product_category_tree"])
            if not levels or levels[0] not in DEPARTMENTS:
                stats["dropped: other department"] += 1
            elif any(EXCLUDED.search(level) for level in levels[1:4]):
                stats["dropped: excluded category"] += 1
            else:
                rows.append((row, levels))

    support = Counter(tuple(lv[:n]) for _, lv in rows for n in range(1, 5) if len(lv) >= n)
    known: dict[str, str] = {}
    for row, levels in rows:
        for name in (row["brand"], brand_from_category(levels, row["product_name"])):
            name = clean_space(name)
            if (len(name) > 1 and is_real_brand(name, row["product_name"])
                    and name.lower() not in DESCRIPTORS):
                known.setdefault(name.lower(), name)

    best: dict[str, dict] = {}
    for row, levels in rows:
        title = clean_space(row["product_name"])
        price = parse_price(row["discounted_price"]) or parse_price(row["retail_price"])
        if not title or price is None:
            stats["dropped: no title or price"] += 1
            continue
        retail = max(parse_price(row["retail_price"]) or price, price)
        specs = parse_specs(row["product_specifications"])
        brand, inferred = clean_space(row["brand"]), False
        if not is_real_brand(brand, title):
            brand = brand_from_category(levels, title) or specs.get("Brand", "")
            if not brand:
                brand, inferred = brand_from_title(title, known), True
        brand = known.get(brand.lower(), brand)
        specs.pop("Brand", None)
        product = {
            "product_id": row["pid"] or row["uniq_id"],
            "title": title,
            "description": strip_boilerplate(clean_space(row["description"])),
            "brand": brand,
            "brand_inferred": inferred,
            "department": DEPARTMENTS[levels[0]],
            "category": category_label(levels, support),
            "price": round(price / INR_PER_USD, 2),
            "retail_price": round(retail / INR_PER_USD, 2),
            "original_price": f"\u20b9{price:,.0f}",
            "rating": parse_rating(row["product_rating"], row["overall_rating"]),
            "specifications": specs,
            "source": "Flipkart, 2016",
            "source_url": row["product_url"],
        }
        key = re.sub(r"\W+", " ", normalise(title)).strip()
        if key in best:
            stats["dropped: duplicate title"] += 1
            if len(specs) <= len(best[key]["specifications"]):
                continue
        best[key] = product

    products, seen = [], set()
    for product in best.values():
        if product["product_id"] in seen:
            stats["dropped: duplicate id"] += 1
            continue
        seen.add(product["product_id"])
        products.append(product)
    stats["kept from Flipkart"] = len(products)
    devices = load_devices()
    stats["added: laptops, phones, tablets"] = len(devices)
    products += devices
    stats["final"] = len(products)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(products, f, ensure_ascii=False, indent=1)
    return products, stats


if __name__ == "__main__":
    cleaned, summary = preprocess()
    for name, count in summary.items():
        print(f"{name:<34}{count:>7,}")
    print(Counter(p["department"] for p in cleaned).most_common())
    print("no rating:", sum(p["rating"] is None for p in cleaned),
          "| no specs:", sum(not p["specifications"] for p in cleaned),
          "| brand inferred:", sum(p["brand_inferred"] for p in cleaned),
          "| brand unknown:", sum(p["brand"] == "Unknown" for p in cleaned))
