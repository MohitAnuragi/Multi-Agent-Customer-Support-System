"""Generate a deterministic synthetic electronics-store database.

Run:  python -m app.db.seed            (uses SHOP_DB_PATH)
      python -m app.db.seed --path x.db
"""

import argparse
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

SCHEMA_PATH = Path(__file__).with_name("schema.sql")

# (name, category, brand, price, warranty_months, description)
PRODUCTS = [
    ("ZenBook 14 OLED", "Laptops", "Asus", 84990, 12, "14-inch OLED, Intel Core Ultra 7, 16GB RAM, 1TB SSD, 1.2 kg"),
    ("IdeaPad Slim 5", "Laptops", "Lenovo", 62990, 12, "15.6-inch FHD, Ryzen 7, 16GB RAM, 512GB SSD"),
    ("MacBook Air M3", "Laptops", "Apple", 114900, 12, "13.6-inch Liquid Retina, M3 chip, 8GB RAM, 256GB SSD"),
    ("Victus Gaming 15", "Laptops", "HP", 74990, 12, "15.6-inch 144Hz, Ryzen 5, RTX 4050, 16GB RAM"),
    ("Inspiron 14", "Laptops", "Dell", 55990, 12, "14-inch FHD+, Intel Core i5, 8GB RAM, 512GB SSD"),
    ("Galaxy S24", "Smartphones", "Samsung", 74999, 12, "6.2-inch AMOLED, Snapdragon 8 Gen 3, 8GB/256GB"),
    ("iPhone 15", "Smartphones", "Apple", 69900, 12, "6.1-inch Super Retina XDR, A16 Bionic, 128GB"),
    ("Pixel 8a", "Smartphones", "Google", 52999, 12, "6.1-inch OLED, Tensor G3, 8GB/128GB, 7 years updates"),
    ("Nord CE 4", "Smartphones", "OnePlus", 24999, 12, "6.7-inch AMOLED, Snapdragon 7 Gen 3, 100W charging"),
    ("Redmi Note 13 Pro", "Smartphones", "Xiaomi", 23999, 12, "6.67-inch AMOLED, 200MP camera, 8GB/256GB"),
    ("WH-1000XM5", "Headphones", "Sony", 29990, 12, "Over-ear wireless, industry-leading ANC, 30h battery"),
    ("AirPods Pro 2", "Headphones", "Apple", 24900, 12, "In-ear, ANC, USB-C MagSafe case, spatial audio"),
    ("Galaxy Buds2 Pro", "Headphones", "Samsung", 11999, 12, "In-ear, ANC, 24-bit Hi-Fi audio, IPX7"),
    ("Tune 760NC", "Headphones", "JBL", 5999, 12, "Over-ear wireless, ANC, 35h battery, foldable"),
    ("Rockerz 450", "Headphones", "boAt", 1499, 12, "On-ear wireless, 15h battery, budget pick"),
    ("Apple Watch SE", "Smartwatches", "Apple", 29900, 12, "GPS 44mm, crash detection, heart-rate monitoring"),
    ("Galaxy Watch 6", "Smartwatches", "Samsung", 26999, 12, "44mm, BioActive sensor, sleep coaching, Wear OS"),
    ("Noise ColorFit Pro 5", "Smartwatches", "Noise", 4499, 12, "1.85-inch AMOLED, Bluetooth calling, 7-day battery"),
    ("Amazfit GTR 4", "Smartwatches", "Amazfit", 16999, 12, "1.43-inch AMOLED, dual-band GPS, 14-day battery"),
    ("EOS R50 Kit", "Cameras", "Canon", 74995, 24, "24.2MP mirrorless, 4K video, RF-S 18-45mm lens"),
    ("Alpha ZV-E10", "Cameras", "Sony", 61990, 24, "24.2MP APS-C vlog camera, flip screen, 16-50mm lens"),
    ("GoPro HERO12 Black", "Cameras", "GoPro", 39990, 12, "5.3K60 action camera, HyperSmooth 6.0, waterproof 10m"),
    ("Anker 20000mAh Power Bank", "Accessories", "Anker", 3499, 18, "22.5W fast charging, 3 ports"),
    ("MX Master 3S", "Accessories", "Logitech", 9995, 12, "Wireless ergonomic mouse, 8K DPI, quiet clicks"),
    ("K380 Keyboard", "Accessories", "Logitech", 2995, 12, "Compact multi-device Bluetooth keyboard"),
    ("65W GaN Charger", "Accessories", "Anker", 2999, 18, "USB-C GaN fast charger for laptop and phone"),
    ("Samsung T7 1TB SSD", "Accessories", "Samsung", 8999, 36, "Portable NVMe SSD, 1050MB/s, USB 3.2"),
    ("Echo Dot (5th Gen)", "Smart Home", "Amazon", 4499, 12, "Smart speaker with Alexa, improved bass"),
    ("Mi Smart Camera 2K", "Smart Home", "Xiaomi", 3299, 12, "360-degree home security camera, night vision"),
    ("Philips Hue Starter Kit", "Smart Home", "Philips", 9999, 24, "3 smart color bulbs + bridge, works with Alexa"),
]

FIRST_NAMES = ["Aarav", "Diya", "Rohan", "Ananya", "Vihaan", "Isha", "Kabir", "Meera", "Arjun", "Sara",
               "Aditya", "Priya", "Karan", "Neha", "Rahul", "Sneha", "Vikram", "Pooja", "Nikhil", "Riya"]
LAST_NAMES = ["Sharma", "Patel", "Iyer", "Gupta", "Reddy", "Khan", "Das", "Nair", "Joshi", "Mehta"]
CITIES = ["Mumbai", "Pune", "Bengaluru", "Delhi", "Hyderabad", "Chennai", "Kolkata", "Ahmedabad"]
CARRIERS = ["BlueDart", "Delhivery", "Ekart", "DTDC"]
PAYMENT_METHODS = ["UPI", "Credit Card", "Debit Card", "Net Banking", "Cash on Delivery"]

NUM_CUSTOMERS = 40


def build_database(path: str, seed: int = 42, today: date | None = None) -> None:
    """(Re)create the database at `path` with deterministic synthetic data."""
    today = today or date.today()
    rng = random.Random(seed)
    db_file = Path(path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    if db_file.exists():
        db_file.unlink()

    conn = sqlite3.connect(db_file)
    try:
        conn.executescript(SCHEMA_PATH.read_text())

        for pid, (name, cat, brand, price, warranty, desc) in enumerate(PRODUCTS, start=1):
            stock = rng.choice([0, 3, 8, 15, 25, 40])
            conn.execute(
                "INSERT INTO products VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (pid, name, cat, brand, price, stock, warranty, desc),
            )

        for cid in range(1, NUM_CUSTOMERS + 1):
            first, last = FIRST_NAMES[(cid - 1) % 20], LAST_NAMES[(cid - 1) // 4 % 10]
            conn.execute(
                "INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?)",
                (
                    cid,
                    f"{first} {last}",
                    f"{first.lower()}.{last.lower()}{cid}@example.com",
                    f"+91{9000000000 + cid * 7919}",
                    rng.choice(CITIES),
                    (today - timedelta(days=rng.randint(200, 900))).isoformat(),
                ),
            )

        order_id = 1000
        for cid in range(1, NUM_CUSTOMERS + 1):
            for _ in range(rng.randint(2, 6)):
                order_id += 1
                age_days = rng.randint(0, 120)
                order_date = today - timedelta(days=age_days)
                items = rng.sample(range(1, len(PRODUCTS) + 1), k=rng.choice([1, 1, 2, 3]))
                lines = [(pid, rng.choice([1, 1, 1, 2]), PRODUCTS[pid - 1][3]) for pid in items]
                total = float(sum(qty * price for _, qty, price in lines))

                status = _status_for_age(age_days, rng)
                conn.execute(
                    "INSERT INTO orders VALUES (?, ?, ?, ?, ?)",
                    (order_id, cid, order_date.isoformat(), status, total),
                )
                conn.executemany(
                    "INSERT INTO order_items VALUES (?, ?, ?, ?)",
                    [(order_id, pid, qty, price) for pid, qty, price in lines],
                )
                if status in ("shipped", "delivered"):
                    shipped = order_date + timedelta(days=1)
                    est = shipped + timedelta(days=rng.randint(2, 6))
                    delivered = est if status == "delivered" else None
                    conn.execute(
                        "INSERT INTO shipments VALUES (?, ?, ?, ?, ?, ?)",
                        (
                            order_id,
                            rng.choice(CARRIERS),
                            f"TRK{rng.randint(10**9, 10**10 - 1)}",
                            shipped.isoformat(),
                            est.isoformat(),
                            delivered.isoformat() if delivered else None,
                        ),
                    )
                method = rng.choice(PAYMENT_METHODS)
                if status != "cancelled" or method != "Cash on Delivery":
                    conn.execute(
                        "INSERT INTO payments (order_id, method, amount, paid_at, status) VALUES (?, ?, ?, ?, ?)",
                        (
                            order_id,
                            method,
                            total,
                            order_date.isoformat(),
                            "refunded" if status == "cancelled" else "paid",
                        ),
                    )
        conn.commit()
    finally:
        conn.close()


def _status_for_age(age_days: int, rng: random.Random) -> str:
    if age_days <= 2:
        return "processing"
    if age_days <= 6:
        return rng.choice(["shipped", "shipped", "processing"])
    return rng.choice(["delivered"] * 8 + ["cancelled"])


if __name__ == "__main__":
    from app.config import get_settings

    parser = argparse.ArgumentParser(description="Seed the ShopAssist demo database")
    parser.add_argument("--path", default=get_settings().shop_db_path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_database(args.path, seed=args.seed)
    print(f"Database created at {args.path}")
