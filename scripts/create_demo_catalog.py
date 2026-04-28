from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw


DEMO_ITEMS = [
    ("red_dress", "Red Dress", "dress", "Atelier Demo", "#c0392b"),
    ("blue_jacket", "Blue Jacket", "jacket", "North Demo", "#2980b9"),
    ("green_shirt", "Green Shirt", "shirt", "Everyday Demo", "#27ae60"),
    ("black_boots", "Black Boots", "shoes", "Urban Demo", "#111111"),
    ("tan_bag", "Tan Shoulder Bag", "bag", "Carry Demo", "#b08968"),
    ("white_sneakers", "White Sneakers", "shoes", "Street Demo", "#f5f5f5"),
]


def draw_product(path: Path, title: str, category: str, color: str) -> None:
    image = Image.new("RGB", (512, 512), "#f7f7f2")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((96, 96, 416, 416), radius=32, fill=color, outline="#222222", width=4)
    draw.text((128, 440), title, fill="#222222")
    draw.text((128, 462), category, fill="#555555")
    image.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a small synthetic fashion demo catalog.")
    parser.add_argument("--output", type=Path, default=Path("data/demo_catalog"))
    args = parser.parse_args()

    image_dir = args.output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for image_id, title, category, brand, color in DEMO_ITEMS:
        filename = f"{image_id}.jpg"
        draw_product(image_dir / filename, title, category, color)
        records.append(
            {
                "image_id": image_id,
                "image_path": filename,
                "title": title,
                "category": category,
                "brand": brand,
                "price": "$49.00",
                "url": "",
            }
        )

    pd.DataFrame(records).to_csv(args.output / "catalog.csv", index=False)
    print(f"Wrote demo catalog to {args.output}")


if __name__ == "__main__":
    main()
