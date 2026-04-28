from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


@dataclass(frozen=True)
class CatalogItem:
    image_id: str
    image_path: str
    title: str = ""
    category: str = ""
    brand: str = ""
    price: str = ""
    url: str = ""

    @classmethod
    def from_record(cls, record: dict[str, object], image_root: Path) -> "CatalogItem":
        raw_path = str(record.get("image_path") or record.get("path") or "")
        if not raw_path:
            raise ValueError("Catalog record is missing image_path")

        image_path = Path(raw_path)
        if not image_path.is_absolute():
            image_path = image_root / image_path

        image_id = str(record.get("image_id") or image_path.stem)
        return cls(
            image_id=image_id,
            image_path=str(image_path),
            title=str(record.get("title") or image_id),
            category=str(record.get("category") or ""),
            brand=str(record.get("brand") or ""),
            price=str(record.get("price") or ""),
            url=str(record.get("url") or ""),
        )


def load_catalog(image_dir: Path, metadata_path: Path | None = None) -> list[CatalogItem]:
    image_dir = image_dir.expanduser().resolve()
    if metadata_path:
        frame = pd.read_csv(metadata_path)
        return [CatalogItem.from_record(row, image_dir) for row in frame.to_dict("records")]

    extensions = {".jpg", ".jpeg", ".png", ".webp"}
    return [
        CatalogItem(image_id=path.stem, image_path=str(path), title=path.stem)
        for path in sorted(image_dir.rglob("*"))
        if path.suffix.lower() in extensions
    ]


def save_catalog(items: Iterable[CatalogItem], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(item) for item in items]
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def read_catalog(path: Path) -> list[CatalogItem]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [CatalogItem(**item) for item in payload]
