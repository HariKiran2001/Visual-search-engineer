from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm

from visual_search_engine.catalog import CatalogItem, load_catalog
from visual_search_engine.config import Settings
from visual_search_engine.embeddings import ClipEmbedder, load_image
from visual_search_engine.faiss_store import FaissStore


def build_index(
    image_dir: Path,
    output_dir: Path,
    metadata: Path | None = None,
    batch_size: int = 32,
    model_name: str | None = None,
    device: str | None = None,
) -> FaissStore:
    settings = Settings.from_env()
    items = load_catalog(image_dir=image_dir, metadata_path=metadata)
    if not items:
        raise ValueError(f"No images found in {image_dir}")

    embedder = ClipEmbedder(model_name or settings.model_name, device or settings.device)

    vectors = []
    valid_items: list[CatalogItem] = []
    for start in tqdm(range(0, len(items), batch_size), desc="Embedding catalog"):
        batch_items = items[start : start + batch_size]
        images = []
        loaded_items = []
        for item in batch_items:
            try:
                images.append(load_image(item.image_path))
                loaded_items.append(item)
            except OSError as exc:
                print(f"Skipping unreadable image {item.image_path}: {exc}")
        if images:
            vectors.append(embedder.embed_images(images, batch_size=batch_size))
            valid_items.extend(loaded_items)

    if not vectors:
        raise ValueError("No valid images could be embedded")

    import numpy as np

    store = FaissStore.build(np.vstack(vectors), valid_items)
    store.save(output_dir)
    return store


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a CLIP + FAISS apparel search index.")
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/index"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--model-name")
    parser.add_argument("--device")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    store = build_index(
        image_dir=args.image_dir,
        metadata=args.metadata,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        model_name=args.model_name,
        device=args.device,
    )
    print(f"Indexed {len(store.items)} images into {args.output_dir}")


if __name__ == "__main__":
    main()
