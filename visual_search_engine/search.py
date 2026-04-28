from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from visual_search_engine.catalog import CatalogItem
from visual_search_engine.config import Settings
from visual_search_engine.detection import ObjectDetector
from visual_search_engine.embeddings import ClipEmbedder, load_image
from visual_search_engine.faiss_store import FaissStore
from visual_search_engine.ranking import reciprocal_rank_fusion


class VisualSearchEngine:
    def __init__(
        self,
        index_dir: Path,
        model_name: str | None = None,
        device: str | None = None,
    ) -> None:
        settings = Settings.from_env()
        self.settings = settings
        self.store = FaissStore.load(index_dir)
        self.embedder = ClipEmbedder(model_name or settings.model_name, device or settings.device)
        self._detector: ObjectDetector | None = None

    def search_image(self, image: Image.Image, top_k: int = 8) -> list[tuple[CatalogItem, float]]:
        vector = self.embedder.embed_images([image], batch_size=1)[0]
        return self.store.search(vector, top_k=top_k)

    def search_text(self, query: str, top_k: int = 8) -> list[tuple[CatalogItem, float]]:
        vector = self.embedder.embed_text(query)[0]
        return self.store.search(vector, top_k=top_k)

    def search_objects(
        self,
        image: Image.Image,
        top_k: int = 8,
        labels: list[str] | None = None,
    ) -> list[dict[str, object]]:
        if self._detector is None:
            self._detector = ObjectDetector(
                self.settings.detection_model,
                str(self.embedder.device),
            )

        object_results: list[dict[str, object]] = []
        for detection, crop in self._detector.crops(image, labels=labels):
            vector = self.embedder.embed_images([crop], batch_size=1)[0]
            object_results.append(
                {
                    "detection": detection,
                    "crop": crop,
                    "results": self.store.search(vector, top_k=top_k),
                }
            )
        return object_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search a visual apparel index.")
    parser.add_argument("--query-image", type=Path)
    parser.add_argument("--text")
    parser.add_argument("--index-dir", type=Path, default=Path("artifacts/index"))
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--detect-objects", action="store_true")
    parser.add_argument("--device")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.query_image and not args.text:
        raise SystemExit("Provide --query-image or --text")

    engine = VisualSearchEngine(index_dir=args.index_dir, device=args.device)
    if args.text:
        results = engine.search_text(args.text, top_k=args.top_k)
    else:
        image = load_image(args.query_image)
        if args.detect_objects:
            groups = [entry["results"] for entry in engine.search_objects(image, top_k=args.top_k)]
            results = reciprocal_rank_fusion(groups, top_k=args.top_k) if groups else []
        else:
            results = engine.search_image(image, top_k=args.top_k)

    for item, score in results:
        print(f"{score:.4f}\t{item.image_id}\t{item.title}\t{item.image_path}")


if __name__ == "__main__":
    main()
