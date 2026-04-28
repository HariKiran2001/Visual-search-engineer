from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path

from PIL import Image

from visual_search_engine.search import VisualSearchEngine


ENGINE: VisualSearchEngine | None = None


def model_fn(model_dir: str) -> VisualSearchEngine:
    global ENGINE
    index_dir = Path(os.getenv("VSE_INDEX_DIR", Path(model_dir) / "index"))
    ENGINE = VisualSearchEngine(index_dir=index_dir)
    return ENGINE


def input_fn(request_body: str, request_content_type: str) -> dict[str, object]:
    if request_content_type != "application/json":
        raise ValueError(f"Unsupported content type: {request_content_type}")
    return json.loads(request_body)


def predict_fn(payload: dict[str, object], model: VisualSearchEngine) -> list[dict[str, object]]:
    top_k = int(payload.get("top_k", 8))
    if "text" in payload:
        results = model.search_text(str(payload["text"]), top_k=top_k)
    else:
        image_bytes = base64.b64decode(str(payload["image_base64"]))
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        results = model.search_image(image, top_k=top_k)

    return [
        {
            "image_id": item.image_id,
            "title": item.title,
            "category": item.category,
            "brand": item.brand,
            "price": item.price,
            "url": item.url,
            "score": score,
        }
        for item, score in results
    ]


def output_fn(prediction: list[dict[str, object]], response_content_type: str) -> str:
    if response_content_type != "application/json":
        raise ValueError(f"Unsupported response type: {response_content_type}")
    return json.dumps({"results": prediction})
