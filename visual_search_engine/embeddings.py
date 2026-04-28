from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


class ClipEmbedder:
    def __init__(self, model_name: str, device: str) -> None:
        self.model_name = model_name
        self.device = torch.device(device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @property
    def dimension(self) -> int:
        return int(self.model.config.projection_dim)

    @torch.inference_mode()
    def embed_images(self, images: Iterable[Image.Image], batch_size: int = 32) -> np.ndarray:
        image_list = [image.convert("RGB") for image in images]
        if not image_list:
            return np.empty((0, self.dimension), dtype=np.float32)

        batches: list[np.ndarray] = []
        for start in range(0, len(image_list), batch_size):
            batch = image_list[start : start + batch_size]
            inputs = self.processor(images=batch, return_tensors="pt", padding=True).to(self.device)
            features = self.model.get_image_features(**inputs)
            features = torch.nn.functional.normalize(features, p=2, dim=-1)
            batches.append(features.detach().cpu().numpy().astype("float32"))
        return np.vstack(batches)

    @torch.inference_mode()
    def embed_text(self, text: str | list[str]) -> np.ndarray:
        texts = [text] if isinstance(text, str) else text
        inputs = self.processor(text=texts, return_tensors="pt", padding=True).to(self.device)
        features = self.model.get_text_features(**inputs)
        features = torch.nn.functional.normalize(features, p=2, dim=-1)
        return features.detach().cpu().numpy().astype("float32")


def load_image(path: str | Path) -> Image.Image:
    return Image.open(path).convert("RGB")
