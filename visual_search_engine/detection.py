from __future__ import annotations

from dataclasses import dataclass

import torch
from PIL import Image
from transformers import OwlViTForObjectDetection, OwlViTProcessor


DEFAULT_LABELS = ["person", "shirt", "pants", "dress", "shoe", "handbag", "jacket"]


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    box: tuple[int, int, int, int]


class ObjectDetector:
    def __init__(self, model_name: str, device: str, threshold: float = 0.18) -> None:
        self.device = torch.device(device)
        self.threshold = threshold
        self.processor = OwlViTProcessor.from_pretrained(model_name)
        self.model = OwlViTForObjectDetection.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def detect(self, image: Image.Image, labels: list[str] | None = None) -> list[Detection]:
        labels = labels or DEFAULT_LABELS
        queries = [[f"a photo of a {label}" for label in labels]]
        inputs = self.processor(text=queries, images=image, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        target_sizes = torch.tensor([image.size[::-1]], device=self.device)
        results = self.processor.post_process_object_detection(
            outputs=outputs,
            target_sizes=target_sizes,
            threshold=self.threshold,
        )[0]

        detections: list[Detection] = []
        for score, label_idx, box in zip(
            results["scores"], results["labels"], results["boxes"], strict=False
        ):
            x1, y1, x2, y2 = [int(value) for value in box.detach().cpu().tolist()]
            detections.append(
                Detection(
                    label=labels[int(label_idx)],
                    score=float(score.detach().cpu()),
                    box=(x1, y1, x2, y2),
                )
            )
        return detections

    def crops(self, image: Image.Image, labels: list[str] | None = None) -> list[tuple[Detection, Image.Image]]:
        crops: list[tuple[Detection, Image.Image]] = []
        for detection in self.detect(image, labels):
            x1, y1, x2, y2 = detection.box
            if x2 > x1 and y2 > y1:
                crops.append((detection, image.crop((x1, y1, x2, y2))))
        return crops
