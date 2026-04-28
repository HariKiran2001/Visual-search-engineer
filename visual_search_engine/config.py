from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def default_device() -> str:
    try:
        import torch
    except ImportError:
        return "cpu"

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass(frozen=True)
class Settings:
    model_name: str = "openai/clip-vit-base-patch32"
    detection_model: str = "google/owlvit-base-patch32"
    index_dir: Path = Path("artifacts/index")
    device: str = default_device()

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        return cls(
            model_name=os.getenv("VSE_MODEL_NAME", cls.model_name),
            detection_model=os.getenv("VSE_DETECTION_MODEL", cls.detection_model),
            index_dir=Path(os.getenv("VSE_INDEX_DIR", str(cls.index_dir))),
            device=os.getenv("VSE_DEVICE") or default_device(),
        )
