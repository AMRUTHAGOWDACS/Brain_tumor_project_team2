from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

@dataclass(frozen=True)
class TrainConfig:
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 0
    lr: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 200
    freeze_epochs: int = 10
    early_stopping_patience: int = 8
    seed: int = 42

@dataclass(frozen=True)
class DataConfig:
    stage1_manifest: Path = PROJECT_ROOT / "data" / "manifest_stage1.csv"
    stage2_manifest: Path = PROJECT_ROOT / "data" / "manifest_stage2.csv"
    patient_id_regex: str = r"patient(\\d+)"
    allow_image_level_fallback: bool = True

@dataclass(frozen=True)
class ModelConfig:
    vit_name: str = "vit_tiny_patch16_224"
    pretrained: bool = True

@dataclass(frozen=True)
class AppConfig:
    stage1_model_path: Path = PROJECT_ROOT / "models" / "stage1_vit.pth"
    stage2_model_path: Path = PROJECT_ROOT / "models" / "stage2_vit.pth"
    device: str = "cuda"  # auto-detected at runtime
