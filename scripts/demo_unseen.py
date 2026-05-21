import argparse
import random
import sys
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from PIL import Image

from src.config import DataConfig, AppConfig, TrainConfig, ModelConfig
from src.data import read_manifest, extract_groups_labels
from src.models import build_vit_classifier, get_device
from src.split import stratified_group_split_three
from src.utils import build_transforms


def load_stage_model(model_path: Path, num_classes: int):
    checkpoint = torch.load(model_path, map_location="cpu")
    vit_name = checkpoint.get("vit_name", ModelConfig().vit_name)
    model = build_vit_classifier(vit_name, num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint["model"])
    label_map = checkpoint.get("labels", {})
    inv_labels = {v: k for k, v in label_map.items()}
    device = get_device()
    model.to(device).eval()
    return model, inv_labels, device


def sample_test_rows(manifest: Path, seed: int, test_folder_only: bool = False):
    rows = read_manifest(manifest)
    labels, groups = extract_groups_labels(rows)
    _, _, test_idx = stratified_group_split_three(labels, groups, seed=seed)
    test_rows = [rows[i] for i in test_idx]
    if test_folder_only:
        test_rows = [row for row in test_rows if "/test/" in str(row.path)]
    return test_rows


def run_stage1(rows, model_path: Path, image_size: int, num_samples: int, seed: int) -> List[str]:
    lines: List[str] = []
    model, inv_labels, device = load_stage_model(model_path, num_classes=1)
    transform = build_transforms(image_size, train=False)
    random.seed(seed)
    picks = random.sample(rows, k=min(num_samples, len(rows)))
    header = "\nStage 1 (Tumor vs No Tumor) - Unseen Samples"
    print(header)
    lines.append(header)
    for row in picks:
        image = Image.open(row.path).convert("RGB")
        tensor = transform(image).unsqueeze(0).to(device)
        with torch.inference_mode():
            logit = model(tensor)[0]
            prob = torch.sigmoid(logit).item()
        pred_idx = 1 if prob >= 0.5 else 0
        pred_label = inv_labels.get(pred_idx, "tumor" if pred_idx == 1 else "no_tumor")
        conf = prob if pred_idx == 1 else 1 - prob
        line = f"{row.path} | true={row.label} | pred={pred_label} | conf={conf:.3f}"
        print(line)
        lines.append(line)
    return lines


def run_stage2(rows, model_path: Path, image_size: int, num_samples: int, seed: int) -> List[str]:
    lines: List[str] = []
    model, inv_labels, device = load_stage_model(model_path, num_classes=3)
    transform = build_transforms(image_size, train=False)
    random.seed(seed)
    picks = random.sample(rows, k=min(num_samples, len(rows)))
    header = "\nStage 2 (Tumor Type) - Unseen Samples"
    print(header)
    lines.append(header)
    for row in picks:
        image = Image.open(row.path).convert("RGB")
        tensor = transform(image).unsqueeze(0).to(device)
        with torch.inference_mode():
            probs = torch.softmax(model(tensor), dim=1)[0].cpu()
        pred_idx = int(probs.argmax().item())
        pred_label = inv_labels.get(pred_idx, str(pred_idx))
        conf = float(probs[pred_idx].item())
        line = f"{row.path} | true={row.label} | pred={pred_label} | conf={conf:.3f}"
        print(line)
        lines.append(line)
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo unseen test predictions")
    parser.add_argument("--stage", choices=["1", "2", "all"], default="all")
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-folder-only", action="store_true", help="Restrict to .../test/... paths only")
    parser.add_argument("--out", type=Path, default=None, help="Optional output text file")
    args = parser.parse_args()

    cfg = TrainConfig()
    data_cfg = DataConfig()
    app_cfg = AppConfig()

    all_lines: List[str] = []
    if args.stage in {"1", "all"}:
        stage1_rows = sample_test_rows(data_cfg.stage1_manifest, seed=cfg.seed, test_folder_only=args.test_folder_only)
        all_lines.extend(run_stage1(stage1_rows, app_cfg.stage1_model_path, cfg.image_size, args.num_samples, args.seed))

    if args.stage in {"2", "all"}:
        stage2_rows = sample_test_rows(data_cfg.stage2_manifest, seed=cfg.seed, test_folder_only=args.test_folder_only)
        all_lines.extend(run_stage2(stage2_rows, app_cfg.stage2_model_path, cfg.image_size, args.num_samples, args.seed))

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("\n".join(all_lines) + "\n", encoding="utf-8")
        print(f"\nSaved unseen output to: {args.out}")


if __name__ == "__main__":
    main()
