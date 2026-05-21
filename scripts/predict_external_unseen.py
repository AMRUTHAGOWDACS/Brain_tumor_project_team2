import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from PIL import Image

from src.config import AppConfig, ModelConfig, TrainConfig
from src.models import build_vit_classifier, get_device
from src.utils import build_transforms

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def load_stage_model(model_path: Path, num_classes: int):
    checkpoint = torch.load(model_path, map_location="cpu")
    vit_name = checkpoint.get("vit_name", ModelConfig().vit_name)
    model = build_vit_classifier(vit_name, num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint["model"])
    label_map = checkpoint.get("labels", {})
    inv_labels = {v: k for k, v in label_map.items()}
    device = get_device()
    model.to(device).eval()
    return model, inv_labels, vit_name, device


def find_tumor_index(inv_labels: Dict[int, str]) -> int:
    for idx, name in inv_labels.items():
        lower = name.lower()
        if "tumor" in lower and "no" not in lower:
            return idx
    return 1


def iter_images(root: Path, recursive: bool) -> Iterable[Path]:
    pattern = "**/*" if recursive else "*"
    for p in sorted(root.glob(pattern)):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            yield p


def predict_one(
    image_path: Path,
    transform,
    stage1_model,
    stage2_model,
    stage1_labels: Dict[int, str],
    stage2_labels: Dict[int, str],
    stage1_tumor_index: int,
    device: torch.device,
    ood_threshold: float,
):
    start = time.perf_counter()
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        logits1 = stage1_model(tensor)
        prob1 = torch.sigmoid(logits1)[0].item()
        pred1 = 1 if prob1 >= 0.5 else 0
        conf1 = prob1 if pred1 == 1 else 1 - prob1

    stage1_label = stage1_labels.get(pred1, "tumor" if pred1 == stage1_tumor_index else "no_tumor")
    tumor_present = pred1 == stage1_tumor_index

    stage2_label = ""
    stage2_conf: Optional[float] = None
    stage2_probs: Dict[str, float] = {}
    ood_warning = ""

    if tumor_present:
        with torch.inference_mode():
            logits2 = stage2_model(tensor)
            probs2 = torch.softmax(logits2, dim=1)[0]
            pred2 = int(torch.argmax(probs2).item())
            stage2_conf = float(probs2[pred2].item())
        stage2_label = stage2_labels.get(pred2, str(pred2))
        for idx in sorted(stage2_labels.keys()):
            label = stage2_labels.get(idx, str(idx))
            stage2_probs[label] = float(probs2[idx].item())
        if stage2_conf < ood_threshold:
            ood_warning = "Low confidence in stage2; possible out-of-distribution image."
    elif conf1 < ood_threshold:
        ood_warning = "Low confidence in stage1; possible out-of-distribution image."

    runtime_ms = (time.perf_counter() - start) * 1000.0

    return {
        "path": str(image_path),
        "filename": image_path.name,
        "stage1_label": stage1_label,
        "stage1_confidence": conf1,
        "tumor_present": tumor_present,
        "stage2_label": stage2_label,
        "stage2_confidence": stage2_conf,
        "ood_warning": ood_warning,
        "runtime_ms": runtime_ms,
        "stage2_probs": stage2_probs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch predict on external unseen images and save CSV")
    parser.add_argument("--input-dir", type=Path, required=True, help="Folder with external unseen images")
    parser.add_argument("--output", type=Path, default=Path("docs/external_unseen_predictions.csv"))
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of images to process")
    parser.add_argument("--ood-threshold", type=float, default=0.60)
    parser.add_argument("--no-recursive", dest="recursive", action="store_false", help="Scan only top-level files")
    parser.add_argument("--strict", action="store_true", help="Stop on first bad image instead of skipping")
    parser.set_defaults(recursive=True)
    args = parser.parse_args()

    if not args.input_dir.exists() or not args.input_dir.is_dir():
        raise ValueError(f"Input directory not found: {args.input_dir}")

    cfg = TrainConfig()
    app_cfg = AppConfig()

    stage1_model, stage1_labels, stage1_vit, device = load_stage_model(app_cfg.stage1_model_path, num_classes=1)
    stage2_model, stage2_labels, stage2_vit, _ = load_stage_model(app_cfg.stage2_model_path, num_classes=3)
    stage1_tumor_index = find_tumor_index(stage1_labels)
    transform = build_transforms(cfg.image_size, train=False)

    image_paths = list(iter_images(args.input_dir, recursive=args.recursive))
    if args.limit is not None:
        image_paths = image_paths[: max(0, args.limit)]
    if not image_paths:
        raise RuntimeError(f"No supported images found under {args.input_dir}")

    stage2_label_order = [stage2_labels[i] for i in sorted(stage2_labels.keys())]
    fieldnames = [
        "path",
        "filename",
        "stage1_label",
        "stage1_confidence",
        "tumor_present",
        "stage2_label",
        "stage2_confidence",
        "ood_warning",
        "runtime_ms",
    ] + [f"stage2_prob_{label}" for label in stage2_label_order]

    rows: List[Dict[str, object]] = []
    errors = 0
    tumor_count = 0
    for path in image_paths:
        try:
            pred = predict_one(
                image_path=path,
                transform=transform,
                stage1_model=stage1_model,
                stage2_model=stage2_model,
                stage1_labels=stage1_labels,
                stage2_labels=stage2_labels,
                stage1_tumor_index=stage1_tumor_index,
                device=device,
                ood_threshold=args.ood_threshold,
            )
        except Exception as exc:  # noqa: BLE001
            errors += 1
            if args.strict:
                raise
            print(f"[warn] skipping {path}: {exc}")
            continue

        tumor_count += int(bool(pred["tumor_present"]))
        row = {
            "path": pred["path"],
            "filename": pred["filename"],
            "stage1_label": pred["stage1_label"],
            "stage1_confidence": f"{pred['stage1_confidence']:.4f}",
            "tumor_present": str(pred["tumor_present"]).lower(),
            "stage2_label": pred["stage2_label"],
            "stage2_confidence": "" if pred["stage2_confidence"] is None else f"{pred['stage2_confidence']:.4f}",
            "ood_warning": pred["ood_warning"],
            "runtime_ms": f"{pred['runtime_ms']:.1f}",
        }
        for label in stage2_label_order:
            value = pred["stage2_probs"].get(label, "")
            row[f"stage2_prob_{label}"] = "" if value == "" else f"{value:.4f}"
        rows.append(row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    processed = len(rows)
    avg_runtime = sum(float(r["runtime_ms"]) for r in rows) / processed if processed else 0.0
    print(f"Processed: {processed} images")
    print(f"Tumor detected: {tumor_count}")
    print(f"Skipped errors: {errors}")
    print(f"Avg runtime: {avg_runtime:.1f} ms")
    print(f"Stage 1 model: {stage1_vit}")
    print(f"Stage 2 model: {stage2_vit}")
    print(f"Saved CSV: {args.output}")


if __name__ == "__main__":
    main()
