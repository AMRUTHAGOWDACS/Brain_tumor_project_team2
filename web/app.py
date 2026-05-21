import csv
import io
import base64
from collections import Counter
from pathlib import Path
import time
from typing import Dict, Optional

import torch
from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image, UnidentifiedImageError
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from src.config import AppConfig, PROJECT_ROOT, TrainConfig
from src.models import build_vit_classifier, get_device
from src.utils import IMAGENET_MEAN, IMAGENET_STD, build_transforms

app = FastAPI(title="Brain Tumor MRI Assistant")
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")

templates = Jinja2Templates(directory=Path(__file__).parent / "templates")

DEVICE = get_device()
CFG = TrainConfig()
stage1_model = None
stage2_model = None
stage1_labels: Dict[int, str] = {}
stage2_labels: Dict[int, str] = {}
stage1_tumor_index: int = 1
stage1_vit_name: str = "vit_base_patch16_224"
stage2_vit_name: str = "vit_base_patch16_224"
LAST_REPORT: Optional[Dict[str, object]] = None
OOD_CONF_THRESHOLD = 0.6


def humanize_label(label: str) -> str:
    return str(label).replace("_", " ").title()


def format_percent(value: Optional[float], digits: int = 2) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.{digits}f}%"


def load_metrics_summary(path: Path) -> Dict[str, Dict[str, float]]:
    metrics: Dict[str, Dict[str, float]] = {}
    if not path.exists():
        return metrics
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            stage = row.get("stage")
            metric = row.get("metric")
            value = row.get("value")
            if not stage or not metric or value is None:
                continue
            metrics.setdefault(stage, {})[metric] = float(value)
    return metrics


def load_manifest_summary(path: Path) -> Dict[str, object]:
    label_counts: Counter[str] = Counter()
    total = 0
    if not path.exists():
        return {"total": total, "counts": {}}
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            total += 1
            label = row.get("label")
            if label:
                label_counts[label] += 1
    return {"total": total, "counts": dict(label_counts)}


SITE_METRICS = load_metrics_summary(PROJECT_ROOT / "docs" / "metrics.csv")
STAGE1_DATASET = load_manifest_summary(PROJECT_ROOT / "data" / "manifest_stage1.csv")
STAGE2_DATASET = load_manifest_summary(PROJECT_ROOT / "data" / "manifest_stage2.csv")


def build_site_context() -> Dict[str, object]:
    stage1_metrics = SITE_METRICS.get("stage1", {})
    stage2_metrics = SITE_METRICS.get("stage2", {})
    stage1_total = int(STAGE1_DATASET.get("total", 0))
    stage2_total = int(STAGE2_DATASET.get("total", 0))
    total_rows = stage1_total + stage2_total
    stage1_counts = STAGE1_DATASET.get("counts", {})
    stage2_counts = STAGE2_DATASET.get("counts", {})

    return {
        "site_name": "Brain Tumor MRI Assistant",
        "site_tagline": "Academic MRI screening website powered by a two-stage Vision Transformer pipeline.",
        "site_description": (
            "Upload a brain MRI image to run tumor screening, subtype classification, "
            "confidence tracing, preprocessing previews, and PDF export in one workflow."
        ),
        "current_year": time.strftime("%Y"),
        "nav_links": [
            {"href": "/#analysis", "label": "Analyze"},
            {"href": "/#platform", "label": "Platform"},
            {"href": "/#evidence", "label": "Evidence"},
            {"href": "/#workflow", "label": "Workflow"},
            {"href": "/#safety", "label": "Safety"},
        ],
        "hero_stats": [
            {
                "value": format_percent(stage1_metrics.get("accuracy")),
                "label": "Stage 1 accuracy",
                "caption": "Tumor vs no-tumor screening",
            },
            {
                "value": format_percent(stage2_metrics.get("accuracy")),
                "label": "Stage 2 accuracy",
                "caption": "Glioma, meningioma, pituitary classification",
            },
            {
                "value": f"{total_rows:,}",
                "label": "Manifest rows",
                "caption": "Stage 1 and Stage 2 labeled MRI entries",
            },
            {
                "value": f"{CFG.image_size} px",
                "label": "Standardized input",
                "caption": "Every image is resized before inference",
            },
        ],
        "analysis_outputs": [
            "Stage 1 screening decision with confidence score",
            "Stage 2 subtype ranking when tumor is detected",
            "Preprocessing trace for upload, resized input, and model normalization",
            "In-browser result page plus downloadable PDF report",
        ],
        "feature_cards": [
            {
                "title": "Two-stage decision flow",
                "body": "The website separates screening from subtype analysis so the second model only runs when Stage 1 flags tumor presence.",
            },
            {
                "title": "Evidence-backed presentation",
                "body": "Performance cards, dataset counts, runtime notes, and confidence bars are surfaced directly in the interface.",
            },
            {
                "title": "Operationally lightweight",
                "body": "FastAPI, in-memory uploads, optional GPU support, and `torch.inference_mode()` keep the deployment simple and responsive.",
            },
            {
                "title": "Academic safety boundaries",
                "body": "The interface states limitations clearly and avoids framing outputs as diagnosis, staging, or treatment advice.",
            },
        ],
        "performance_panels": [
            {
                "eyebrow": "Screening model",
                "title": "Stage 1 detection",
                "headline": format_percent(stage1_metrics.get("accuracy")),
                "summary": "Binary tumor detection on the Stage 1 manifest.",
                "metrics": [
                    {"label": "Precision", "value": format_percent(stage1_metrics.get("precision"))},
                    {"label": "Recall", "value": format_percent(stage1_metrics.get("recall"))},
                    {"label": "F1 score", "value": format_percent(stage1_metrics.get("f1"))},
                ],
            },
            {
                "eyebrow": "Subtype model",
                "title": "Stage 2 classification",
                "headline": format_percent(stage2_metrics.get("accuracy")),
                "summary": "Three-class tumor subtype prediction after Stage 1 escalation.",
                "metrics": [
                    {"label": "Macro precision", "value": format_percent(stage2_metrics.get("macro_precision"))},
                    {"label": "Macro recall", "value": format_percent(stage2_metrics.get("macro_recall"))},
                    {"label": "Macro F1", "value": format_percent(stage2_metrics.get("macro_f1"))},
                ],
            },
        ],
        "dataset_panels": [
            {
                "title": "Stage 1 manifest",
                "total": f"{stage1_total:,}",
                "caption": "MRI entries used for tumor screening",
                "classes": [
                    {"label": humanize_label(label), "count": count}
                    for label, count in sorted(stage1_counts.items())
                ],
            },
            {
                "title": "Stage 2 manifest",
                "total": f"{stage2_total:,}",
                "caption": "MRI entries used for subtype classification",
                "classes": [
                    {"label": humanize_label(label), "count": count}
                    for label, count in sorted(stage2_counts.items())
                ],
            },
        ],
        "workflow_steps": [
            {
                "step": "01",
                "title": "Upload a single MRI image",
                "body": "The browser sends one image to the FastAPI app without storing it on disk as part of the website workflow.",
            },
            {
                "step": "02",
                "title": "Normalize and resize",
                "body": f"The pipeline converts the image to RGB, resizes it to {CFG.image_size}x{CFG.image_size}, and applies the evaluation transform stack.",
            },
            {
                "step": "03",
                "title": "Run Stage 1 screening",
                "body": "The first Vision Transformer estimates tumor presence and exposes the corresponding confidence signal.",
            },
            {
                "step": "04",
                "title": "Escalate to Stage 2 when needed",
                "body": "Subtype classification only runs for scans that Stage 1 marks as tumor-positive, reducing unnecessary secondary inference.",
            },
            {
                "step": "05",
                "title": "Render structured results",
                "body": "The website returns prediction cards, probability bars, preprocessing previews, and a PDF export path for documentation.",
            },
        ],
        "build_meta": [],
        "guardrails": [
            "Academic prototype only. This website is not approved for clinical diagnosis or treatment decisions.",
            "Performance can degrade under scanner shift, image artifacts, or data outside the training distribution.",
            "The public dataset lacks reliable patient IDs, so image-level grouping can inflate reported performance.",
            "Outputs should be reviewed by qualified professionals and interpreted alongside full clinical context.",
        ],
        "faq_items": [
            {
                "question": "What does the website analyze?",
                "answer": "A single uploaded brain MRI image. Stage 1 screens for tumor presence, and Stage 2 predicts glioma, meningioma, or pituitary when a tumor signal is detected.",
            },
            {
                "question": "Does the system store uploaded scans?",
                "answer": "The current web flow processes uploads in memory for inference and report generation. The interface does not retain a long-term image gallery.",
            },
            {
                "question": "Why are there two different accuracy values?",
                "answer": "They correspond to different tasks. Stage 1 measures tumor screening accuracy, while Stage 2 measures subtype classification accuracy on tumor-positive inputs.",
            },
            {
                "question": "Can this be used in hospitals directly?",
                "answer": "No. The model card and website copy both frame this as an academic demonstration that still needs broader validation, calibration, and governance.",
            },
        ],
        "footer_links": [
            {"href": "/#analysis", "label": "Live analysis"},
            {"href": "/#evidence", "label": "Metrics"},
            {"href": "/#workflow", "label": "Method"},
            {"href": "/#safety", "label": "Limitations"},
        ],
        "footer_note": (
            "Dataset basis: public brain tumor MRI images (CC BY 4.0). "
            "Use within research, education, or prototyping contexts only."
        ),
        "normalization_mean": ", ".join(f"{value:.3f}" for value in IMAGENET_MEAN),
        "normalization_std": ", ".join(f"{value:.3f}" for value in IMAGENET_STD),
    }


def build_page_context(request: Request, **extra: object) -> Dict[str, object]:
    context = {"request": request}
    context.update(build_site_context())
    context.update(extra)
    return context


def load_model(model_path: Path, num_classes: int):
    checkpoint = torch.load(model_path, map_location="cpu")
    vit_name = checkpoint.get("vit_name", "vit_base_patch16_224")
    model = build_vit_classifier(vit_name, num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint["model"])
    model.to(DEVICE)
    model.eval()
    label_map = checkpoint.get("labels", {})
    inv_labels = {v: k for k, v in label_map.items()}
    return model, inv_labels, vit_name


def find_tumor_index(inv_labels: Dict[int, str]) -> int:
    for idx, name in inv_labels.items():
        lower = name.lower()
        if "tumor" in lower and "no" not in lower:
            return idx
    return 1


def preprocess_image(image: Image.Image) -> torch.Tensor:
    transform = build_transforms(CFG.image_size, train=False)
    return transform(image).unsqueeze(0)


def image_to_data_uri(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def build_zoom_crop(image: Image.Image, crop_ratio: float = 0.28, output_size: int = 224) -> tuple[Image.Image, int]:
    width, height = image.size
    crop_side = max(24, int(min(width, height) * crop_ratio))
    left = max(0, (width - crop_side) // 2)
    top = max(0, (height - crop_side) // 2)
    crop = image.crop((left, top, left + crop_side, top + crop_side))
    zoom = crop.resize((output_size, output_size), Image.Resampling.NEAREST)
    return zoom, crop_side


def build_preprocess_previews(image: Image.Image) -> Dict[str, str]:
    resized = image.resize((CFG.image_size, CFG.image_size), Image.Resampling.BILINEAR)
    original_zoom, original_crop_side = build_zoom_crop(image)
    resized_zoom, resized_crop_side = build_zoom_crop(resized)
    return {
        "original_zoom": image_to_data_uri(original_zoom),
        "resized_zoom": image_to_data_uri(resized_zoom),
        "zoom_original_source": f"{original_crop_side} x {original_crop_side}",
        "zoom_resized_source": f"{resized_crop_side} x {resized_crop_side}",
    }


@app.on_event("startup")
async def startup_event() -> None:
    global stage1_model, stage2_model, stage1_labels, stage2_labels, stage1_tumor_index
    global stage1_vit_name, stage2_vit_name
    cfg = AppConfig()
    stage1_model, stage1_labels, stage1_vit_name = load_model(cfg.stage1_model_path, num_classes=1)
    stage2_model, stage2_labels, stage2_vit_name = load_model(cfg.stage2_model_path, num_classes=3)
    stage1_tumor_index = find_tumor_index(stage1_labels)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        "index.html",
        build_page_context(request, body_class="page-home"),
    )


@app.post("/predict", response_class=HTMLResponse)
async def predict(request: Request, file: UploadFile = File(...)) -> HTMLResponse:
    start = time.perf_counter()
    contents = await file.read()
    if not file.content_type or not file.content_type.startswith("image/"):
        return templates.TemplateResponse(
            "index.html",
            build_page_context(
                request,
                body_class="page-home",
                error="Please upload a valid image file (PNG/JPG).",
            ),
        )
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except UnidentifiedImageError:
        return templates.TemplateResponse(
            "index.html",
            build_page_context(
                request,
                body_class="page-home",
                error="The uploaded file could not be decoded as an image.",
            ),
        )
    tensor = preprocess_image(image).to(DEVICE)
    previews = build_preprocess_previews(image)

    with torch.inference_mode():
        logits1 = stage1_model(tensor)
        prob1 = torch.sigmoid(logits1)[0].item()
        pred1 = 1 if prob1 >= 0.5 else 0
        conf1 = prob1 if pred1 == 1 else 1 - prob1

    tumor_label = stage1_labels.get(pred1, "tumor" if pred1 == stage1_tumor_index else "no_tumor")
    tumor_present = pred1 == stage1_tumor_index

    type_result = None
    type_probs = []
    ood_warning = None
    confidence_band = "Low"
    if tumor_present:
        with torch.inference_mode():
            logits2 = stage2_model(tensor)
            probs2 = torch.softmax(logits2, dim=1)[0]
            pred2 = int(torch.argmax(probs2).item())
            conf2 = float(probs2[pred2].item())
        type_result = {
            "label": stage2_labels.get(pred2, str(pred2)),
            "display_label": humanize_label(stage2_labels.get(pred2, str(pred2))),
            "confidence": conf2,
        }
        type_probs = [
            {
                "label": stage2_labels.get(idx, str(idx)),
                "display_label": humanize_label(stage2_labels.get(idx, str(idx))),
                "confidence": float(probs2[idx].item()),
            }
            for idx in range(len(stage2_labels))
        ]
        type_probs.sort(key=lambda item: item["confidence"], reverse=True)
        confidence_score = (conf1 + conf2) / 2.0
        if confidence_score < 0.7:
            confidence_band = "Low"
        elif confidence_score < 0.85:
            confidence_band = "Moderate"
        else:
            confidence_band = "High"
        if conf2 < OOD_CONF_THRESHOLD:
            ood_warning = (
                "Low confidence on tumor type. This image may be out-of-distribution "
                "or visually different from the training data."
            )
    elif conf1 < OOD_CONF_THRESHOLD:
        ood_warning = (
            "Low confidence on tumor detection. This image may be out-of-distribution "
            "or visually different from the training data."
        )
    elif conf1 >= 0.85:
        confidence_band = "High"
    else:
        confidence_band = "Moderate"

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    stage1_display_label = humanize_label(tumor_label)
    decision_summary = (
        f"Tumor signal detected. Highest subtype probability: {type_result['display_label']}."
        if tumor_present and type_result
        else "Stage 1 did not flag tumor on this MRI. Stage 2 was skipped by design."
    )

    global LAST_REPORT
    LAST_REPORT = {
        "filename": file.filename,
        "image_bytes": contents,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(DEVICE),
        "image_size": CFG.image_size,
        "stage1": {"label": tumor_label, "confidence": conf1, "present": tumor_present},
        "stage2": type_result,
        "stage2_probs": type_probs,
        "stage1_vit": stage1_vit_name,
        "stage2_vit": stage2_vit_name,
        "runtime_ms": elapsed_ms,
    }

    return templates.TemplateResponse(
        "result.html",
        build_page_context(
            request,
            body_class="page-result",
            filename=file.filename,
            tumor_present=tumor_present,
            tumor_label=tumor_label,
            stage1_display_label=stage1_display_label,
            tumor_confidence=conf1,
            type_result=type_result,
            type_probs=type_probs,
            confidence_band=confidence_band,
            confidence_score=(conf1 + type_result["confidence"]) / 2.0 if type_result else conf1,
            decision_summary=decision_summary,
            preprocess=previews,
            image_size=CFG.image_size,
            ood_warning=ood_warning,
            runtime_ms=elapsed_ms,
            report_timestamp=LAST_REPORT["timestamp"],
            device_name=str(DEVICE).upper(),
            stage1_model_name=stage1_vit_name,
            stage2_model_name=stage2_vit_name,
        ),
    )


@app.get("/report")
async def report() -> StreamingResponse:
    if LAST_REPORT is None:
        return StreamingResponse(iter([b"No report available"]), media_type="text/plain", status_code=404)

    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter
    c.setTitle("Brain Tumor MRI Report")

    # Page background and top banner
    c.setFillColor(colors.HexColor("#F2F4F7"))
    c.rect(0, 0, width, height, fill=1, stroke=0)
    c.setFillColor(colors.HexColor("#AFC6DA"))
    c.rect(0, height - 88, width, 88, fill=1, stroke=0)

    # Header
    c.setFillColor(colors.HexColor("#10263A"))
    c.setFont("Helvetica-Bold", 20)
    c.drawString(40, height - 52, "Brain Tumor MRI Report")
    c.setFont("Helvetica", 10)
    c.drawString(40, height - 68, "Generated by Brain Tumor MRI Assistant")

    # Metadata strip
    c.setFillColor(colors.white)
    c.roundRect(32, height - 160, width - 64, 56, 10, fill=1, stroke=0)
    c.setStrokeColor(colors.HexColor("#D4DDE6"))
    c.roundRect(32, height - 160, width - 64, 56, 10, fill=0, stroke=1)
    c.setFillColor(colors.HexColor("#244762"))
    c.setFont("Helvetica-Bold", 9)
    c.drawString(46, height - 126, "Filename")
    c.drawString(250, height - 126, "Timestamp")
    c.drawString(430, height - 126, "Device")
    c.setFont("Helvetica", 9)
    c.setFillColor(colors.HexColor("#1D3348"))
    c.drawString(46, height - 141, str(LAST_REPORT["filename"])[:30])
    c.drawString(250, height - 141, str(LAST_REPORT["timestamp"]))
    c.drawString(430, height - 141, str(LAST_REPORT["device"]).upper())

    # Image panel
    c.setFillColor(colors.white)
    c.roundRect(32, height - 474, 246, 300, 12, fill=1, stroke=0)
    c.setStrokeColor(colors.HexColor("#D4DDE6"))
    c.roundRect(32, height - 474, 246, 300, 12, fill=0, stroke=1)
    c.setFillColor(colors.HexColor("#244762"))
    c.setFont("Helvetica-Bold", 11)
    c.drawString(46, height - 196, "Input MRI")

    img = Image.open(io.BytesIO(LAST_REPORT["image_bytes"])).convert("RGB")
    c.drawImage(ImageReader(img), 46, height - 454, width=220, height=220)
    c.setFont("Helvetica", 9)
    c.setFillColor(colors.HexColor("#4D6F8A"))
    c.drawString(
        46,
        height - 466,
        f"Image size: {LAST_REPORT['image_size']} x {LAST_REPORT['image_size']}",
    )

    # Result panel
    c.setFillColor(colors.white)
    c.roundRect(292, height - 474, width - 324, 300, 12, fill=1, stroke=0)
    c.setStrokeColor(colors.HexColor("#D4DDE6"))
    c.roundRect(292, height - 474, width - 324, 300, 12, fill=0, stroke=1)
    c.setFillColor(colors.HexColor("#244762"))
    c.setFont("Helvetica-Bold", 12)
    c.drawString(308, height - 196, "Inference Summary")

    c.setFont("Helvetica-Bold", 10)
    c.setFillColor(colors.HexColor("#1D3348"))
    stage1 = LAST_REPORT["stage1"]
    stage1_conf = stage1["confidence"] * 100
    c.drawString(308, height - 220, f"Stage 1: {stage1['label'].title()}")
    c.setFont("Helvetica", 9)
    c.drawString(308, height - 234, f"Confidence: {stage1_conf:.2f}%")
    c.setFillColor(colors.HexColor("#DCE8F2"))
    c.roundRect(308, height - 246, 240, 8, 4, fill=1, stroke=0)
    c.setFillColor(colors.HexColor("#355F83"))
    c.roundRect(308, height - 246, 2.4 * stage1_conf, 8, 4, fill=1, stroke=0)

    if LAST_REPORT["stage2"] is not None:
        stage2 = LAST_REPORT["stage2"]
        stage2_conf = stage2["confidence"] * 100
        c.setFillColor(colors.HexColor("#1D3348"))
        c.setFont("Helvetica-Bold", 10)
        c.drawString(308, height - 268, f"Stage 2: {stage2['label'].title()}")
        c.setFont("Helvetica", 9)
        c.drawString(308, height - 282, f"Confidence: {stage2_conf:.2f}%")
        c.setFillColor(colors.HexColor("#DCE8F2"))
        c.roundRect(308, height - 294, 240, 8, 4, fill=1, stroke=0)
        c.setFillColor(colors.HexColor("#2E4F6B"))
        c.roundRect(308, height - 294, 2.4 * stage2_conf, 8, 4, fill=1, stroke=0)
    else:
        c.setFillColor(colors.HexColor("#1D3348"))
        c.setFont("Helvetica-Bold", 10)
        c.drawString(308, height - 268, "Stage 2: Not Applicable")

    # Stage 2 probability breakdown
    probs = LAST_REPORT.get("stage2_probs", [])
    if probs:
        c.setFillColor(colors.HexColor("#244762"))
        c.setFont("Helvetica-Bold", 10)
        c.drawString(308, height - 320, "Stage 2 Confidence Breakdown")
        y = height - 336
        for item in probs[:3]:
            label = str(item["label"]).title()
            conf_pct = float(item["confidence"]) * 100
            c.setFillColor(colors.HexColor("#1D3348"))
            c.setFont("Helvetica", 9)
            c.drawString(308, y, label)
            c.drawRightString(548, y, f"{conf_pct:.2f}%")
            c.setFillColor(colors.HexColor("#DCE8F2"))
            c.roundRect(308, y - 10, 240, 6, 3, fill=1, stroke=0)
            c.setFillColor(colors.HexColor("#355F83"))
            c.roundRect(308, y - 10, 2.4 * conf_pct, 6, 3, fill=1, stroke=0)
            y -= 22

    # Technical notes panel
    c.setFillColor(colors.white)
    c.roundRect(32, 96, width - 64, 92, 10, fill=1, stroke=0)
    c.setStrokeColor(colors.HexColor("#D4DDE6"))
    c.roundRect(32, 96, width - 64, 92, 10, fill=0, stroke=1)
    c.setFillColor(colors.HexColor("#244762"))
    c.setFont("Helvetica-Bold", 10)
    c.drawString(46, 170, "Technical Details")
    c.setFillColor(colors.HexColor("#1D3348"))
    c.setFont("Helvetica", 9)
    c.drawString(46, 154, f"Stage 1 model: {LAST_REPORT['stage1_vit']}")
    c.drawString(46, 140, f"Stage 2 model: {LAST_REPORT['stage2_vit']}")
    c.drawString(46, 126, f"Inference runtime: {LAST_REPORT['runtime_ms']:.0f} ms")

    # Footer disclaimer
    c.setStrokeColor(colors.HexColor("#AFC6DA"))
    c.line(40, 74, width - 40, 74)
    c.setFont("Helvetica-Oblique", 9)
    c.setFillColor(colors.HexColor("#4D6F8A"))
    c.drawString(40, 58, "Academic prototype. Not for clinical use.")
    c.drawRightString(width - 40, 58, "© 2026 PG2")

    c.showPage()
    c.save()
    buffer.seek(0)

    headers = {"Content-Disposition": "attachment; filename=brain_tumor_report.pdf"}
    return StreamingResponse(buffer, media_type="application/pdf", headers=headers)
