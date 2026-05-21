import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

try:
    from torch.utils.data import Dataset
except ModuleNotFoundError:
    class Dataset:
        pass


@dataclass(frozen=True)
class ManifestRow:
    path: Path
    label: str
    patient_id: str


class MRIDataset(Dataset):
    def __init__(self, rows: List[ManifestRow], transform=None, label_to_index=None):
        self.rows = rows
        self.transform = transform
        if label_to_index is None:
            self.label_to_index = {label: idx for idx, label in enumerate(sorted({r.label for r in rows}))}
        else:
            self.label_to_index = label_to_index

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        from PIL import Image
        image = Image.open(row.path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        label_idx = self.label_to_index[row.label]
        return image, label_idx, row.patient_id


def read_manifest(path: Path) -> List[ManifestRow]:
    rows: List[ManifestRow] = []
    with path.open("r", newline="") as handle:
        reader = csv.DictReader(handle)
        for line in reader:
            rows.append(
                ManifestRow(
                    path=Path(line["path"]).expanduser().resolve(),
                    label=line["label"],
                    patient_id=line["patient_id"],
                )
            )
    return rows


def build_manifest_from_folder(
    folder: Path,
    patient_id_regex: str,
    allow_image_level_fallback: bool,
) -> List[ManifestRow]:
    rows: List[ManifestRow] = []
    regex = re.compile(patient_id_regex)

    for class_dir in sorted([p for p in folder.iterdir() if p.is_dir()]):
        for image_path in sorted(class_dir.glob("**/*")):
            if not image_path.is_file():
                continue
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            match = regex.search(image_path.name)
            if not match:
                if not allow_image_level_fallback:
                    raise ValueError(
                        f"Could not extract patient id from {image_path.name}. "
                        "Provide a manifest with patient_id or update the regex."
                    )
                patient_id = image_path.stem
            else:
                patient_id = match.group(1)
            rows.append(ManifestRow(path=image_path.resolve(), label=class_dir.name, patient_id=patient_id))
    return rows


def write_manifest(rows: List[ManifestRow], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "label", "patient_id"])
        writer.writeheader()
        for row in rows:
            writer.writerow({"path": str(row.path), "label": row.label, "patient_id": row.patient_id})


def extract_groups_labels(rows: List[ManifestRow]) -> Tuple[List[str], List[str]]:
    labels = [row.label for row in rows]
    groups = [row.patient_id for row in rows]
    return labels, groups
