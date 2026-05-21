import argparse
from pathlib import Path

from src.data import read_manifest, write_manifest, ManifestRow


def main() -> None:
    parser = argparse.ArgumentParser(description="Create Stage 1 manifest from Stage 2 manifest")
    parser.add_argument("--input", type=Path, required=True, help="Stage 2 manifest CSV")
    parser.add_argument("--output", type=Path, required=True, help="Stage 1 manifest CSV")
    args = parser.parse_args()

    rows = read_manifest(args.input)
    stage1_rows = []
    for row in rows:
        label = "no_tumor" if row.label.lower() in {"no_tumor", "notumor", "no-tumor"} else "tumor"
        stage1_rows.append(ManifestRow(path=row.path, label=label, patient_id=row.patient_id))

    write_manifest(stage1_rows, args.output)
    print(f"Wrote {len(stage1_rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
