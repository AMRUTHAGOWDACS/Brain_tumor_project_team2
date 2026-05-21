import argparse
from pathlib import Path

from src.data import build_manifest_from_folder, write_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build manifest CSV from image folders")
    parser.add_argument("--input", type=Path, required=True, help="Root folder with class subfolders")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--patient-id-regex", type=str, default=r"patient(\\d+)")
    parser.add_argument("--allow-image-level", action="store_true")
    args = parser.parse_args()

    rows = build_manifest_from_folder(
        args.input,
        patient_id_regex=args.patient_id_regex,
        allow_image_level_fallback=args.allow_image_level,
    )
    write_manifest(rows, args.output)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
