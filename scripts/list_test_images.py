import argparse
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DataConfig, TrainConfig
from src.data import read_manifest, extract_groups_labels
from src.split import stratified_group_split_three


def sample_test_paths(manifest: Path, seed: int, num_samples: int, test_folder_only: bool):
    rows = read_manifest(manifest)
    labels, groups = extract_groups_labels(rows)
    _, _, test_idx = stratified_group_split_three(labels, groups, seed=seed)
    test_rows = [rows[i] for i in test_idx]
    if test_folder_only:
        test_rows = [row for row in test_rows if "/test/" in str(row.path)]
    random.seed(seed)
    picks = random.sample(test_rows, k=min(num_samples, len(test_rows)))
    return [row.path for row in picks]


def main() -> None:
    parser = argparse.ArgumentParser(description="List random unseen test images")
    parser.add_argument("--stage", choices=["1", "2"], default="2")
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-folder-only", action="store_true", help="Filter to .../test/... paths only")
    args = parser.parse_args()

    cfg = TrainConfig()
    data_cfg = DataConfig()
    manifest = data_cfg.stage1_manifest if args.stage == "1" else data_cfg.stage2_manifest
    paths = sample_test_paths(
        manifest,
        seed=cfg.seed,
        num_samples=args.num_samples,
        test_folder_only=args.test_folder_only,
    )
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
