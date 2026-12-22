"""Load and strictly enforce the frozen 200-dev / 150-test INV-CDIP split manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

EXPECTED_TOTAL = 350
EXPECTED_DEV = 200
EXPECTED_TEST = 150
DEFAULT_MANIFEST = Path("artifacts/split_manifest.json")


@dataclass(frozen=True)
class FrozenSplit:
    manifest_path: Path
    manifest_sha256: str
    git_commit: str
    dev_ids: tuple[str, ...]
    test_ids: tuple[str, ...]
    all_ids: tuple[str, ...]
    documents_by_id: dict[str, dict]

    def ids_for(self, split: str) -> tuple[str, ...]:
        if split == "dev":
            return self.dev_ids
        if split == "test":
            return self.test_ids
        raise ValueError(f"Unsupported split '{split}'. Use 'dev' or 'test'.")

    def assert_only_split(self, doc_ids: list[str] | set[str], allowed_split: str) -> None:
        allowed = set(self.ids_for(allowed_split))
        bad = sorted(set(doc_ids) - allowed)
        if bad:
            raise ValueError(
                f"Split leakage blocked: {len(bad)} document ID(s) do not belong to '{allowed_split}' "
                f"(first 5: {bad[:5]})."
            )

    def run_metadata(self) -> dict[str, str]:
        return {
            "manifest_path": str(self.manifest_path),
            "manifest_sha256": self.manifest_sha256,
            "git_commit": self.git_commit,
        }


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def current_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "uncommitted"
    except Exception:
        return "uncommitted"


def load_frozen_split(
    manifest_path: Path = DEFAULT_MANIFEST,
    expected_ids_path: Path | None = Path("data/inv_cdip_350_ids.txt"),
) -> FrozenSplit:
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Frozen split manifest not found: {manifest_path}")

    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    dev_ids = list(raw["dev_ids"])
    test_ids = list(raw["test_ids"])

    if len(dev_ids) != EXPECTED_DEV:
        raise ValueError(f"Expected {EXPECTED_DEV} dev IDs, got {len(dev_ids)}")
    if len(test_ids) != EXPECTED_TEST:
        raise ValueError(f"Expected {EXPECTED_TEST} test IDs, got {len(test_ids)}")
    if len(set(dev_ids)) != EXPECTED_DEV:
        raise ValueError("Duplicate IDs found in dev_ids")
    if len(set(test_ids)) != EXPECTED_TEST:
        raise ValueError("Duplicate IDs found in test_ids")

    overlap = set(dev_ids) & set(test_ids)
    if overlap:
        raise ValueError(f"Overlap detected between dev_ids and test_ids: {sorted(overlap)[:5]}")

    all_ids = set(dev_ids) | set(test_ids)
    if len(all_ids) != EXPECTED_TOTAL:
        raise ValueError(f"Expected {EXPECTED_TOTAL} total unique IDs, got {len(all_ids)}")

    if expected_ids_path and Path(expected_ids_path).exists():
        expected = {
            line.strip()
            for line in Path(expected_ids_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        if all_ids != expected:
            missing = sorted(expected - all_ids)
            extra = sorted(all_ids - expected)
            raise ValueError(
                f"Split manifest does not match canonical 350 IDs (missing={missing[:5]}, extra={extra[:5]})"
            )

    docs_by_id = {doc["id"]: doc for doc in raw.get("documents", [])}
    if set(docs_by_id.keys()) != all_ids:
        raise ValueError("documents array IDs do not match dev_ids U test_ids")

    # Verify group integrity: no group_id may straddle dev and test
    group_splits: dict[str, set[str]] = {}
    for doc in raw["documents"]:
        group_splits.setdefault(doc["group_id"], set()).add(doc["split"])
    leaked_groups = [g for g, splits in group_splits.items() if len(splits) > 1]
    if leaked_groups:
        raise ValueError(f"Near-duplicate groups leaked across dev/test: {leaked_groups[:5]}")

    return FrozenSplit(
        manifest_path=manifest_path,
        manifest_sha256=compute_file_sha256(manifest_path),
        git_commit=current_git_commit(),
        dev_ids=tuple(dev_ids),
        test_ids=tuple(test_ids),
        all_ids=tuple(sorted(all_ids)),
        documents_by_id=docs_by_id,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify frozen 200/150 INV-CDIP split manifest.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--ids", type=Path, default=Path("data/inv_cdip_350_ids.txt"))
    args = parser.parse_args()

    split = load_frozen_split(args.manifest, args.ids)
    print(
        json.dumps(
            {
                "status": "ok",
                "dev_count": len(split.dev_ids),
                "test_count": len(split.test_ids),
                "total_count": len(split.all_ids),
                "manifest_sha256": split.manifest_sha256,
                "git_commit": split.git_commit,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
