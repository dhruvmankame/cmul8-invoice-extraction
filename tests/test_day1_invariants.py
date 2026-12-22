from pathlib import Path
import pytest
from invoice_extract.contracts import validate_json_file
from invoice_extract.split import load_frozen_split


def test_frozen_split_counts_and_uniqueness():
    split = load_frozen_split(Path("artifacts/split_manifest.json"), Path("data/inv_cdip_350_ids.txt"))
    assert len(split.dev_ids) == 200
    assert len(split.test_ids) == 150
    assert len(split.all_ids) == 350
    assert set(split.dev_ids).isdisjoint(set(split.test_ids))
    assert len(split.manifest_sha256) == 64


def test_split_leakage_guard_blocks_cross_split_ids():
    split = load_frozen_split(Path("artifacts/split_manifest.json"))
    split.assert_only_split(list(split.dev_ids[:5]), "dev")
    split.assert_only_split(list(split.test_ids[:5]), "test")

    with pytest.raises(ValueError, match="Split leakage blocked"):
        split.assert_only_split([split.test_ids[0]], "dev")

    with pytest.raises(ValueError, match="Split leakage blocked"):
        split.assert_only_split([split.dev_ids[0]], "test")


def test_day1_schemas_validate_cleanly():
    assert validate_json_file(Path("artifacts/split_manifest.json"), "split_manifest.schema.json") == 1
    assert validate_json_file(Path("artifacts/chosen_fields.json"), "chosen_fields.schema.json") == 1
