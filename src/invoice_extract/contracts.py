"""Validate project artifacts and JSONL outputs against JSON Schemas."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from jsonschema import Draft202012Validator

SCHEMA_DIR = Path("schemas")


def load_validator(schema_name: str) -> Draft202012Validator:
    schema_path = SCHEMA_DIR / schema_name
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    return Draft202012Validator(schema)


def validate_json_file(file_path: Path, schema_name: str) -> int:
    validator = load_validator(schema_name)
    data = json.loads(file_path.read_text(encoding="utf-8"))
    errors = sorted(validator.iter_errors(data), key=lambda e: list(e.path))
    if errors:
        msgs = "; ".join(f"{list(e.path)}: {e.message}" for e in errors[:5])
        raise ValueError(f"Schema validation failed for {file_path} ({schema_name}): {msgs}")
    return 1


def validate_jsonl_file(file_path: Path, schema_name: str) -> int:
    validator = load_validator(schema_name)
    count = 0
    for idx, line in enumerate(file_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        errors = sorted(validator.iter_errors(record), key=lambda e: list(e.path))
        if errors:
            msgs = "; ".join(f"{list(e.path)}: {e.message}" for e in errors[:3])
            raise ValueError(f"{file_path}:{idx} failed {schema_name}: {msgs}")
        count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate CMUL8 data contracts.")
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/split_manifest.json"))
    parser.add_argument("--fields", type=Path, default=Path("artifacts/chosen_fields.json"))
    parser.add_argument("--extractions", type=Path, action="append", default=[])
    parser.add_argument("--proposals", type=Path, action="append", default=[])
    parser.add_argument("--changes", type=Path, action="append", default=[])
    args = parser.parse_args()

    results = {}
    results[str(args.manifest)] = validate_json_file(args.manifest, "split_manifest.schema.json")
    results[str(args.fields)] = validate_json_file(args.fields, "chosen_fields.schema.json")
    for p in args.extractions:
        results[str(p)] = validate_jsonl_file(p, "extraction_record.schema.json")
    for p in args.proposals:
        results[str(p)] = validate_jsonl_file(p, "grounded_proposal.schema.json")
    for p in args.changes:
        results[str(p)] = validate_jsonl_file(p, "review_change.schema.json")

    print(json.dumps({"status": "valid", "validated_records": results}, indent=2))


if __name__ == "__main__":
    main()
