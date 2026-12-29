"""Run with python -m ml.data.inspect_datasets from the project root."""

import json
from pathlib import Path
from urllib.error import HTTPError

import duckdb

from ml.data.benchmarks import DATASETS, acquire


REQUIRED = ("repo", "instance_id", "base_commit", "problem_statement", "patch")


def inspect_split(path: Path) -> dict[str, object]:
    """Check the shared text columns before later steps depend on their types."""
    with duckdb.connect(":memory:") as db:
        rows = db.read_parquet(str(path))
        schema = dict(zip(rows.columns, map(str, rows.types), strict=True))
        invalid = [name for name in REQUIRED if schema.get(name) != "VARCHAR"]
        if invalid:
            raise ValueError(f"Missing or non-text columns: {', '.join(invalid)}")
        count = rows.aggregate("count(*)").fetchone()
        # Keep hints, patches and test answers out of the preview.
        preview = rows.project("repo, instance_id, base_commit").limit(1).fetchone()
        if count is None or preview is None:
            raise ValueError("Empty dataset split")
        return {
            "rows": count[0],
            "schema": schema,
            "first_record": dict(zip(REQUIRED[:3], preview, strict=True)),
        }


def main() -> None:
    for dataset in DATASETS:
        print(f"{dataset.name} [{dataset.split}] @ {dataset.revision}", flush=True)
        try:
            path, cached = acquire(dataset)
            print("Verified cache hit" if cached else "Downloaded and verified")
            print(json.dumps(inspect_split(path), indent=2))
        except HTTPError as error:
            raise SystemExit(f"Download failed with HTTP {error.code}. Retry later.") from None
        except (OSError, ValueError, RuntimeError, duckdb.Error) as error:
            raise SystemExit(f"Inspection stopped: {error}") from None


if __name__ == "__main__":
    main()
