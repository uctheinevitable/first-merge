"""Compare Jina and BGE on the same fixed-window hybrid validation issues."""

import argparse
from copy import deepcopy
import json
from uuid import uuid4

import psycopg

from backend.index.embeddings import BGE, JINA
from backend.index.fixed_chunks import VERSION
from database.connection import connect
from database.queries.experiments import checkpoint
from ml.eval.checkpoints import model_settings, python_chunker
from ml.eval.chunking import paired_report
from ml.eval.pilot import REPORTS


def compare(conn: psycopg.Connection, jina: int, bge: int) -> dict[str, object]:
    """Allow only the model-specific fields to differ, including the explicit boundary pin."""
    original, left = checkpoint(conn, jina)
    alternate, right = checkpoint(conn, bge)
    expected = deepcopy(original)
    recipe = expected["settings"]
    if (original["method"] != "hybrid" or python_chunker(original) != VERSION
            or not isinstance(recipe, dict)
            or any(recipe.get(k) != v for k, v in model_settings(JINA).items())):
        raise ValueError("First run must use pinned Jina with hybrid retrieval and fixed windows")
    recipe.update(model_settings(BGE))
    if alternate != expected:
        raise ValueError("Expected matching BGE settings, hardware and validation sample")
    return paired_report(conn, jina, bge, original, (left, right), embeddings=True)


def main() -> None:
    """Save each comparison separately so partial reports cannot overwrite final ones."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jina", required=True, type=int)
    parser.add_argument("--bge", required=True, type=int)
    args = parser.parse_args()
    try:
        with connect() as conn:
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            result = compare(conn, args.jina, args.bge)
        REPORTS.mkdir(parents=True, exist_ok=True)
        path = REPORTS / f"embeddings-{args.jina}-{args.bge}-{uuid4().hex}.json"
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k != "paired_ids"}, indent=2))
        print(f"Report: {path}")
    except psycopg.Error as error:
        parser.exit(1, f"Database read failed ({error.sqlstate or type(error).__name__}).\n")
    except (ValueError, OSError) as error:
        parser.exit(1, f"Stopped: {error}\n")


if __name__ == "__main__":
    main()
