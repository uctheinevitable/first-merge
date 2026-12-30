"""Sample data for ranking Python traceback locations without filesystem access."""

from uuid import UUID

import pytest

from backend.retrieve.tracebacks import boost
from database.queries.evaluation import Prediction


ITEMS = [
    Prediction(UUID(int=1), "other.py", 1, 5, 0.9),
    Prediction(UUID(int=2), "pkg/task.py", 1, 10, 0.8),
    Prediction(UUID(int=3), "pkg/task.py", 11, 20, 0.7),
    Prediction(UUID(int=4), "pkg/task.py", 20, 30, 0.6),
    Prediction(UUID(int=5), "tests/task.py", 20, 30, 0.5),
]


def test_windows_frames_preserve_overlapping_windows_and_original_ties() -> None:
    frame = r'  File "C:\work\pkg\task.py", line 20, in run'
    original = ITEMS.copy()
    assert boost(frame + "\n" + frame, original) == [ITEMS[i] for i in (2, 3, 1, 0, 4)]
    assert original == ITEMS


def test_named_file_without_matching_line_still_gets_path_priority() -> None:
    assert boost('File "/opt/pkg/task.py", line 50', ITEMS) == [
        ITEMS[i] for i in (1, 2, 3, 0, 4)
    ]


@pytest.mark.parametrize("text", [
    'File "task.py", line 20', 'File "unknown/task.py", line 20',
    'File "../pkg/task.py", line 20', 'File "pkg/task.py", line 0',
    'File "pkg/task.py", line 999999999999', "See pkg/task.py:20",
])
def test_ambiguous_unrelated_or_malformed_frames_leave_order_alone(text: str) -> None:
    assert boost(text, ITEMS) == ITEMS
