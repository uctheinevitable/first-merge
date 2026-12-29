"""Download only the two pinned public benchmark splits."""

from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.error import HTTPError
from urllib.request import urlopen


CACHE = Path(__file__).resolve().parents[2] / "caches" / "datasets"


@dataclass(frozen=True)
class Dataset:
    """Pin both the source revision and the expected bytes of one benchmark split."""

    name: str
    split: str
    revision: str
    sha256: str
    size: int

    @property
    def url(self) -> str:
        return (
            f"https://huggingface.co/datasets/{self.name}/resolve/{self.revision}"
            f"/data/{self.split}-00000-of-00001.parquet"
        )


DATASETS = (
    Dataset(
        "princeton-nlp/SWE-bench", "train",
        "e48e2bd1e9fecd5bbd641e9414ac59da9f2e69f6",
        "0ba403a7060af657e1f0476937a703726c07da15b759836694b16e553705a10f",
        106606519,
    ),
    Dataset(
        "czlll/Loc-Bench_V1", "test",
        "5aab6905436ea1cd89d80f5b9176815a5d080880",
        "8df0833c2c1276c5837aab923d489ab97d7654529abe759d0f59242c4978a662",
        3084430,
    ),
)


def _verified(path: Path, dataset: Dataset) -> bool:
    if not path.is_file() or path.stat().st_size != dataset.size:
        return False
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest() == dataset.sha256


def _download(dataset: Dataset, path: Path) -> None:
    with urlopen(dataset.url, timeout=90) as response, path.open("wb") as output:
        while block := response.read(1024 * 1024):
            if output.tell() + len(block) > dataset.size:
                raise ValueError("Download exceeds pinned file size")
            output.write(block)


def cached_split(dataset: Dataset, cache: Path = CACHE) -> Path:
    """Verification must fail on missing or altered data without repairing the cache."""
    path = cache / dataset.name / dataset.revision / f"{dataset.split}.parquet"
    if not _verified(path, dataset):
        raise ValueError(f"Missing or invalid cached split: {dataset.name} [{dataset.split}]")
    return path


def acquire(dataset: Dataset, cache: Path = CACHE) -> tuple[Path, bool]:
    """Return the verified local path and whether it was already cached."""
    folder = cache / dataset.name / dataset.revision
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{dataset.split}.parquet"
    if _verified(target, dataset):
        return target, True

    with NamedTemporaryFile(dir=folder, delete=False) as temp:
        partial = Path(temp.name)
    try:
        for attempt in range(4):
            try:
                _download(dataset, partial)
                break
            except HTTPError as error:
                error.close()
                if error.code != 429:
                    raise
                delay = error.headers.get("Retry-After", "")
                wait = max(2 ** (attempt + 1), int(delay) if delay.isdecimal() else 0)
                if attempt == 3 or wait > 120:
                    raise RuntimeError("Rate limited. Rerun later to reuse verified files.") from None
                sleep(wait)
        if not _verified(partial, dataset):
            raise ValueError("Downloaded file failed size or SHA-256 verification")
        partial.replace(target)
        return target, False
    finally:
        partial.unlink(missing_ok=True)
