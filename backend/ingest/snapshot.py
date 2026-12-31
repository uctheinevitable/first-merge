"""Download public GitHub snapshots and read source files without extraction."""

import argparse
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from http.client import HTTPException, HTTPSConnection
from pathlib import Path, PurePosixPath
import stat
from tempfile import TemporaryDirectory
import time
from zipfile import BadZipFile, ZipFile
import zlib

from backend.ingest.github import GitHubClient, GitHubError, RateLimited, _delay


ROOT = Path(__file__).resolve().parents[2] / "snapshots"
MAX_DOWNLOAD = 64 * 1024**2
MAX_SOURCE = 256 * 1024**2
MAX_FILE = 2 * 1024**2


class SnapshotTooLarge(GitHubError):
    """The pinned archive exceeds a local limit. Retrying cannot reduce its size."""


def _download(name: str, sha: str, target: Path) -> None:
    # Never forward the API token or follow redirects to another host.
    for attempt in range(3):
        conn = HTTPSConnection("codeload.github.com", timeout=30)
        try:
            conn.request("GET", f"/{name}/zip/{sha}", headers={"User-Agent": "FirstMerge"})
            response = conn.getresponse()
            if response.status == 200:
                with target.open("xb") as output:
                    while block := response.read(64 * 1024):
                        if output.tell() + len(block) > MAX_DOWNLOAD:
                            raise SnapshotTooLarge("Snapshot exceeds the download limit.")
                        output.write(block)
                return
            headers = {k.lower(): v for k, v in response.getheaders()}
            delay = _delay(response.status, headers, response.read(4096), attempt)
            if delay is None:
                raise GitHubError(f"Snapshot download failed (HTTP {response.status}).")
            if attempt == 2 or delay > 120:
                raise RateLimited(delay)
        except (OSError, HTTPException, ValueError):
            raise GitHubError("Could not download or save the snapshot.") from None
        finally:
            conn.close()
        time.sleep(delay)


def _wanted(path: PurePosixPath) -> bool:
    if path.suffix == ".py":
        return True
    return path.suffix.lower() in {".md", ".rst"} and (
        (len(path.parts) == 1 and path.stem.lower() in {"readme", "contributing"})
        or path.parts[0] == "docs"
    )


@dataclass(frozen=True)
class Snapshot:
    repository_id: int
    commit_sha: str
    archive: Path
    cached: bool

    def files(
        self, *, select: Callable[[PurePosixPath], bool] = _wanted,
    ) -> Iterator[tuple[str, bytes]]:
        """Read selected regular files under the same path and size checks as indexing."""
        seen: set[str] = set()
        total = 0
        try:
            with ZipFile(self.archive) as source:
                for entry in source.infolist():
                    if entry.is_dir():
                        continue
                    root, _, name = entry.orig_filename.partition("/")
                    if (not root.endswith("-" + self.commit_sha)
                            or any(c in entry.orig_filename for c in "\\:\x00")
                            or any(part in {"", ".", ".."} for part in name.split("/"))):
                        raise GitHubError("Unexpected snapshot root or unsafe path.")
                    mode = stat.S_IFMT(entry.external_attr >> 16)
                    if mode not in (0, stat.S_IFREG) or not select(PurePosixPath(name)):
                        continue
                    if name in seen:
                        raise GitHubError("Duplicate snapshot path.")
                    seen.add(name)
                    total += entry.file_size
                    if entry.file_size > MAX_FILE or total > MAX_SOURCE:
                        raise SnapshotTooLarge("Snapshot source exceeds the size limit.")
                    yield name, source.read(entry)
        except (BadZipFile, RuntimeError, EOFError, zlib.error, UnicodeError, OSError):
            raise GitHubError("Could not read the snapshot ZIP.") from None


def fetch_snapshot(
    full_name: str, *, root: Path = ROOT, base_commit: str | None = None,
    allow_rename: bool = True,
) -> Snapshot:
    """Check public visibility even on cache hits. Never substitute HEAD for a missing commit."""
    client = GitHubClient()
    # Historical dataset names stay frozen even when GitHub changes the owner.
    repo_id, sha, canonical = client.snapshot_target(full_name, base_commit=base_commit)
    if not allow_rename and canonical.casefold() != full_name.casefold():
        raise GitHubError("The owner's community repository moved. Check its rules manually.")
    folder = root / str(repo_id)
    target = folder / f"{sha}.zip"
    if target.is_file():
        return Snapshot(repo_id, sha, target, True)
    folder.mkdir(parents=True, exist_ok=True)
    # Publish only after all selected files have been read and CRC-checked.
    with TemporaryDirectory(dir=folder) as staging:
        temp = Path(staging) / "download.zip"
        _download(canonical, sha, temp)
        for _ in Snapshot(repo_id, sha, temp, False).files():
            pass
        temp.replace(target)
    return Snapshot(repo_id, sha, target, False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", help="Public GitHub owner/repo")
    args = parser.parse_args()
    try:
        snapshot = fetch_snapshot(args.repository)
        print(f"Commit: {snapshot.commit_sha}")
        print(f"Archive: {snapshot.archive} (cache {'hit' if snapshot.cached else 'miss'})")
        count = 0
        for count, (name, data) in enumerate(snapshot.files(), start=1):
            if count <= 5:
                print(f"{ascii(name)} ({len(data)} bytes)")
        print(f"Source and documentation files: {count}")
    except (GitHubError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
