"""Content-addressed blob storage under os/v2/blobs/aa/bb/<sha256><ext>."""

from __future__ import annotations

import hashlib
from pathlib import Path


class BlobStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def put_bytes(self, data: bytes, suffix: str = "") -> tuple[str, Path]:
        digest = hashlib.sha256(data).hexdigest()
        ext = suffix if (not suffix or suffix.startswith(".")) else f".{suffix}"
        dest = self.root / digest[:2] / digest[2:4] / f"{digest}{ext}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            tmp = dest.with_name(f".{dest.name}.tmp")
            tmp.write_bytes(data)
            tmp.replace(dest)
        return digest, dest

    def put_file(self, src: str | Path) -> tuple[str, Path]:
        p = Path(src)
        return self.put_bytes(p.read_bytes(), suffix=p.suffix)

    def path_for(self, digest: str, suffix: str = "") -> Path:
        ext = suffix if (not suffix or suffix.startswith(".")) else f".{suffix}"
        return self.root / digest[:2] / digest[2:4] / f"{digest}{ext}"

    def exists(self, digest: str, suffix: str = "") -> bool:
        return self.path_for(digest, suffix).exists()
