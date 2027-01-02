"""Reassemble the lossless prediction exports and validate each SHA-256."""
from pathlib import Path
import hashlib

root = Path(__file__).resolve().parent
for line in (root / "checksums.txt").read_text().splitlines():
    expected, name = line.split()
    target = root / name
    parts = [root / "chunks" / (target.name + "." + suffix) for suffix in ("aa", "ab")]
    payload = b"".join(part.read_bytes() for part in parts)
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"Corrupt export: {name}")
    if target.exists() and target.read_bytes() != payload:
        raise FileExistsError(f"Refusing to overwrite {name}")
    if not target.exists():
        target.write_bytes(payload)
    print(f"Verified {name}")
