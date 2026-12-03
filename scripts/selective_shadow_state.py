"""Restore pinned seeds and transfer only the authenticated forward shadow ledger between runners."""
from __future__ import annotations

import argparse
import base64
import hashlib
import os
import sqlite3
import struct
import sys
import tempfile
from contextlib import closing
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from creditbond_ai.selective_signal import HISTORY_NAME, HISTORY_SHA256
from creditbond_ai.selective_signal_store import NCD_SEED_NAME, NCD_SEED_SHA256, ncd_mirror_bytes


MAGIC = b"creditbond-shadow-state-v1\0"
LEDGER = Path("ledger/selective_shadow.sqlite")
MIRROR = Path("raw_sidecar/LOCAL_CURVE_NCD_AAA_1Y.csv")


def _secret(*names: str) -> bytes:
    chunks = [os.environ.get(name, "") for name in names]
    if not all(chunks):
        raise ValueError(f"Missing required secret: {', '.join(names)}")
    try:
        return base64.b64decode("".join(chunks), validate=True)
    except ValueError:
        raise ValueError(f"Invalid base64 secret: {', '.join(names)}") from None


def _cipher() -> AESGCM:
    key = _secret("CREDITBOND_SHADOW_KEY")
    if len(key) != 32:
        raise ValueError("CREDITBOND_SHADOW_KEY requires 32 decoded bytes")
    return AESGCM(key)


def _seeds() -> dict[str, bytes]:
    curves = _secret(*(f"CREDITBOND_SHADOW_CURVES_{n}" for n in (1, 2, 3)))
    ncd = _secret("CREDITBOND_SHADOW_NCD")
    for data, digest, name in ((curves, HISTORY_SHA256, HISTORY_NAME), (ncd, NCD_SEED_SHA256, NCD_SEED_NAME)):
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Seed SHA-256 mismatch: {name}")
    return {HISTORY_NAME: curves, NCD_SEED_NAME: ncd}


def _install_seeds(dest: Path, seeds: dict[str, bytes]) -> None:
    if dest.exists():
        # Existing seeds are immutable; reusing them never overwrites other files.
        for name, data in seeds.items():
            path = dest / name
            if path.is_symlink() or path.read_bytes() != data:
                raise ValueError(f"Existing seed mismatch: {name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        staged = Path(temp) / "seeds"
        staged.mkdir()
        for name, data in seeds.items():
            (staged / name).write_bytes(data)
        staged.rename(dest)


def _check_checkpoint(database: Path, mirror: bytes) -> None:
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok" or conn.execute("PRAGMA foreign_key_check").fetchone():
            raise ValueError("Invalid shadow SQLite checkpoint")
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
        if tables != {"shadow_signals", "shadow_settlements", "shadow_reruns", "ncd_versions", "ncd_bootstrap"}:
            raise ValueError("Unexpected forward ledger schema")
        # Require complete issued days; an empty/replay-only run cannot advance the forward checkpoint.
        if not conn.execute("SELECT 1 FROM shadow_signals LIMIT 1").fetchone() or conn.execute(
            "SELECT 1 FROM shadow_signals GROUP BY signal_date HAVING count(*) != 12 LIMIT 1"
        ).fetchone():
            raise ValueError("No complete forward ledger")
        for payload, expected, mode in conn.execute(
            "SELECT payload_json, payload_sha256, json_extract(payload_json, '$.mode') FROM shadow_signals"
        ):
            if mode != "forward" or hashlib.sha256(payload.encode()).hexdigest() != expected:
                raise ValueError("Invalid forward signal snapshot")
        if ncd_mirror_bytes(conn) != mirror:
            raise ValueError("NCD mirror differs from the ledger snapshot")


def seal(out_dir: Path, snapshot: Path) -> None:
    cipher = _cipher()
    root = out_dir.resolve()
    shadow = root / "selective_shadow"
    database, csv_path = shadow / LEDGER, shadow / MIRROR
    if any(path.resolve(strict=True) != path for path in (database, csv_path)):
        raise ValueError("Shadow state must reside in the forward sidecar directory")
    snapshot = snapshot.resolve()
    if snapshot.is_relative_to(root):
        raise ValueError("Place the sealed artifact outside the daily data directory")
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=snapshot.parent) as temp:
        backup = Path(temp) / "forward.sqlite"
        with (closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as source,
              closing(sqlite3.connect(backup)) as dest):
            source.backup(dest)
            dest.execute("PRAGMA journal_mode=DELETE")
        mirror = csv_path.read_bytes()
        _check_checkpoint(backup, mirror)
        db = backup.read_bytes()
        # Fixed-order length framing has no archive member names or extraction paths.
        payload = struct.pack(">QQ", len(db), len(mirror)) + db + mirror
        nonce = os.urandom(12)
        staged = Path(temp) / "state.sealed"
        staged.write_bytes(MAGIC + nonce + cipher.encrypt(nonce, payload, MAGIC))
        os.replace(staged, snapshot)


def prepare(out_dir: Path, seed_dir: Path, snapshot: Path | None = None) -> None:
    cipher = _cipher()
    seeds = _seeds()
    root = out_dir.resolve()
    shadow = root / "selective_shadow"
    if shadow.exists() or shadow.is_symlink():
        raise FileExistsError("Restore requires a fresh selective_shadow directory")
    seed_dir = seed_dir.absolute()
    if seed_dir.resolve() != seed_dir or (seed_dir.is_relative_to(root) and seed_dir != shadow / "seed"):
        raise ValueError("Use a dedicated seed directory outside daily data or selective_shadow/seed")
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        staged = Path(temp) / "selective_shadow"
        staged.mkdir()
        if snapshot is not None:
            sealed = snapshot.read_bytes()
            if not sealed.startswith(MAGIC) or len(sealed) < len(MAGIC) + 12 + 16:
                raise ValueError("Invalid shadow checkpoint envelope")
            nonce = sealed[len(MAGIC):len(MAGIC) + 12]
            try:
                payload = cipher.decrypt(nonce, sealed[len(MAGIC) + 12:], MAGIC)
            except InvalidTag:
                raise ValueError("Shadow checkpoint authentication failed") from None
            if len(payload) < 16:
                raise ValueError("Invalid checkpoint lengths")
            db_size, csv_size = struct.unpack_from(">QQ", payload)
            if not db_size or not csv_size or len(payload) != 16 + db_size + csv_size:
                raise ValueError("Invalid checkpoint lengths")
            db_path, csv_path = staged / LEDGER, staged / MIRROR
            db_path.parent.mkdir()
            csv_path.parent.mkdir()
            db_path.write_bytes(payload[16:16 + db_size])
            mirror = payload[16 + db_size:]
            csv_path.write_bytes(mirror)
            _check_checkpoint(db_path, mirror)
        _install_seeds(staged / "seed" if seed_dir == shadow / "seed" else seed_dir, seeds)
        staged.rename(shadow)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    setup = commands.add_parser("prepare")
    setup.add_argument("--out-dir", required=True, type=Path)
    setup.add_argument("--seed-dir", required=True, type=Path)
    setup.add_argument("--snapshot", type=Path)
    save = commands.add_parser("seal")
    save.add_argument("--out-dir", required=True, type=Path)
    save.add_argument("--snapshot", required=True, type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.out_dir, args.seed_dir, args.snapshot)
    else:
        seal(args.out_dir, args.snapshot)


if __name__ == "__main__":
    main()
