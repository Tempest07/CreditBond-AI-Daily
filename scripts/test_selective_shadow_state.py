import base64
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).absolute().parent))
import selective_shadow_state as state
from creditbond_ai import selective_signal_store as store


class ShadowRunnerStateTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out = self.root / "daily"
        self.seeds = self.root / "seeds"
        self.snapshot = self.root / "transfer.bin"
        self.curves, self.ncd = b"curve seed fixture", b"ncd seed fixture"
        curves = base64.b64encode(self.curves).decode()
        self.env = {"CREDITBOND_SHADOW_KEY": base64.b64encode(os.urandom(32)).decode(),
                    "CREDITBOND_SHADOW_NCD": base64.b64encode(self.ncd).decode(),
                    **{f"CREDITBOND_SHADOW_CURVES_{i+1}": chunk for i, chunk in
                       enumerate((curves[:7], curves[7:13], curves[13:]))}}
        self.enterContext(patch.dict(os.environ, self.env))
        self.enterContext(patch.multiple(state, HISTORY_SHA256=hashlib.sha256(self.curves).hexdigest(),
                                        NCD_SEED_SHA256=hashlib.sha256(self.ncd).hexdigest()))

    def forward_state(self, mode="forward"):
        shadow = self.out / "selective_shadow"
        with store._transaction(shadow) as conn:
            content = json.dumps({"mode": mode, "note": "private forward fixture"})
            for tenor in ("3Y", "5Y", "10Y", "20Y"):
                for track in store.TRACKS:
                    conn.execute("INSERT INTO shadow_signals VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                                 ("2026-12-03", tenor, track, "2026-12-02", "2026-12-09", "07:56",
                                  0, 1, 2.3, "ABSTAIN_GUARD", content, hashlib.sha256(content.encode()).hexdigest()))
            mirror = store.ncd_mirror_bytes(conn)
        (shadow / state.MIRROR).parent.mkdir()
        (shadow / state.MIRROR).write_bytes(mirror)
        return shadow

    def test_bad_seeds_or_key_fail_before_any_state_is_installed(self):
        for variable, value in (("CREDITBOND_SHADOW_CURVES_2", "!!!!"), ("CREDITBOND_SHADOW_CURVES_3", ""),
                                ("CREDITBOND_SHADOW_NCD", "YWJj"), ("CREDITBOND_SHADOW_KEY", "YWJj")):
            with self.subTest(variable=variable), patch.dict(os.environ, {variable: value}), self.assertRaises(ValueError):
                state.prepare(self.out, self.seeds)
            self.assertFalse(self.seeds.exists())
            self.assertFalse((self.out / "selective_shadow").exists())
        with self.assertRaises(ValueError):
            state.prepare(self.out, self.out / "raw")
        state.prepare(self.out, self.out / "selective_shadow/seed")
        self.assertEqual((self.out / "selective_shadow/seed" / state.HISTORY_NAME).read_bytes(), self.curves)
        self.assertFalse((self.out / "raw").exists())

    def test_wal_round_trip_leaves_replays_reports_and_seeds_out(self):
        shadow = self.forward_state()
        for folder in ("replay", "reports", "seed"):
            (shadow / folder).mkdir()
            (shadow / folder / "private-canary").write_bytes(b"not part of the checkpoint")
        with closing(sqlite3.connect(shadow / state.LEDGER)) as writer:
            self.assertEqual(writer.execute("PRAGMA journal_mode=WAL").fetchone()[0], "wal")
            writer.execute("INSERT INTO shadow_reruns VALUES (1,'D','at','slot',12)")
            writer.commit()
            self.assertTrue(Path(str(shadow / state.LEDGER) + "-wal").exists())
            state.seal(self.out, self.snapshot)
        self.assertNotIn(b"private forward fixture", self.snapshot.read_bytes())
        dest = self.root / "new-run"
        state.prepare(dest, self.seeds, self.snapshot)
        with closing(sqlite3.connect(dest / "selective_shadow" / state.LEDGER)) as restored:
            self.assertEqual(restored.execute("SELECT locked_rows FROM shadow_reruns").fetchone(), (12,))
        restored_files = {p.relative_to(dest / "selective_shadow") for p in (dest / "selective_shadow").rglob("*") if p.is_file()}
        self.assertEqual(restored_files, {state.LEDGER, state.MIRROR})
        self.assertEqual((self.seeds / state.NCD_SEED_NAME).read_bytes(), self.ncd)
        locked = (dest / "selective_shadow" / state.LEDGER).read_bytes()
        with self.assertRaises(FileExistsError):
            state.prepare(dest, self.seeds, self.snapshot)
        self.assertEqual((dest / "selective_shadow" / state.LEDGER).read_bytes(), locked)

    def test_tampered_snapshot_and_inconsistent_mirror_do_not_replace_state(self):
        shadow = self.forward_state()
        state.seal(self.out, self.snapshot)
        data = self.snapshot.read_bytes()
        self.snapshot.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        dest = self.root / "new-run"
        with self.assertRaisesRegex(ValueError, "authentication"):
            state.prepare(dest, self.seeds, self.snapshot)
        self.assertFalse((dest / "selective_shadow").exists())
        self.assertFalse(self.seeds.exists())
        self.snapshot.write_bytes(data)
        (shadow / state.MIRROR).write_bytes(b"invalid mirror")
        with self.assertRaisesRegex(ValueError, "mirror"):
            state.seal(self.out, self.snapshot)
        self.assertEqual(self.snapshot.read_bytes(), data)

    def test_replay_cannot_be_promoted_even_if_copied_to_the_forward_path(self):
        self.forward_state(mode="replay")
        with self.assertRaisesRegex(ValueError, "forward"):
            state.seal(self.out, self.snapshot)
        self.assertFalse(self.snapshot.exists())
        self.assertFalse((self.out / "raw").exists())


if __name__ == "__main__":
    unittest.main()
