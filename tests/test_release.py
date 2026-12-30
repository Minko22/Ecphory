import os
import tempfile
import unittest
import zipfile
from pathlib import Path

from scripts.build_release import FILES, ROOT, build


class ReleaseTest(unittest.TestCase):
    def test_only_distribute_reviewed_source_and_never_existing_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            marker = os.urandom(32)
            for name in FILES:
                dest = root / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes((ROOT / name).read_bytes())
            for name in (
                "data/assistant.db", "data/assistant.db-wal", "data/workspace/private.md",
                ".env", ".git/config", ".venv/pyvenv.cfg", "docs/progress_summary.md",
                "apps/assistant/local.txt", "tests/snapshot.json", "notes.zip",
            ):
                dest = root / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(marker)
            package = build(root)
            with zipfile.ZipFile(package) as archive:
                names = archive.namelist()
                self.assertEqual(len(names), len(set(names)))
                self.assertIn("Ecphory/启动助手.cmd", names)
                self.assertIn("Ecphory/christmas_eve/storage.py", names)
                for name in names:
                    self.assertTrue(name.startswith("Ecphory/"))
                    self.assertNotIn("data", Path(name).parts)
                    self.assertNotIn(marker, archive.read(name))
            self.assertEqual((root / "data/assistant.db").read_bytes(), marker)
