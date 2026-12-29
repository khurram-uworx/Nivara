#!/usr/bin/env python3
"""Regression tests for the compose/runner leg map and waiver contract (#2067).

Run with: python -m unittest discover -s release -p "test_*.py" -v
"""
from __future__ import annotations

import importlib.util
import io
import json
import shutil
import sys
import tempfile
import unittest
import uuid
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

RELEASE_DIR = Path(__file__).resolve().parent


class ComposeBenchmarksTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="compose-benchmarks-test-")
        self.root = Path(self._tmp.name)
        release = self.root / "release"
        release.mkdir()
        shutil.copy2(RELEASE_DIR / "compose-benchmarks.py", release / "compose-benchmarks.py")
        shutil.copy2(RELEASE_DIR / "run-benchmarks.cmd", release / "run-benchmarks.cmd")
        self.from_dir = release / "vCurrent"
        self.baseline_dir = release / "v1.5.8"
        self.target_dir = release / "v1.5.9"
        self.from_dir.mkdir()
        self.baseline_dir.mkdir()
        self.compose = self._load_compose()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _load_compose(self):
        path = self.root / "release" / "compose-benchmarks.py"
        spec = importlib.util.spec_from_file_location(f"compose_benchmarks_{uuid.uuid4().hex}", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def _write_legs(self, folder: Path, *, exclude: dict[str, set[str]] | None = None) -> None:
        exclude = exclude or {}
        for leg, names in self.compose.OWNED_ARTIFACTS.items():
            for name in names:
                if name not in exclude.get(leg, set()):
                    (folder / name).write_text(f"{folder.name}:{leg}:{name}\n", encoding="utf-8")

    def _run_compose(self, *extra: str) -> tuple[int, str, str]:
        argv = [
            "compose-benchmarks.py",
            "--target", "1.5.9",
            "--from", "vCurrent",
            "--baseline", "v1.5.8",
            *extra,
        ]
        out, err = io.StringIO(), io.StringIO()
        old_argv = sys.argv
        try:
            sys.argv = argv
            with redirect_stdout(out), redirect_stderr(err):
                rc = self.compose.main()
        finally:
            sys.argv = old_argv
        return rc, out.getvalue(), err.getvalue()

    def _manifest(self) -> dict:
        return json.loads((self.target_dir / "benchmark-manifest.json").read_text(encoding="utf-8"))

    def test_leg_map_matches_runner_including_incident_silk(self) -> None:
        self.assertEqual(self.compose.check_leg_map_drift(self.root), [])
        self.assertIn("incident-silk", self.compose.LEG_ORDER)
        self.assertEqual(self.compose.OWNED_ARTIFACTS["incident-silk"], ["nivaraincident-silk.txt"])

    def test_leg_map_drift_fails_loudly(self) -> None:
        runner = self.root / "release" / "run-benchmarks.cmd"
        with runner.open("a", encoding="utf-8") as handle:
            handle.write("\ncall :maybe_run_leg extra-leg applicable\n")

        self.assertTrue(self.compose.check_leg_map_drift(self.root))
        rc, _out, err = self._run_compose("--dry-run")
        self.assertEqual(rc, 2)
        self.assertIn("drift", err)
        self.assertIn("extra-leg", err)

    def test_allow_missing_incident_silk_is_recognized(self) -> None:
        self._write_legs(self.baseline_dir, exclude={"incident-silk": {"nivaraincident-silk.txt"}})

        rc, out, err = self._run_compose("--allow-missing", "incident-silk")
        self.assertEqual(rc, 0, err + out)
        self.assertNotIn("unknown leg", err + out)
        entry = self._manifest()["legs"]["incident-silk"]
        self.assertEqual(entry["status"], "WAIVED_MISSING")
        self.assertEqual(entry["missing"], ["nivaraincident-silk.txt"])
        self.assertEqual(entry["copied_files"], {})
        status = (self.target_dir / "status.txt").read_text(encoding="utf-8")
        self.assertTrue(status.startswith("PASS_COMPOSED"))
        self.assertIn("waived_missing=1", status)
        summary = (self.target_dir / "run-summary.txt").read_text(encoding="utf-8")
        self.assertIn("leg=incident-silk class=waivable result=WAIVED_MISSING", summary)
        self.assertIn("missing=nivaraincident-silk.txt", summary)

    def test_waiver_copies_present_baseline_files_and_records_missing_names(self) -> None:
        missing = "pytorch-distilbert-sst.txt"
        self._write_legs(self.baseline_dir, exclude={"pytorch-refs": {missing}})

        rc, out, err = self._run_compose("--allow-missing", "pytorch-refs")
        self.assertEqual(rc, 0, err + out)
        owned = self.compose.OWNED_ARTIFACTS["pytorch-refs"]
        present = [name for name in owned if name != missing]
        for name in present:
            self.assertEqual(
                (self.target_dir / name).read_text(encoding="utf-8"),
                (self.baseline_dir / name).read_text(encoding="utf-8"),
            )
        self.assertFalse((self.target_dir / missing).exists())

        entry = self._manifest()["legs"]["pytorch-refs"]
        self.assertEqual(entry["status"], "WAIVED_MISSING")
        self.assertEqual(entry["missing"], [missing])
        self.assertEqual(sorted(entry["copied_files"]), sorted(present))
        self.assertTrue(
            all(src == str(self.baseline_dir.resolve()) for src in entry["copied_files"].values())
        )
        self.assertEqual(self._manifest()["totals"]["waived_copied_files"], len(present))

        summary = (self.target_dir / "run-summary.txt").read_text(encoding="utf-8")
        self.assertIn(f"leg=pytorch-refs class=waivable result=WAIVED_MISSING", summary)
        self.assertIn(f"missing={missing}", summary)
        self.assertNotIn("result=PASS", summary)
        status = (self.target_dir / "status.txt").read_text(encoding="utf-8")
        self.assertTrue(status.startswith("PASS_COMPOSED"))
        self.assertIn("waived_missing=1", status)
        self.assertIn(f"waived_copied_files={len(present)}", status)

    def test_required_incomplete_leg_does_not_forge_pass(self) -> None:
        missing = "pytorch-distilbert-sst.txt"
        self._write_legs(
            self.baseline_dir,
            exclude={"pytorch-refs": {missing}, "core": {"core.txt"}},
        )
        self._write_legs(self.from_dir, exclude={
            leg: set(names) for leg, names in self.compose.OWNED_ARTIFACTS.items()
        })

        rc, out, _err = self._run_compose("--require", "core,pytorch-refs")
        self.assertEqual(rc, 1)
        self.assertIn("Composition INVALID", out)
        self.assertFalse((self.target_dir / "status.txt").exists())
        self.assertFalse((self.target_dir / "pytorch-minilm.txt").exists())
        self.assertFalse((self.target_dir / "nivara-perf.json").exists())

    def test_waived_required_leg_requires_explicit_flag(self) -> None:
        self._write_legs(self.baseline_dir, exclude={"core": {"core.txt"}})
        self._write_legs(self.from_dir, exclude={
            leg: set(names) for leg, names in self.compose.OWNED_ARTIFACTS.items()
        })

        rc, _out, err = self._run_compose("--allow-missing", "core")
        self.assertEqual(rc, 2)
        self.assertIn("--waive-required", err)
        self.assertIn("core", err)
        self.assertFalse(self.target_dir.exists())

        rc, out, err = self._run_compose("--allow-missing", "core", "--waive-required")
        self.assertEqual(rc, 0, err + out)
        manifest = self._manifest()
        self.assertEqual(manifest["waived_required"], ["core"])
        self.assertTrue(manifest["waive_required"])
        entry = manifest["legs"]["core"]
        self.assertEqual(entry["status"], "WAIVED_MISSING")
        self.assertEqual(entry["missing"], ["core.txt"])
        self.assertEqual(entry["copied_files"], {"nivara-perf.json": str(self.baseline_dir.resolve())})
        self.assertEqual((self.target_dir / "nivara-perf.json").read_text(encoding="utf-8"),
                         (self.baseline_dir / "nivara-perf.json").read_text(encoding="utf-8"))
        self.assertFalse((self.target_dir / "core.txt").exists())
        summary = (self.target_dir / "run-summary.txt").read_text(encoding="utf-8")
        self.assertIn("waived_required=core", summary)
        self.assertIn("leg=core class=required result=WAIVED_MISSING", summary)
        self.assertNotIn("result=PASS", summary)
        status = (self.target_dir / "status.txt").read_text(encoding="utf-8")
        self.assertTrue(status.startswith("PASS_COMPOSED"))
        self.assertIn("waived_required=core", status)

    def test_waiver_prefers_fresh_files_and_require_fresh_blocks_baseline(self) -> None:
        fresh_name = self.compose.OWNED_ARTIFACTS["pytorch-refs"][0]
        missing = "pytorch-distilbert-sst.txt"
        self._write_legs(self.baseline_dir, exclude={"pytorch-refs": {missing}})
        self._write_legs(self.from_dir, exclude={
            leg: set(names) for leg, names in self.compose.OWNED_ARTIFACTS.items()
        })
        (self.from_dir / fresh_name).write_text("fresh:pytorch-evidence\n", encoding="utf-8")

        rc, out, err = self._run_compose("--allow-missing", "pytorch-refs")
        self.assertEqual(rc, 0, err + out)
        self.assertEqual((self.target_dir / fresh_name).read_text(encoding="utf-8"), "fresh:pytorch-evidence\n")
        entry = self._manifest()["legs"]["pytorch-refs"]
        self.assertEqual(entry["copied_files"][fresh_name], str(self.from_dir.resolve()))
        self.assertEqual(entry["missing"], [missing])

        shutil.rmtree(self.target_dir)
        rc, out, err = self._run_compose(
            "--allow-missing", "pytorch-refs", "--require-fresh", "pytorch-refs"
        )
        self.assertEqual(rc, 0, err + out)
        self.assertEqual(
            sorted(p.name for p in self.target_dir.glob("pytorch-*.txt")),
            [fresh_name],
        )
        entry = self._manifest()["legs"]["pytorch-refs"]
        self.assertEqual(entry["copied_files"], {fresh_name: str(self.from_dir.resolve())})
        self.assertIn("--require-fresh", entry["reason"])
        self.assertNotIn(missing, entry["copied_files"])

    def test_complete_legs_still_copy_whole_from_one_source(self) -> None:
        self._write_legs(self.baseline_dir)
        self._write_legs(self.from_dir, exclude={
            leg: set(names) for leg, names in self.compose.OWNED_ARTIFACTS.items()
        })
        for name in self.compose.OWNED_ARTIFACTS["core"]:
            (self.from_dir / name).write_text(f"fresh:{name}\n", encoding="utf-8")

        rc, out, err = self._run_compose(
            "--allow-missing", ",".join(
                leg for leg in self.compose.LEG_ORDER if leg not in ("core", "incident")
            ),
        )
        self.assertEqual(rc, 0, err + out)
        for name in self.compose.OWNED_ARTIFACTS["core"]:
            self.assertEqual((self.target_dir / name).read_text(encoding="utf-8"), f"fresh:{name}\n")
        entry = self._manifest()["legs"]["core"]
        self.assertEqual(entry["status"], "FRESH")
        self.assertEqual(entry["copied_from"], str(self.from_dir.resolve()))
        self.assertNotIn("copied_files", entry)
        self.assertNotIn("missing", entry)


if __name__ == "__main__":
    unittest.main()
