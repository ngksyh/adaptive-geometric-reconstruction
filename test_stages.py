"""Default unittest discovery, with one Python process per experiment."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from run_all import source_copy

from run_all import ARCHIVE_NOTE, CURVES, ROOT, SUITES, reproduction_plan, run_step, unittest_step


class StageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        print(ARCHIVE_NOTE, flush=True)

    def check(self, stage):
        run_step(unittest_step(stage, SUITES[stage][1]), ROOT)

    def test_01(self):
        self.check("01")

    def test_02a(self):
        self.check("02a")

    def test_b0(self):
        self.check("b0")

    def test_b1(self):
        self.check("b1")

    def test_b2(self):
        self.check("b2")

    def test_b3a(self):
        self.check("b3a")


class Plans(unittest.TestCase):
    def test_single_panel_has_only_available_links(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_copy(root, ("b3a",))
            menu = (root / "lab/menu.html").read_text(encoding="utf8")
            self.assertIn('href="b3a.html"', menu)
            self.assertIn('href="guide.html#02-a"', menu)
            for other in ("index.html", "b1.html", "b2.html"):
                self.assertNotIn(other, menu)
            for asset in ("comparison.png", "data/b3a-final.csv", "compare.py", "experiment.py"):
                self.assertTrue((root / asset).is_file())

    def test_b3a_plan_builds_prerequisites_in_order(self):
        steps = reproduction_plan("b3a")
        self.assertEqual([step.args[0] for step in steps], [
            CURVES / "b1/study.py", CURVES / "b2/experiment.py",
            CURVES / "b3a/run_b3a.py", CURVES / "b3a/benchmark.py",
        ])
        available = set()
        for step in steps:
            self.assertTrue(set(step.needs) <= available)
            available.update(step.produces)

    def test_panels_are_opt_in_and_include_generated_inputs(self):
        self.assertTrue(all(step.args[0].parent.name != "lab" for step in reproduction_plan(full=True)))
        steps = reproduction_plan(panels=("b1", "b2", "02a", "b3a"))
        available = set()
        for step in steps:
            self.assertTrue(set(step.needs) <= available)
            available.update(step.produces)
        self.assertEqual([step.args[0].name for step in steps[-4:]],
                         ["build.py", "build_b1.py", "build_b2.py", "build_b3a.py"])
