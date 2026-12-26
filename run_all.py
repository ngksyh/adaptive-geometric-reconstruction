"""Verify or reproduce the experiments in a separate source-only directory."""

import argparse
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from tempfile import mkdtemp


ROOT = Path(__file__).resolve().parent
CURVES = Path("experiments/curvature_sampling")
LOCAL = Path("experiments/local_prediction")
LAB = Path("lab")
SUITES = {
    "01": (LOCAL, "test_step_a.Formulas"),
    "02a": (CURVES, ("test_run.Geometry", "test_geometry_gold.GeometryGold")),
    "b0": (CURVES / "b0", "test_heap_sampler.LocalUpdates"),
    "b1": (CURVES / "b1", "test_study.Allocation"),
    "b2": (CURVES / "b2", "test_experiment.B2"),
    "b3a": (CURVES / "b3a", "test_b3a.B3a"),
}
PANELS = ("02a", "b1", "b2", "b3a")
ARCHIVE_NOTE = "Archive audits are separate and require generated data. Use --audit after reproduction."


@dataclass(frozen=True)
class Step:
    args: tuple
    needs: tuple = ()
    produces: tuple = ()
    cwd: Path = Path(".")


def results(stage, name):
    folder = CURVES if stage == "02a" else CURVES / stage
    return folder / "results" / name


REPLAY = {stage: results(stage, "replay.json") for stage in ("02a", "b1")}
STAGE_STEPS = {
    "01": (Step((LOCAL / "step_a.py",), produces=(LOCAL / "runs/step_a/events.jsonl",)),),
    "02a": (Step((CURVES / "run.py",), produces=(REPLAY["02a"],)),),
    "b0": (
        Step((CURVES / "b0/verify.py",), (REPLAY["02a"],), (results("b0", "events.jsonl"),)),
        Step((CURVES / "b0/benchmark.py",), produces=(results("b0", "benchmark.csv"),)),
    ),
    "b1": (Step((CURVES / "b1/study.py",), produces=(REPLAY["b1"],)),),
    "b2": (Step((CURVES / "b2/experiment.py",), (REPLAY["b1"],), (results("b2", "final.csv"),)),),
    "b3a": (
        Step((CURVES / "b3a/run_b3a.py",), (results("b2", "final.csv"),), (results("b3a", "final.csv"),)),
        Step((CURVES / "b3a/benchmark.py",), produces=(results("b3a", "benchmark.csv"),)),
    ),
}
PREREQUISITES = {"b0": ("02a",), "b2": ("b1",), "b3a": ("b2",)}
EXTEND = Step((CURVES / "b1/extend06.py",), (REPLAY["b1"],), (results("b1", "peak06-1001.json"),))
SUPPLEMENT = Step((CURVES / "b2/supplement.py",), (results("b2", "final.csv"),),
                  (results("b2", "paired/additional.csv"),))
PANEL_STEPS = {
    "02a": Step((LAB / "build.py",), (REPLAY["02a"],), (LAB / "index.html",)),
    "b1": Step((LAB / "build_b1.py",), EXTEND.produces, (LAB / "b1.html",)),
    "b2": Step((LAB / "build_b2.py",), SUPPLEMENT.produces, (LAB / "b2.html",)),
    "b3a": Step((LAB / "build_b3a.py",), (results("b3a", "benchmark.csv"),), (LAB / "b3a.html",)),
}


def unittest_step(stage, test, needs=()):
    cwd, _ = SUITES[stage]
    tests = (test,) if isinstance(test, str) else test
    return Step(("-m", "unittest", "-v", *tests), needs, cwd=cwd)


AUDITS = {
    "01": (unittest_step("01", "test_step_a.Replay",
                        (LOCAL / "runs/step_a/events.jsonl", LOCAL / "runs/step_a/candidates.csv")),),
    "02a": (unittest_step("02a", "test_run.Artifacts",
                         tuple(results("02a", name) for name in ("replay.json", "events.jsonl", "checkpoints.csv"))),),
    "b0": (unittest_step("b0", "test_heap_sampler.Archives",
                        (results("b0", "events.jsonl"),)),),
    "b1": (Step((CURVES / "b1/verify.py",), (REPLAY["02a"], REPLAY["b1"])),),
    "b2": (unittest_step("b2", "test_experiment.Archives", (REPLAY["b1"],)),
           Step((CURVES / "b2/audit.py",), (REPLAY["b1"], results("b2", "final.csv")))),
    "b3a": (Step((CURVES / "b3a/audit.py",),
                 (results("b3a", "final.csv"), results("b3a", "archive_rejections.json"),
                  results("b2", "final.csv"))),),
}


def reproduction_plan(experiment=None, full=False, panels=()):
    included = set()

    def include(stage):
        for prerequisite in PREREQUISITES.get(stage, ()):
            include(prerequisite)
        included.add(stage)

    requested = tuple(SUITES) if full else ((experiment,) if experiment else ())
    for stage in requested:
        include(stage)
    for stage in panels:
        include(stage)
    steps = []
    for stage in SUITES:
        if stage in included:
            steps.extend(STAGE_STEPS[stage])
            if stage == "b1" and (full or stage in panels):
                steps.append(EXTEND)
            if stage == "b2" and (full or stage in panels):
                steps.append(SUPPLEMENT)
    steps.extend(PANEL_STEPS[stage] for stage in PANELS if stage in panels)
    return steps


def command(step):
    return [sys.executable, "-B", "-X", "utf8", *map(str, step.args)]


def run_step(step, root):
    for path in step.needs:
        if not (root / path).is_file():
            raise FileNotFoundError(f"Required generated file is missing: {root / path}")
    argv = command(step)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONOPTIMIZE", None)
    env["GEOMETRY_ROOT"] = str(root)
    subprocess.run(argv, cwd=root / step.cwd, env=env, check=True)
    for path in step.produces:
        if not (root / path).is_file():
            raise FileNotFoundError(f"Expected output was not generated: {root / path}")


def source_copy(destination, panels=()):
    # Historical scripts resolve data and outputs relative to their source file.
    # Never reuse generated experiment outputs.
    for directory in (*dict.fromkeys(path for path, _ in SUITES.values()), LAB):
        filenames = list((ROOT / directory).glob("*.py"))
        if directory == LAB:
            filenames += list((ROOT / directory).glob("*.template.html"))
            filenames += [ROOT / directory / name for name in ("template.html", "menu.html", "guide.html")]
        target = destination / directory
        target.mkdir(parents=True, exist_ok=True)
        for source in filenames:
            shutil.copyfile(source, target / source.name)
    if panels:
        # Keep the guide's published tables separate from regenerated results.
        for name in ("comparison.png", "compare.py", "experiment.py"):
            shutil.copyfile(ROOT / name, destination / name)
        (destination / "data").mkdir()
        for table in (ROOT / "data").glob("*.csv"):
            shutil.copyfile(table, destination / "data" / table.name)
        available = {PANEL_STEPS[p].produces[0].name for p in panels}
        menu = destination / LAB / "menu.html"
        def keep_link(match):
            name = match[1]
            return match[0] if name == "guide.html" or name in available else ""
        menu.write_text(re.sub(r'<a href="([^"#]+)(?:#[^"]+)?">[^<]*</a>',
                               keep_link, menu.read_text(encoding="utf8")), encoding="utf8")


def dependencies():
    missing = []
    for pin in (ROOT / "requirements.txt").read_text(encoding="utf8").splitlines():
        name, expected = pin.split("==")
        try:
            installed = version(name)
        except PackageNotFoundError:
            installed = "missing"
            missing.append(name)
        print(f"{name}: installed {installed}, recorded {expected}", flush=True)
    return missing


def show_plan(steps):
    for i, step in enumerate(steps, 1):
        print(f"{i}. {shlex.join(command(step))} (cwd: {step.cwd})")
        for required in step.needs:
            print(f"   needs {required}")
        for output in step.produces:
            print(f"   writes {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--quick", action="store_true", help="run the data-free unittest suites")
    modes.add_argument("--experiment", choices=SUITES, help="reproduce one stage and its prerequisites")
    modes.add_argument("--full", action="store_true", help="reproduce phases 01–B3a, including B1/B2 supplements")
    modes.add_argument("--audit", nargs="?", const="all", choices=("all", *SUITES),
                       help="validate already-generated data without rerunning experiments")
    parser.add_argument("--panel", action="append", choices=(*PANELS, "all"), default=[],
                        help="build selected offline HTML in the isolated run, with prerequisites")
    parser.add_argument("--output", type=Path, help="new directory for an isolated run (must not exist)")
    parser.add_argument("--archive-root", type=Path, help="source and data directory for --audit")
    parser.add_argument("--dry-run", action="store_true", help="print dependency status and commands without writing")
    args = parser.parse_args(argv)
    if not (args.quick or args.experiment or args.full or args.audit or args.panel):
        if args.dry_run:
            args.full = True
        else:
            parser.error("choose a mode or request a panel")
    if (args.quick or args.audit) and (args.panel or args.output):
        parser.error("--panel and --output are for reproduction")
    if args.archive_root and not args.audit:
        parser.error("--archive-root requires --audit")

    missing = dependencies()
    root = ROOT
    mode = "reproduction"
    if args.quick:
        mode = "quick"
        steps = [Step(("-m", "unittest", "discover"))]
    elif args.audit:
        mode = "audit"
        root = args.archive_root.resolve() if args.archive_root else ROOT
        steps = [step for stage in (SUITES if args.audit == "all" else (args.audit,))
                 for step in AUDITS[stage]]
        print(f"Audit directory: {root}", flush=True)
    else:
        panels = PANELS if "all" in args.panel else args.panel
        steps = reproduction_plan(args.experiment, args.full, panels)
        print(f"New isolated run: {args.output.resolve() if args.output else ROOT / '.repro' / 'run-*'}",
              flush=True)
    if args.dry_run:
        show_plan(steps)
        return 0
    if missing:
        parser.error("install dependencies with python -m pip install -r requirements.txt")
    try:
        if mode == "audit":
            absent = sorted({path for step in steps for path in step.needs if not (root / path).is_file()})
            if absent:
                raise FileNotFoundError(f"Audit data missing beneath {root}: " + ", ".join(map(str, absent)))
        if mode == "reproduction":
            if args.output:
                root = args.output.resolve()
                root.mkdir(parents=True, exist_ok=False)
            else:
                parent = ROOT / ".repro"
                parent.mkdir(exist_ok=True)
                root = Path(mkdtemp(prefix="run-", dir=parent))
            print(f"Writing only to: {root}", flush=True)
            source_copy(root, panels)
        for step in steps:
            print("+ " + shlex.join(command(step)), flush=True)
            run_step(step, root)
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"{mode} stopped in {root}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
