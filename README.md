# Adaptive geometric reconstruction

**[Open the interactive lab](https://ngksyh.github.io/adaptive-geometric-reconstruction/)** · [Latest experiment · 02-B3a](https://ngksyh.github.io/adaptive-geometric-reconstruction/b3a.html) · [Study guide](https://ngksyh.github.io/adaptive-geometric-reconstruction/guide.html)

How should we spend the next measurement? We can refine a bend we already see, or check a gap where a feature might be hiding. This project studies that choice through small, reproducible experiments.

A narrow peak makes the trade-off visible. With 129 samples, a curvature rule missed six of twenty peaks. Reserving every fifth new sample for the widest gap found all twenty. On twelve of the fourteen curves where curvature alone found the peak, it also achieved a smaller final error than the rule with reserved checks.

![Uniform bisection had lower median error on waves. Curvature with widest-gap checks had lower median error on narrow peaks.](comparison.png)

**Explore the results offline.** [Download the repository ZIP](https://github.com/ngksyh/adaptive-geometric-reconstruction/archive/refs/heads/main.zip), extract it, and open **docs/b3a.html** in a modern browser. Select **Versions and reports** for 02-A, B1, B2 and the study guide. All four viewers include the recorded data. No Python installation or server is needed. GitHub displays HTML as source in the file browser.

[Study data](data/b3a-final.csv) · [Compare the strategies](compare.py) · [Build the offline viewers](#reproduction)

## What the experiments measure

The original prototype queries a scalar field in two dimensions. Later experiments isolate one decision on graphs of the form y = g(x) for x in [0, 1]. From 02-A onward, a query returns one exact point. Each method starts with nine equally spaced points and connects observations with straight segments. Most runs add 120 points, one query per point.

The main error is the largest absolute vertical difference between the curve and its reconstruction on a grid of 2,049 points. It can underestimate errors on very narrow features. We also record root mean square error and a discrete bidirectional Hausdorff estimate. A peak counts as found when a sample lies within one width parameter of its center. A hit alone says little about the accuracy of the reconstructed peak.

Only the evaluator sees the reference grid. The oracle control in 02-A additionally receives true curvature at measured points. No method can inspect an unmeasured peak through the evaluator.

## v0 · A coarse scan and open balls

**Question.** Can we reduce measurements by refining only cells near a provisional boundary?

**Method.** Scan a grid, interpolate zero crossings along edges, and center open balls at those inferred crossings. Track connections between overlapping balls, construct a polyline and refine selected cells. Compare against whole-grid refinement at the same final grid spacing.

**Finding.** On a circle, local refinement used 560 queries against 4,225 for the full grid, with approximately the same estimated distance error of 0.000286. A small separate circle fell entirely between initial observations and was missed. On another example, the balls connected two nearby components.

**Reflection.** A stable component count can coexist with missing geometry. This motivated a closer look at the information used to select each measurement. [Prototype](experiment.py) · [Results](data/v0.csv)

## 01 · Choosing one interval

**Question.** If a circle and a parabola fitted to nearby points disagree, does this identify a good place to measure?

**Method.** Freeze the initial observations and compare candidate decisions on 16 curves. This experiment uses sign tests and bisection to locate the curve. The offline evaluator tries alternative measurements separately.

**Finding.** The median paired difference in local gain was zero against both longest chord and curvature at two evaluation resolutions.

**Reflection.** These cases gave little reason to prioritize disagreement. We switched to direct point queries to separate the cost of locating the curve from the choice of where to sample. [Decisions](data/step-strategies.csv)

## 02-A · Curvature and local refinement

**Question.** Would knowing curvature make the selection problem easy?

**Method.** Compare horizontal width, chord length, estimated turning, a square-root curvature score and an oracle version on eight curves. Estimate curvature from the circle through three neighboring samples. Bisect the selected interval along x.

**Finding.** On the fixed narrow peak, width and chord found the center at samples 15 and 16. The three curvature methods missed it through sample 129, including the oracle.

**Reflection.** Curvature at observed nodes cannot describe every feature between them. Even the evaluation grid mattered. Increasing its size from 2,049 to 4,097 reversed the Hausdorff ranking of width and chord on that peak. [Checkpoints](data/02a.csv)

### Why use the square root of curvature?

Three observations can suggest very different local models. The points $(-1,1)$, $(0,0)$ and $(1,1)$ lie on both a unit circle and the parabola $y=x^2$. At the origin the circle has curvature 1 and the parabola has curvature 2. If we take two new measurements on the parabola at $x=\pm h$, the circle through those points and the origin has curvature $2/(1+h^2)$. It approaches 2 as the observations move closer. Filling in points from a fitted parabola would simply repeat our assumption.

For three noncollinear observations, let $A$ be the triangle area and $a,b,c$ its side lengths. The reciprocal circumradius estimates unsigned curvature.

$$
\hat\kappa = \frac{4A}{abc}.
$$

For a short circular arc of radius $R$ and chord length $\ell$, the maximum distance from the arc to its chord is the sagitta.

$$
e=R-\sqrt{R^2-\ell^2/4}\approx \frac{|\kappa|\ell^2}{8}.
$$

This suggests two different targets. Equal turning angles favor equal increments of $\int |\kappa|\,ds$. Equal local chord errors instead suggest equal increments of $\int\sqrt{|\kappa|}\,ds$, where $s$ is arc length. On short arcs of nearly constant curvature, the latter gives the score $\ell\sqrt{|\kappa|}$.

**Further reading.** Monika Ludwig, [*Asymptotic Approximation of Convex Curves; the Hausdorff Metric Case* (PDF)](https://dmg.tuwien.ac.at/ludwig/haus.pdf). Equation (1) credits L. Fejes Tóth for the leading term. For a closed, twice continuously differentiable planar convex curve with positive curvature, the best inscribed polygon with at most $n$ vertices has asymptotic Hausdorff error

$$
\delta_H \sim \frac{1}{8n^2}\left(\int_C \sqrt{ |\kappa|}ds\right)^2.
$$

Ludwig studies higher-order terms under stronger assumptions. The vertex count here describes an optimal approximation of a given curve. It does not bound the number of queries needed to discover unknown features.

Our greedy algorithm estimates this score and splits one interval at a time. It does not globally redistribute existing points. The derivation concerns geometric distance. Our main benchmark measures vertical error, which can differ substantially on steep slopes. A large gap can also look flat when every observation misses a peak.

## 02-B0 · Updating only nearby scores

**Question.** Can local updates preserve the choices of a full scan?

**Finding.** A heap with local score updates matched all 4,800 decisions in 02-A. At 2,049 samples on one multi-peak curve, median sampling time fell from 851.9 to 35.1 ms. Tracked peak memory rose from 392.9 to 1,335.5 KiB.

**Reflection.** The implementation trades memory for speed. Later comparisons use shared scanning implementations to keep the sampling rule separate from this optimization. [Benchmark](data/b0.csv)

## 02-B1 · Interval weights and batches

**Question.** Does balancing interval weights also balance approximation errors?

**Method.** Compare five weights under sequential updates and batches of eight. The DT score multiplies chord length by the mean of the square roots of endpoint curvatures. The earlier D score took the square root after averaging. Add twenty random peaks and twenty multiscale waves to the original eight cases.

**Finding.** Batching reduced DT weight dispersion in twelve of the forty new cases. Only four of those twelve also showed less variation in interval errors.

**Reflection.** Evenly distributed scores are a weak stopping signal. [Measurements](data/b1.csv)

### Peak 06 · A longer run

Would a larger budget rescue the missed peak? Both DT runs still missed it at 1,001 points. Inside the original gap containing the peak, each added just one point, at query 576. Its small prediction residual described one location. It left the peak almost entirely unresolved. [Extended run](data/peak06.csv)

## 02-B2 · Reserving measurements for exploration

**Question.** Can a small exploration budget recover peaks that refinement overlooks?

**Method.** R1 uses the midpoint of the widest horizontal gap every fifth addition. R2 samples uniformly within the central half of that gap. Both use DT otherwise. R3 adjusts the exploration share according to recent exploration residuals.

**Finding.** R1 hit all twenty random peaks. R2 hit all 400 trials across the same peaks. R3 missed 29 of 400. Adding midpoint exploration to width produced the same sample locations. For chord it tied on sixteen peaks and produced larger errors on four.

**Reflection.** Low recent residuals can encourage the algorithm to reduce exploration before it discovers a feature. The next experiment fixes the exploration budget and varies its location. [Results](data/b2.csv) · [Additional controls](data/b2-extra.csv)

## 02-B3a · Where to explore

**Question.** Does sampling across the domain work as well as checking the widest gap?

**Method.** S1 draws uniformly across the domain. S2 selects a gap using an equal mixture of probabilities proportional to width and squared width, then draws uniformly inside it. Both reserve 24 of 120 additions for exploration. Eight fixed regions track coverage, residuals, model changes and time since a measurement. This history has no influence on selection yet.

| Strategy | Random peak hits | Median peak error | Median wave error |
| --- | ---: | ---: | ---: |
| A · Widest gap | 20/20 | 0.031574 | 0.001193 |
| B · Longest chord | 20/20 | 0.008028 | 0.004401 |
| R0 · DT only | 14/20 | 0.003167 | 0.002843 |
| R1 · Widest midpoint | 20/20 | 0.003368 | 0.002199 |
| R2 · Widest central half | 400/400 | 0.003491 | 0.002222 |
| S1 · Uniform random | 371/400 | 0.003562 | 0.002991 |
| S2 · Weighted gaps | 379/400 | 0.003459 | 0.002840 |

**Finding.** Across twenty wave cases, A beat R1 on eighteen and tied on two. R1 beat A on all twenty narrow peaks. The median alone hides misses. The 95th percentile of maximum error on peaks was 0.00768 for R2 and 0.49148 for S2.

**Reflection.** Uniform spacing worked well when oscillations extended across the domain. Local refinement helped on isolated peaks once they were detected. At 129 points A gives a grid spacing of 1/128. Half this spacing is smaller than the minimum peak width in the random family, so this particular hit rate is expected. The 400 trials reuse twenty curves. They do not represent 400 independent shapes.

**What did the exploration budget cost?** R0 found fourteen peaks. On those fourteen, it finished with a smaller error than R1 in twelve cases and a larger error in two. R1 found the six that R0 missed. This comparison conditions on R0 succeeding. It suggests a trade-off, but we cannot tell in advance which curves would benefit from fewer checks. The experiment also changes later refinement decisions, so it cannot isolate the value of an individual check.

We also tested aliasing, a boundary peak, and scaled Bumps and Doppler functions. Uniform bisection saw only zeros at the first 17 points on the aliasing case, then reached a final error of 0.01885. The boundary peak was already hit by the initial grid. It only tests subsequent fitting. [All 3,328 trajectories](data/b3a-final.csv) · [Time and memory](data/b3a-benchmark.csv)

## Open questions

Can recent local model changes help decide when to revisit an area? Can we retain the coverage of the widest-gap rule while spending fewer queries in flat regions? Can the same interval selection rule transfer from function graphs to curves with several branches? These questions remain open in this project.

## Reproduction

Use Python 3.12.5 with the recorded package versions. Run commands from the repository root. The comparison reads the committed CSV and requires only the standard library.

~~~sh
python compare.py
python -m pip install -r requirements.txt
~~~

### Shared geometry and regression checks

[Shared geometry functions](experiments/curvature_sampling/geometry.py) cover chord length, three-point curvature, linear interpolation, area change and leftmost tie-breaking. Each strategy retains its original scoring rule. During migration, [the archive check](experiments/curvature_sampling/check_geometry_archives.py) matched 8,760 insertions across 73 selected historical trajectories. This checks numerical compatibility on those runs, not a guarantee for every input.

### Test a fresh copy

Either command runs the data-free tests for 01, 02-A, B0, B1, B2 and B3a. They check small in-memory trajectories and require no generated archives. Each stage runs in its own Python process so that historical scripts with the same module names remain independent.

~~~sh
python -m unittest discover
python run_all.py --quick
~~~

Archive checks are kept out of the quick suite. When a historical test file is run directly, its archive tests report a skip with the missing path if the input has yet to be generated. Use explicit audit mode when a missing archive should fail the command.

### Reproduce a stage

~~~sh
python run_all.py --experiment b3a --dry-run
python run_all.py --experiment 02a --panel 02a --output .repro/first-02a
python run_all.py --audit 02a --archive-root .repro/first-02a
~~~

Use `--experiment 01|02a|b0|b1|b2|b3a` for one stage and its prerequisites. For example, B3a regenerates B1, then B2, before running B3a. Dry-run prints installed and recorded dependency versions, commands and artifact dependencies without creating output. Each actual reproduction copies the existing scripts and viewer templates into a fresh directory under `.repro/`, or to the new directory named by `--output`. It stops at the first failure and prints the run directory for inspection.

Use `--full` for the full 01–B3a sequence including the B1 and B2 supplements. Add `--panel 02a|b1|b2|b3a` for a selected viewer, repeat the option for several, or use `--panel all` for all four. A viewer can also be requested on its own and automatically schedules its data and any required supplement. Generated viewers are in the run directory under `lab/`. Their menu links to the requested viewers only. The guide uses copies of the published tables in `data/`. Regenerated results stay under `experiments/`. Rebuilding all random trials can take several minutes. Timing and memory depend on the machine.

Audit mode reads an existing source and data directory and reports missing inputs as errors. With no stage argument, it checks all stages. The B1 audit compares against the 02-A replay and needs both archives in the same directory.

### Original script commands

The individual commands below are retained for historical reproduction. Run them in a separate disposable working copy. They write to fixed paths and can replace previous generated files. In particular, the legacy root `experiment.py` overwrites root outputs. It is excluded from `run_all.py --full`. The archived tables under `data/` remain separate.

~~~sh
python experiment.py
python experiments/local_prediction/step_a.py
python experiments/curvature_sampling/run.py
python experiments/curvature_sampling/b0/verify.py
python experiments/curvature_sampling/b0/benchmark.py
python experiments/curvature_sampling/b1/study.py
python experiments/curvature_sampling/b1/extend06.py
python experiments/curvature_sampling/b2/experiment.py
python experiments/curvature_sampling/b2/supplement.py
python experiments/curvature_sampling/b3a/run_b3a.py
python experiments/curvature_sampling/b3a/benchmark.py
python experiments/curvature_sampling/b3a/audit.py
python lab/build.py
python lab/build_b1.py
python lab/build_b2.py
python lab/build_b3a.py
~~~

Open the generated lab/b3a.html in a modern browser with gzip decompression support. Use Versions and reports to move between experiments. The viewers run locally and read embedded data. No server is required.
