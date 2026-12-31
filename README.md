# combine-jax

Statistical inference on a float64 JAX likelihood imported from CMS Combine
workspaces, run with Combine's own commands: replace `combine` by `combine-jax`.

```bash
combine     -M MultiDimFit workspace.root --algo grid --points 30 ...
combine-jax -M MultiDimFit workspace.root --algo grid --points 30 ...
```

Native Combine comparisons remain the numerical oracle. Unsupported RooFit
classes raise errors rather than being approximated. See [DESIGN.md](DESIGN.md)
for conventions and limitations.

## What is implemented

| Method | Supported | Not yet supported |
|---|---|---|
| `-M AsymptoticLimits` | `--run both` (the default, as Combine), `observed`, `expected` (post-fit Asimov, or pre-fit with `--noFitAsimov`), `blind`; one POI | `-t -1` with the limits that read the data |
| `-M MultiDimFit` | Asimov data (`-t -1`), toys (`-t N`, see [below](#toys-and-goodness-of-fit)), a selected dataset (`-D`, with `--snapshotName`) or, as Combine without `-t` and `-D`, the observed `data_obs`; `--algo none` (the default: the global fit only), `grid`, `singles`, `impact` | contours, toys with impacts |
| `-M GoodnessOfFit` | `--algo saturated`, on data, an Asimov or toys; `--fixedSignalStrength` | `KS`, `AD` |
| `-M GenerateOnly` | runs native Combine with the same arguments | |

Any other `-M` method (FitDiagnostics, Significance, ...) exits
with an error that lists the implemented ones.

These Combine options keep their meaning: the workspace given positionally or
with `-d/--datacard`, or a text datacard in its place (converted first by the native stack's
`text2workspace.py`, as Combine does: `-m`, `--for-fits` for MultiDimFit, `-v` above 1
as `--verbose v-1`, then the `--text2workspace` options), `--redefineSignalPOIs`, `-P/--parameters`, `-m/--mass`,
`--setParameters` (also `rgx{regex}=value`), `--setParameterRanges`, `--freezeParameters`
(also `rgx{regex}`, `var{regex}`, `allConstrainedNuisances` and RooMultiPdf indices, which then keep
their value and are not profiled), `--freezeNuisanceGroups`, `--freezeWithAttributes`,
`-t -1` (written as `iToy` -1), `-D/--dataset`,
`--snapshotName`, `--points`, `--gridPoints`, `--alignEdges`
(default 0, as in Combine), `--firstPoint`, `--lastPoint`, `--saveNLL`,
`--saveSpecifiedNuis` and `--saveSpecifiedIndex` (grid and none: the nuisances, or `all`, and the
RooCategory indices at each point's fit), `--expectSignal` (with `-t -1`, the Asimov at r = X; on
AsymptoticLimits the pre-fit expected limits do not depend on it, as in Combine),
`--saveWorkspace`, `--saveFitResult` (none and singles, see [below](#multidimfit)), `--robustFit`, `--floatOtherPOIs`, `--saveInactivePOI`, `--X-rtd`, `--rMax`,
`-C/--cl`, `--rAbsAcc`, `--rRelAcc`, `-s/--seed` (default 123456), `-n/--name`,
`--cminDefaultMinimizerType Minuit2`, `--cminDefaultMinimizerTolerance` and
`--cminDiscreteMinTol`. `--cminDefaultMinimizerStrategy` keeps its meaning and
Combine's default 1, and `--cminFallbackAlgo` continues a failed fit as Combine does (see
[below](#combines-minimizer-options-and-patterns)). Output files are named
as Combine names them, for example `higgsCombineTest.MultiDimFit.mH120.root` (`-m` defaults to 120, as in Combine).

Options with no Combine equivalent are listed under **Non-native combine-jax
options** in `--help`. The common ones are `--backend auto|cpu|gpu` (default auto: the GPU
when JAX sees one, else the CPU; the JSON report records which),
`--discrete-policy profile|fixed|reject` for RooMultiPdf (default profile, as Combine), `--threads`,
`--host-memory-limit-gib`, `--output`, `--workdir`, `--show-progress` and
`--jax-channel-card` (a datacard used only to cross-check the channel set).
`--algo batch-impacts` is also non-native: it runs many impact fits in one job
(without `-P`, the POI and every floating parameter) and writes them under
combineTool's file names, so `combineTool.py -M Impacts ... -o impacts.json` collects
them (see below). `--jax-impact-top N` ranks the parameters by Hesse impact and
fits the leaders until the N largest impacts are settled (see below).
`--impact-method auto|profile|batched|hesse` and `--impact-batch` choose how impacts are
computed (see below).
Earlier spellings (`--workspace`, `--poi`) are still accepted.

## Install with pip

A Python 3.11+ virtual environment on Linux x86-64 (glibc 2.28 or newer) needs nothing else:
no CMSSW, CVMFS or LCG view.

```bash
python3 -m venv cj && source cj/bin/activate
pip install "combine-jax[standalone] @ git+https://github.com/DickyChant/combine-jax.git"        # CPU
pip install "combine-jax[standalone,cuda] @ git+https://github.com/DickyChant/combine-jax.git"   # or with CUDA 12 JAX
combine-jax -M MultiDimFit datacard.txt --redefineSignalPOIs r -t -1 --setParameters r=1 \
  --algo grid --points 30 --setParameterRanges r=0,3 --backend cpu
```

This is pip mode, used whenever no `--runtime` (or `DHI_COMBINE_JAX`) is given. Every stage
runs in the venv's interpreter, each in its own process as before:
- **Native Combine:** the [higgs-combine-tool](https://github.com/DickyChant/combine_pypi) wheel
  11.1.0.post1 (11.0.0.post1 and post2 are also accepted), on pip ROOT 6.40 (`root==0.1a12`). That wheel is
  Combine v11.1.0 with the createHistogram fix of
  [cms-analysis/HiggsAnalysis-CombinedLimit#1345](https://github.com/cms-analysis/HiggsAnalysis-CombinedLimit/pull/1345)
  backported. Without the fix, ROOT 6.36 and later scale the pre-fit Asimov of variable-width
  RooHistPdf shapes, and vertical-morphing template caches, by the bin width; with it they follow
  v10.3.3. Released v11 (v11.1.0 included) does not have the fix yet, so pip mode refuses any other
  Combine version. The wheels from 11.0.0.post2 on also fix ROOT 6.40's PyROOT in `text2workspace.py`
  (formula `rateParam`s naming a later parameter) and in `combineTool.py -M Impacts`.
  The wheel is a GitHub release asset, not on PyPI.
- **JAX:** JAX 0.12.0 from pip.

The importer follows ROOT 6.40's conventions here: its RooCBShape formula, and rejecting an
analytic Barlow-Beeston solution outside its bounds, where ROOT 6.30 clips it. The ROOT
distribution on PyPI is still labelled alpha by the ROOT project.

## Install with pip in a CMSSW area

In a CMSSW release with Python 3.11 or later and a CUDA build, pip installs combine-jax into the
area's scram-venv, and native Combine is the area's own build on the release's ROOT. Tested with
CMSSW_17_0_0 (Python 3.12, ROOT 6.36.13, CUDA 12.9.2) and Combine v11.1.0:

```bash
export SCRAM_ARCH=el9_amd64_gcc13
cmsrel CMSSW_17_0_0
cd CMSSW_17_0_0/src
cmsenv
git -c advice.detachedHead=false clone --depth 1 --branch v11.1.0 \
  https://github.com/cms-analysis/HiggsAnalysis-CombinedLimit.git HiggsAnalysis/CombinedLimit
# Recommended: the createHistogram fix (#1345), merged after v11.1.0
curl -sSfL https://github.com/cms-analysis/HiggsAnalysis-CombinedLimit/commit/ea37feee56a0552210b17ad8f058e9cc88a9fcde.patch \
  | git -C HiggsAnalysis/CombinedLimit apply --whitespace=nowarn --include='src/*'
scram b -j4
scram-venv
cmsenv
pip install --ignore-installed "combine-jax[jax] @ git+https://github.com/DickyChant/combine-jax.git"   # CPU
pip install --ignore-installed "combine-jax[cuda] @ git+https://github.com/DickyChant/combine-jax.git"  # or GPU
combine-jax -M MultiDimFit datacard.txt --redefineSignalPOIs r -t -1 --setParameters r=1 \
  --algo grid --points 30 --setParameterRanges r=0,3 --backend cpu
```

`--ignore-installed` puts JAX 0.12.0 with its own numpy 2, scipy and pandas in the venv: the
release's jax 0.9.0.1 needs numpy 2 but CMSSW_17_0_0 ships numpy 1.26.4, and its jitted programs
fail (`jax.jit(lambda x: jnp.zeros(x.shape[0]) + x)(jnp.ones(3))` raises
`asarray() got an unexpected keyword argument 'copy'`). The venv's packages come first in the
area's Python, so its other numpy-1 externals (TensorFlow, for instance) do not import there.
ROOT and Combine are the release's and the area's; `[cuda]` adds NVIDIA's CUDA 12.9 libraries
from pip. CMSSW_16_0_0, Combine v11.1.0's documented release, has Python 3.9, too old for JAX
0.12. Combine v11.1.0 lacks the createHistogram fix (#1345); the `curl` line applies its source
changes (commit `ea37fee`; the pull request's two later commits change formatting and tests only).
The native stage asks the area's library whether it has the fix: with it, nothing is changed;
without it, the pre-fit Asimov is corrected as a recorded deviation (see below).

## Install an isolated runtime

The CMSSW runtime below keeps native Combine v10.3.3 on ROOT 6.30 as the native reference, as
used for the validation in this README. On an EL9 CERN node with CVMFS, start from this public checkout and an installed
**Combine v10.3.3 / CMSSW_14_1_0_pre4 / ROOT 6.30** release. No private wheel,
model artifact or validation report is required. The native release is read-only.
Choose a node-local or other sufficiently large runtime prefix (about 2 GB).
The source build requires a C++17 compiler, Boost and Eigen headers, available on
lxplus. Internet access is needed at installation time only.

```bash
git clone https://github.com/DickyChant/combine-jax.git
cd combine-jax
bash scripts/setup_runtime.sh \
  --prefix /your/scratch/combine-jax-runtime \
  --native-cmssw /your/software/CMSSW_14_1_0_pre4
source /your/scratch/combine-jax-runtime/setup.sh
```

Native Combine v11.1.0 (CMSSW_16_0_0, ROOT 6.36) is taken with `--native-version 11.1.0
--native-cmssw /your/software/CMSSW_16_0_0`; the import then follows ROOT 6.36's RooCBShape formula
and clips analytic-profile values at their bounds, as ROOT 6.30.

Deviation from native Combine v11.1.0: since ROOT 6.36, `createHistogram` returns bin yields, and
v11.1.0 multiplies them by the bin volume again
([#1345](https://github.com/cms-analysis/HiggsAnalysis-CombinedLimit/pull/1345), not in v11.1.0).
On a CMSSW release with ROOT 6.36 or later, the native stage asks the library rather than its version:
a flat pdf on bins of widths 1, 1, 2, 2, 4 goes through the pre-fit Asimov
(`SinglePdfGenInfo::generateWithHisto`) and a `FastVerticalInterpHistPdf` template cache, and the
ratio of the largest to the smallest value per unit width is 1 with the fix and 4 without
(`createhistogram_probe` in the run's JSON). A build with the fix runs as it is. Without it, for
channels whose observable has variable bin widths, the native stage recomputes the pre-fit Asimov
rows with the fix (`RooFit::Scaling(false)`), as v10.3.3 and the 11.1.0.post1 wheel generate them,
and records it as `native_deviation`. A (Fast)VerticalInterpHistPdf on such an axis is then refused:
the build makes its templates with the same double volume (text2workspace stores them for
FastVerticalInterpHistPdf2), which combine-jax does not correct.

The installer builds `higgs-combine-tool` from a pinned public source revision
in an isolated Python 3.13 importer venv, with pip ROOT 6.40. It packages the code,
venv, checksums and launcher into `runtime.tar.gz`. It uses the exact CUDA view
`LCG_110a_cuda/x86_64-el9-gcc13-opt` for execution (JAX 0.10.1). These ROOT stacks
never share an interpreter. To update this checkout's code while retaining the
installed dependencies, repeat with `--refresh-code`. Rebundle before submitting.
The prefix can be relocated on workers; CVMFS must be mounted there too.

## AsymptoticLimits

```bash
combine-jax -M AsymptoticLimits workspace.root --redefineSignalPOIs r -m 125 --backend gpu
```

`--backend gpu` runs the fits on a GPU, `--backend cpu` on the CPU (the default,
`auto`, takes a GPU when JAX sees one). The workspace import and the fits run in
separate processes. `--setParameterRanges 'r=0,20'` overrides workspace ranges;
without it they are preserved. `--rMax` changes the initial
POI range used by the native stepping procedure, which can expand its bracket.
Only one POI is supported.

`--run` takes Combine's values: `both` (the default, as in Combine) gives the five expected
quantiles and the observed limit on `data_obs`, `observed` the observed limit, `expected`
the expected quantiles, `blind` the expected quantiles on the pre-fit Asimov. Except for `blind` and
`--noFitAsimov`, the expected limits and the observed limit's q_A use the post-fit background
Asimov, as Combine. The stages are then:

| Stage | Runs |
|---|---|
| `native_observed`, `import_data` | native Combine selects `data_obs` after the same setup; the pip ROOT importer reads it |
| `fit_bonly_data` | the r = 0 fit to the data in JAX (constrained, the command's strategy, RooMultiPdf indices profiled) |
| `native_postfit_asimov` | native Combine sets the fitted values and indices, restores the autoMCStats analytic Barlow-Beeston parameters by evaluating its NLL there (checked against the JAX NLL) and generates the Asimov with `asimovutils::asimovDatasetWithFit(mc, data, snapshot, false, 0)`; the workspace takes its global observables (the fitted nuisances) |
| `import`, `fit` | the expected searches on the Asimov, then the observed search |

`blind` and `--noFitAsimov` run `native_asimov` (the pre-fit Asimov), `import` and `fit`, and
read no data unless the observed limit is asked.

The observed search is Combine's `runLimit`: the global fits to the data (r >= 0, from 0.1 rMax) and
to the Asimov (from the data's best fit), then the CLs of `getCLs` on the bracket [r_hat, r_hat + 3 rErr],
rErr = max(sigma_r, 0.02 rMax), doubled up to five times, with log interpolation or bisection to
`--rAbsAcc`/`--rRelAcc`. After the expected searches it keeps the POI range they ended with, as Combine.
A search that never brackets the limit goes on as Combine's and returns its value, with the row status
`unbracketed` and the sidecar status `observed_unbracketed`.

Without `--run`, the command therefore reads the data and prints the observed limit, as Combine does; pass
`--run blind` for expected limits that never read the data.

`-t -1` is accepted with `--run blind` and `--run expected --noFitAsimov` and changes only the
`iToy` branch (-1, as in Combine): these pre-fit expected limits never read the data; with the
other runs, where Combine reads the generated Asimov in place of the data, it stops with a
message. `--X-rtd` takes the same definitions as
MultiDimFit (below); `REMOVE_CONSTANT_ZERO_POINT` and `OPTIMIZE_BOUNDS` change nothing
here, as limits use NLL differences and Combine reads `OPTIMIZE_BOUNDS` in its fit
methods only.

The native v10 process generates the pre-fit background-only Asimov, with nominal
nuisances/global observables and the requested mass. The importer consumes those
same rows using the corrected `v10_density` template convention. JAX uses the
`structural_sequential` gradient and device-resident BFGS/EDM fit, retaining
workspace nuisance bounds and an 8 GiB XLA static allocation guard.
RooMultiPdf indices are profiled by default, as in Combine: the indices of the workspace set
`discreteParams` (the card's `discrete` lines) that are not frozen; any other index keeps its stored value.
`--discrete-policy profile` runs the
native short-combination ordering and stored correction penalties with on-device
continuous fits. Independent, unconstrained alternative-shape parameters are
supported (a conditional fit cannot fix one while the indices are profiled, so
`batch-impacts` without `-P` leaves them out and lists them, with the reason, as
`impact_parameters_skipped` in the JSON report); shared/constrained shapes and nested MultiPdfs raise errors pending
validation. `--discrete-policy fixed` instead reports limits conditional on the
nominal choices and is not a discrete envelope. See DESIGN.md for the exact
stopping conventions and the distinction between BFGS and native Minuit2.

The default output is `higgsCombineTest.AsymptoticLimits.mH120.root`, containing
a standard TTree named `limit` with the five expected quantiles, then the observed row
(`quantileExpected` -1, `limitErr` the search's last half-width), as Combine; the expected
rows' `limitErr` is NaN (Combine writes 0).
`--seed` and `--name` follow Combine's filename convention. A matching JSON sidecar
(the output's name with `.json`, next to it, for both methods and also after a failure; under `fit` it has every
fit's status, iterations, EDM, time and fallbacks)
records input/source hashes, dataset identity, fit convergence, evaluation counts,
setup/compile/execution timings, versions and sampled memory; with the data also the r = 0
fit (`background_only_fit`: values, indices, Barlow-Beeston parameters), the post-fit Asimov's
global observables and native NLL check, and under `fit.observed` the CLs trace (r, q_mu, q_A,
CLs+b, CLb, CLs) and the fits to the data with their RooMultiPdf indices. An unresolved
crossing is NaN in the tree and has an explicit sidecar status; it is never a
silent midpoint. Any failed fit fails the command; its last fit checkpoint is
retained in the sidecar when available. Stage logs are retained in the printed
work directory. Existing output files are not overwritten.

## MultiDimFit

`combine-jax -M MultiDimFit` provides grid scans, profile intervals and nuisance
impacts. Counting-card comparisons against native v10
pass. A four-point 1D Asimov scan also passes through law against native v10;
2D and nuisance-impact comparisons are ongoing.

The data are either the Asimov dataset generated with `-t -1`, or an existing dataset selected with
`-D`, as in Combine: a workspace dataset, or an object in the input file such as
the `toys/toy_asimov` that `combine -t -1 --saveToys` writes. `--snapshotName`
loads a workspace snapshot before `--setParameterRanges`, `--setParameters` and the
freeze options apply, so a post-fit snapshot is the starting point. As in Combine, the fit
takes the dataset it is given: `-t -1` (with `--toysFrequentist` the [post-fit Asimov](#post-fit-asimov)), `-D`, or `data_obs` when neither is given. Blinding
is the user's choice of dataset; the report records whether observed data were read (a
selected dataset counts as observed unless its name contains `asimov`). As in Combine.cc, `-t -1` with
`--setParameters` or `--expectSignal` generates from the full model: a POI `r` without a literal `r=` or
`--expectSignal` (and no snapshot) at 0, the other POIs left unset at their workspace values. With
neither option the Asimov comes, as in Combine, from the background-only model (`ModelConfig_bonly`, or the signal model with its first POI at 0 when the workspace has none). `--setParameters` also sets RooCategory indices, such as the
RooMultiPdf choices that `--discrete-policy fixed` keeps.

```bash
combine-jax -M MultiDimFit workspace.root --redefineSignalPOIs r -t -1 \
  --setParameters r=0 --setParameterRanges r=0,3 \
  --algo grid --points 4 --alignEdges 1 --backend gpu

combine-jax -M MultiDimFit workspace.root --redefineSignalPOIs r -t -1 \
  --setParameters r=0 --setParameterRanges r=0,3 \
  --algo impact -P lumi --backend gpu

# Non-native: many impacts from one import, global fit and executable
combine-jax -M MultiDimFit workspace.root --redefineSignalPOIs r -t -1 \
  --setParameters r=0 --setParameterRanges r=0,3 \
  --algo batch-impacts -P r,lumi,background_norm --backend gpu \
  --output impacts.root

# A post-fit snapshot and its saved Asimov toy; the 100 largest impacts
combine-jax -M MultiDimFit snapshot.root -D toys/toy_asimov --snapshotName MultiDimFit \
  --redefineSignalPOIs r --X-rtd MINIMIZER_skipDiscreteIterations \
  --algo batch-impacts --jax-impact-top 100 --backend gpu --output impacts

# combineTool collects and plots them as its own (Combine 11.0.0.post2 or later under ROOT 6.40)
cd impacts
combineTool.py -M Impacts -d ../snapshot.root -m 125 --redefineSignalPOIs r -o impacts.json
plotImpacts.py -i impacts.json -o impacts
```

`batch-impacts` writes one file per parameter, as combineTool's Impacts step:
`higgsCombine_initialFit_NAME.MultiDimFit.mHMASS.root` for the POI's interval and
`higgsCombine_paramFit_NAME_PARAM.MultiDimFit.mHMASS.root` for each other parameter,
with the rows and branches its collect step reads. `-n NAME` is combineTool's `-n`
(`Test` by default in both); as in Combine, a seed other than 123456 enters the name. The
JSON sidecar maps every parameter to its file. The earlier names `fit_0.root`,
`fit_1.root`, ... (the POI first, then the parameters in order) remain as hard links to
the same files, for tools that read them. The collect step takes the prefit
constraints from the workspace, so pass it the workspace combine-jax read.

`--jax-impact-top N` takes the Hesse impact of every parameter, then profile impacts
(`--impact-method batched`, or `profile`) for the POI and the Hesse leaders,
`--jax-impact-chunk` parameters per call (default N + 1; batched calls are padded to
one executable). Hesse is only the linear prediction: on HIG-23-006 the profile
impact of a one-sided nuisance reached 2.9 times its Hesse impact, so a Hesse top 100
did not guarantee the profile top 20. So after each call, with L the N-th largest
profile impact so far and r the larger of `--jax-impact-ratio` (default 3.5) and 1.2
times the largest profile/Hesse ratio seen (over parameters whose Hesse impact is at
least 1e-3 of the largest), a parameter not yet fitted could only enter the top N if
its profile impact exceeded r times its Hesse impact. The search stops when the next
Hesse impact times r is below L, when every parameter is fitted, or at
`--jax-impact-top-max` parameters (default 10 N). The JSON report's `impact_top`
records which, with the bound, the cutoff parameter, every ratio and
`guaranteed_top`, the number of leading impacts the bound settles.

On a RooMultiPdf card, a snapshot and `toys/toy_asimov` written by native Combine
v10.3.3 give r = 1.00061 +0.44062 -0.39631 with `-D toys/toy_asimov --snapshotName
MultiDimFit`, against 1.00059 +0.44093 -0.39631 natively with strategy 0 (native
strategy 1 does not converge on this card).

`--backend gpu` runs on one full CUDA GPU (any model JAX supports; MIG slices are
refused). The native stage and the import follow the native reference, Combine
v10.3.3 on ROOT 6.30: its RooCBShape formula, and analytic-profile values clipped at
their bounds.

Use the parameter names from the actual workspace and ranges where the native
likelihood is defined. Invalid points remain explicit failures. Two-dimensional grids take
`--redefineSignalPOIs first,second` and one range per axis. As in Combine,
`--points N` gives ceil(sqrt(N)) points per axis and `--gridPoints nx,ny` sets them
separately; `--firstPoint` / `--lastPoint` partition the grid. `-P` may name a subset of the POIs, as
in Combine (`-P cH --redefineSignalPOIs cH,r_gghh --floatOtherPOIs 1`): the grid runs over it, and
the other POIs are profiled at each point (`--floatOtherPOIs 1`) or fixed (0, the grid default);
`--saveInactivePOI 1` writes them. Each conditional fit starts from the saved global
minimum. A grid point, impact lane or interval fit more than 0.01 below the global fit (more than
`--cminDiscreteMinTol`, 0.001, when it chose other RooMultiPdf indices: the search moves one index at a
time and can end in a local minimum)
restarts the global fit from that point and reruns the method, up to `--jax-global-restarts`
times (default 3). This departs from Combine, which writes such points with a negative deltaNLL
(MultiDimFit.cc:907-919); with 0 combine-jax does the same and lists them in the JSON report
(`below_global_minimum`). Batched impacts reuse the import, global fit and conditional executable;
their output is a directory of standard `limit` TTrees plus a JSON parameter-to-file
map.

`--saveFitResult` writes the global fit as `fit_mdf` in `multidimfit<name>.root` beside the
output, for `--algo none` and `singles`, as Combine (MultiDimFit.cc:306-308); with the other
algorithms the option is accepted and writes nothing. The covariance is Minuit2's Hesse applied
to the exact (automatic-differentiation) Hessian at the global minimum, where Combine's Hesse
takes finite differences: quality 3; 2 when Minuit's positive-definite fix (MnPosDef) changed
the matrix; 0, with zero covariance and status 302, when a second derivative is not positive,
as Combine writes a failed Hesse. The run is kept in every case. The autoMCStats parameters
that Combine solves analytically float too, at their solution, with the covariance of the full
likelihood: Combine's Hesse step turns the analytic minimization off. `constPars` holds the
likelihood's constant parameters, frozen parameters and fixed POIs with their stored ranges,
and the RooMultiPdf indices at the chosen values; the nuisances fitted without their ranges
(`optimizeBounds`) have none, as in Combine's. The initial values are the fitted ones and the
minimum NLL is 0, as in Combine's, whose Hesse step reruns Migrad at the best fit and offsets
the NLL there. A parameter's error in a finite range is Minuit's, through its sine coordinate (0.9896 for a
unit Gaussian constraint in [-4, 4]); the covariance matrix keeps the untransformed one. Each POI of the list (`-P`, or all) carries Minos's asymmetric errors and the
`err68` range: with `--saveFitResult` Combine's initial fit runs Minos, or the `--robustFit`
search, on them (MultiDimFit.cc:201-203), so `--algo none` computes the POIs' intervals as
`singles` does and writes only the best-fit row. Departure: with profiled RooMultiPdf indices, the shape parameters of the alternatives
not chosen are written as constant parameters; Combine lists those of the alternative it
started from as floating (its Hesse then fails after an index switch) and the chosen
alternative's nowhere.

`--impact-method` (non-native) chooses how `impact`, `batch-impacts` and `singles`
find each parameter's interval; the output files are the same for all three. The
default, `auto`, is `batched` for `impact` and `batch-impacts` and `profile` otherwise
(`singles`, `grid`); if the global covariance is not positive definite, `auto` falls
back to `profile` and the JSON report records why.

- `profile`: Combine's procedure. A sequential root search finds the
  interval end on each side (DeltaNLL = 0.5, or the `--robustFit` threshold), one
  conditional fit per probe, then refits each end.
- `batched`: every (parameter, side) search is one lane of a single device
  program, vmapped `--impact-batch` lanes at a time (default 1 on cpu, 16 on gpu). The exact
  covariance at the global minimum predicts each crossing and gives every
  conditional fit its starting point and initial metric. Newton steps on
  sqrt(2 DeltaNLL), using the NLL derivative in the fixed parameter as the
  profile slope, then reach the crossing, usually in 2 or 3 fits. A lane that
  does not converge is redone with `profile`, and its JSON record says so.
- `hesse` (impacts only): no conditional fits. Each impact is the linear
  prediction from the global covariance, as combineTool's `-M Impacts --approx hesse`.
  It is exact only for a quadratic NLL.

With `--discrete-policy profile` every `batched` conditional fit is the full RooMultiPdf
envelope fit, starting from the global choices as `profile` does, so a lane follows a
change of choice along its parameter; each interval end reports its `discrete_indices`.
`hesse` uses the covariance at the global choices (the parameters active there), and its
intervals report those choices. Both discrete drivers are supported: independent shapes
(the default), and shared shapes with the native masking replay, selected with
`--jax-discrete-mode native-batched` (it needs the workspace's `discreteParams` order, and
follows native `MINIMIZER_multiMin_maskChannels=2`). `--X-rtd` accepts the native
discrete-profiling settings `MINIMIZER_freezeDisassociatedParams`,
`MINIMIZER_multiMin_hideConstants`, `MINIMIZER_multiMin_maskConstraints` and
`MINIMIZER_multiMin_maskChannels=2`, so native commands run unchanged. They are recorded
and change nothing: the discrete fit was validated against native runs that use them.
`TMCSO_AdaptivePseudoAsimov=0` and `TMCSO_PseudoAsimov=0` are the native Asimov
generation's own settings; other values stop.
`MINIMIZER_skipDiscreteIterations` keeps the choices fixed, as `--discrete-policy fixed`.
`OPTIMIZE_BOUNDS=0` keeps the stored nuisance ranges in the fit, as natively.
`MINIMIZER_MaxCalls`, `MINIMIZER_analytic`, `FAST_VERTICAL_MORPH`,
`SIMNLL_GROUPCONSTRAINTS` and `CACHINGPDF_NOCLONE` have no combine-jax counterpart: they
apply to the native stage only, and are recorded. Large models can raise the
compiler memory guard with `--jax-static-memory-limit-gib` (at most 16, on CPU and GPU, in
MultiDimFit and AsymptoticLimits; the host RSS guard `--host-memory-limit-gib` still applies).
`--jax-low-memory` compiles one executable at a time and keeps one fit executable loaded: the global
fit's is unloaded before the conditional fit's compiles (memory-limited batch jobs, and the limit
on memory maps of older JAX). By default executables compile together where the host, or the job's
cgroup limit, has room; a fit stage that runs out of memory or memory maps while compiling is run again
once in this mode (`low_memory_retry` in the JSON report). `--jax-max-iterations N` (default 10000) stops a minimization that does not
converge; `--cminFallbackAlgo` then continues it. `--jax-max-fit-seconds S` (MultiDimFit) ends a global or
conditional fit, its RooMultiPdf search included, that has run for S seconds: it counts as not converged
(`time_limit` in its record) and no fallback continues it. The fit reads the host clock every few iterations;
a Hessian in progress is not interrupted, a RooMultiPdf search ends its pass with one evaluation per remaining
candidate, and the batched impact lanes have no limit. Such fits are not kept in
`--jax-cache-dir`.

The status, iterations, EDM, time and fallbacks of every fit are in the JSON report next to the ROOT file.
`--jax-save-fit-records` (`--algo none` and `grid`) also writes them per row of the tree, as the branches
`jaxFitStatus`, `jaxFitIterations`, `jaxFitEDM`, `jaxFitSeconds` and `jaxFitAttempts` (the fit and its
fallbacks); the best-fit row has the global fit's.

The model must be a RooSimultaneous over channels, which text2workspace writes for every card except a
counting card with one bin and no `shapes` line (its model is the bin's RooProdPdf). Such a workspace is
refused with that reason; with the line `shapes * * FAKE` in the card the same likelihood is a
RooSimultaneous.

A grid point whose fit does not converge has no row, as in Combine (`MultiDimFit::doGrid` commits a point
only when its minimization succeeded), and the grid goes on. The command names such points, and the JSON
report lists them (`nonconverged_points`; `grid_point_skipped` in their fit records). A global fit that does
not converge still stops the command.

`--jax-cache-dir DIR` keeps the compiled fits in `DIR`. Compiling can take most of a short job: a
limit with 620 RooMultiPdf candidate fits spent 98 s compiling and 6 s fitting. With the
directory filled, the same workspace compiles in 9 s, also at another kappa_lambda, grid point or
tolerance. JAX keys the entries by program, JAX version and processor type, so jobs on other nodes
can share a directory or a copy of it; a processor type it has not seen compiles again. JAX does not
keep programs that call back to the host, so with this option `--show-progress` reports each fit as it
ends, not its iterations; with `--save-fit-path`, which needs them, the fits compile again in every run.
With JAX before 0.12 add `--jax-low-memory`: storing a program loads it a second time, which fails on the memory-map
limit while other large ones are loaded. On jax 0.10.1 a 500-parameter fit with 33 indices then compiled in 38 s
instead of 287 s.

A scan of a parameter the likelihood does not depend on stops before the import, with its name.

Hesse and batched impacts both start from the global covariance, an exact AD Hessian
built column by column; `--jax-hessian-batch` sets how many columns are computed
together (default 1 on CPU, 16 on GPU, halved if the memory guard trips). It changes
the speed, not the covariance. On cards of
31 and 101 nuisances, `batched` impacts matched native Combine v10.3.3 to 0.008 and
0.005 of the POI uncertainty, against 0.026 and 0.016 for `profile` with strategy 0
(then the default), and its fit stage took 5.7 s instead of 131 s for 101 nuisances on one CPU.

```bash
combine-jax -M MultiDimFit workspace.root --redefineSignalPOIs r -t -1 \
  --setParameters r=0 --setParameterRanges r=0,3 \
  --algo batch-impacts -P r,lumi,background_norm --impact-method batched \
  --output impacts.root
```

`--cminDefaultMinimizerStrategy` picks the convergence check. MultiDimFit and AsymptoticLimits
default to 1, as Combine, also with profiled RooMultiPdf indices. Both
methods implement 0, 1 and 2. In a discrete fit the checks cover the full continuous fit at the
chosen RooMultiPdf indices, over its active parameters: the parameters of alternatives not
chosen take identity rows in the checked Hessian, so MnPosDef sees only the coordinates that
move the NLL. The short candidate fits that only rank the choices stay at 0. Discrete fits take
BFGS steps, whose Dcovar calls for a Hessian after almost every fit: strategy 0 avoids that cost. With 0 a fit stops on
the optimizer's estimated EDM and no Hessian is computed, as in Minuit2 strategy 0. With 1 a converged fit is checked as Minuit2
strategy 1 checks it, with the exact AD Hessian in place of MnHesse's finite differences:
only while Migrad's covariance estimate is uncertain (its Dcovar above 0.05, typically after
few iterations), with MnPosDef applied before the EDM is recomputed; a fit above the EDM
target continues from that inverse Hessian and is checked again by the same rule. With 2
every fit also starts from the exact Hessian, as Minuit2's MnSeedGenerator runs MnHesse at
the seed: the Hessian at the start point, with MnPosDef applied and inverted, is the first
metric instead of diag(1/g2), and the first EDM test still follows one step. Every converged
fit is then checked against the exact Hessian, so a fit costs at least two Hessians. A fit
given its own starting metric (a `batched` impact lane, from the conditional covariance)
keeps it, as Minuit2 skips MnHesse for a seed with a covariance. `--edm-validation` overrides the choice (`estimated`, `minuit`, `exact_hessian`);
the reported covariance is always the raw inverse Hessian. With strategy 1 or 2, flat global POI
directions require an explicit `--global-edm-validation estimated` choice and
independent validation; that choice does not certify global covariance.

MultiDimFit's fits take Migrad's steps (`--jax-minimizer migrad`, the default): Minuit2's
parabolic line search (MnLineSearch), the Davidon update with Fletcher's switch to BFGS, the
EDM from the metric before each update, Dcovar from the update's packed L1 norm in Minuit's
internal (sin-transformed) coordinates, and Migrad's acceptance of a fit whose line search can
no longer lower the NLL. On the public CMS HIG-21-012 model (1109 parameters) a 100-point
observed scan takes 1796 iterations against 1813 for Combine's codegen backend, and strategy 1
computes the exact Hessian at the scan points where Combine computes its numerical one:
r = 8.5, 9.5 and 10.5 of the observed scan; the global fit and the first four of Combine's
six on the Asimov scan. Box bounds stay box bounds (Minuit transforms bounded parameters).
Like Minuit2's, Migrad's estimated EDM can pass far from a minimum: in a toy valley with
correlation -0.999 between r and a nuisance, a strategy-0 fit stops 0.11 sigma_r short of the
conditional minimum, where Minuit2 (iminuit) stops too, and strategy 1's check carries it to
the minimum. `--jax-minimizer bfgs` takes BFGS steps with an Armijo line search instead (2233
iterations on that scan, and with strategy 1 its larger Dcovar checks every point).
AsymptoticLimits takes BFGS steps by default; `--jax-minimizer migrad` gives its continuous fits
Migrad's steps from Migrad's seed (at the start of the global fit, at the global minimum for the
conditional fits). Discrete fits take BFGS steps.
BFGS fits end as Migrad's do: a step that changes the NLL by no more than 4 eps |NLL| (the Armijo
search accepts such rounding-level steps) or a failed line search ends the fit, converged if its
corrected EDM is below 10 times the threshold or eps2 |NLL - NLL at the start of the fit| (Minuit2's
"Edm is close to limit"; Combine subtracts the NLL's starting value before it minimizes, so the
limit does not grow with the size of the likelihood); above that the fit goes on. Without this rule a BFGS fit that reached its minimum at 1-2 times the
EDM threshold spent its 10000 iterations on rounding-level steps and failed (bbgg κλ limit
points). The fit's record says `edm_close_to_limit` when the rule ended it.

`--floatOtherPOIs` and `--saveInactivePOI` default, as in Combine, to 1 for `impact` (and
`batch-impacts`) and to 0 otherwise. With `--floatOtherPOIs 0` the POIs not in `-P` are
constant at their current values in every fit, the global fit included (an impact's POI
then stays at its `--setParameters` value). `--saveInactivePOI 0` leaves the POI's branch
out of a nuisance's impact tree.

MultiDimFit fits start from Migrad's seed metric diag(1/g2), where g2 is the central
second difference of the NLL along each free parameter. Taken directly (the default,
`--jax-seed-method direct`), this costs 2n NLL evaluations for n free parameters
(`seed_seconds` in the timings). A second difference within 32 units of rounding of the NLL
is unusable, as a nonpositive one: the parameter keeps its scale, or, where a nearby bound
shortened its step, takes 10 times that step as its scale. (On HIG-23-006 two envelope
parameters start 1e-7 from their bounds; with their stored scales the line search, which
stops its first step at the nearest bound, made rounding-sized steps and failed.)
`--jax-seed-method compressed` (experimental) takes the same g2 from the
model's independent terms (channels and constraints): parameters that share no term are
shifted together, and each parameter's g2 is the sum of its own terms' second differences.
With K such groups (colours) a seed costs 2K+1 evaluations of the term vector. Which terms
a parameter enters is probed once, from per-term derivatives at a point inside the seed's
steps; a parameter found in no term gets a group of its own over every term. The JSON
report's `seed` entry gives the method, K, the probe and plan times, and why a compressed
seed fell back to the direct one (no fewer evaluations, terms that do not sum to the NLL, a
non-finite term at the probe point, or a probe above the memory guard). Per-bin
statistical parameters and category-local nuisances share few terms, so large combinations
need far fewer colours than parameters; small cards fall back. On HIG-23-006 (11,472
parameters) it needs 413 colours and its two seeds take 10.5 s instead of 222 s on an RTX
4090, but the probe (19,162 terms, 17,837 of them constraints) takes 930 s and its compilation
another 540 s, so it is not yet the default. The global fit takes g2 at its start,
also when it restarts from a lower conditional fit. Grid points, profile intervals and
`profile` impacts take g2 once per global fit, at the global minimum. Migrad's iteration
loop is a do-while: a line search and an update come before each EDM test. So from the
seed, a fit takes one line search before its estimated EDM can stop it. A Migrad fit that
starts at its minimum (e.g. a global fit restarted there) ends, as Migrad does, when that
line search cannot lower the NLL; a BFGS fit takes one accepted step, even when that step is
too short for a secant update.
Only an exactly zero gradient stops a fit at its start. In a near-degenerate valley
(correlation -0.999 between r and a nuisance), stopping at the start on the diagonal
seed's EDM hid impacts of 0.1-0.2 sigma_r. Fits that start from the identity metric still
need one secant update: the AsymptoticLimits fits and all fits of models with RooMultiPdf
indices. `batched` impact lanes start from the conditional covariance.

A fit whose estimated EDM passes with a steep gradient left (strategy 0 or 1)
is checked with the exact second derivatives of its steepest parameters. If one parameter alone would lower the
NLL by more than 0.01, the fit continues from there with those parameters rescaled (`continues_stalled` in the
JSON report). This happens next to a singular bound, such as an autoMCStats yield multiplier stepping to
near 0. After a search over RooMultiPdf indices the check is at the chosen ones. Other fits are unchanged.

`--saveWorkspace` works as in Combine: the output file also holds workspace `w`
with a `MultiDimFit` snapshot of the combine-jax global fit, and the dataset
fitted: the generated Asimov or the data. Native Combine can then start from that fit:

```bash
combine-jax -M MultiDimFit workspace.root --redefineSignalPOIs r -t -1 --setParameters r=1 \
  --algo singles --saveWorkspace -n Jax
combine -M MultiDimFit higgsCombineJax.MultiDimFit.mH120.root -w w \
  --snapshotName MultiDimFit -D combine_jax_asimov_nominal ...
```

The snapshot holds every workspace variable and category, as Combine's own does:
fitted values for the floating parameters, the solved autoMCStats parameters and
the chosen RooMultiPdf indices, unchanged values for global observables and frozen
parameters. For the pre-fit Asimov, use `-D combine_jax_asimov_nominal` rather than
`-t -1`, which would regenerate the Asimov from the snapshot. For a pre-fit
Asimov the global fit is the nominal point, so the snapshot gains little there;
it pays off for fits whose minimum is far from the starting values.
`--saveWorkspace` is not available with `--algo batch-impacts` or toys.

### Post-fit Asimov

`-t -1 --toysFrequentist` is Combine's command: every POI is fixed at its value, the rest is fitted to the data
(`-D`, default `data_obs`) in the workspace's ranges, the Asimov is generated there with the global observables moved to the
fitted nuisance parameters, and the fits start from that point with the POIs floating. All algorithms take it.

```bash
combine-jax -M MultiDimFit workspace.root --redefineSignalPOIs r -t -1 --toysFrequentist --setParameters r=1 \
  --setParameterRanges r=0,3 --algo grid --points 20
```

The fit to data is combine-jax's (`postfit.root` in the work directory, `fit_to_data` in the JSON report); native
Combine only generates the Asimov at it. For `-M GoodnessOfFit` and for toys (`-t N`) native Combine does the fit
too. `--toysFile` reads an Asimov that `combine --saveToys` wrote.

With `--bypassFrequentistFit` there is no fit to data: the current values are taken, for instance those of a saved
fit, so that several scans share one. Freeze in both commands what the single command would freeze:

```bash
combine-jax -M MultiDimFit workspace.root --redefineSignalPOIs r --setParameters r=1 --freezeParameters r \
  --algo none --saveWorkspace -n Postfit
combine-jax -M MultiDimFit higgsCombinePostfit.MultiDimFit.mH120.root --snapshotName MultiDimFit \
  --redefineSignalPOIs r -t -1 --toysFrequentist --bypassFrequentistFit --setParameters r=1 \
  --setParameterRanges r=0,3 --algo grid --points 20
```

A snapshot of a fit with floating POIs holds their values fitted to the data: without `--setParameters` or
`--expectSignal` the Asimov is then generated at those, as in Combine.

The inference branch also supplies `--scan-backend jax` and
`--impacts-backend jax`, with separate targets and unchanged merge/plot loaders:

```bash
law run MergeLikelihoodScan \
  --datacards /path/to/datacard.txt --version asimov_scan \
  --hh-model hh_model.model_default --pois kl \
  --scan-parameters kl,-5,10,16 --scan-backend jax \
  --LikelihoodScan-workflow htcondor --workers 1

law run MergePullsAndImpacts \
  --datacards /path/to/datacard.txt --version asimov_impacts \
  --hh-model hh_model.model_default --pois r \
  --parameter-ranges r=0,10 --impacts-backend jax \
  --PullsAndImpacts-workflow local --JAXImpactBatch-workflow htcondor --workers 1
```

`--jax-batch-size` controls the number of nuisance intervals sharing one GPU job
(default 32). `--only-parameters` selects a smaller validation set. The local
PullsAndImpacts tasks copy the finished batch files; the fits run on the requested
HTCondor GPU. `PlotPullsAndImpacts` consumes the same merged result. Full covariance
matrices, snapshot fits and discrete-component nuisance impacts are not supplied
by this implementation.

## Dataset rows

Each channel reads the rows Combine's NLL reads (`CachingSimNLL::splitWithWeights` with
Combine's default `ADDNLL_ROOREALSUM_BASICINT` and `ADDNLL_ROOREALSUM_KEEPZEROS`): the rows with
weight > 0, and every row in a RooRealSumPdf channel. Rows of zero, negative or NaN weight in the
other channels are dropped; NaN rows give one warning per channel,
`Channel <label>: <n> rows with NaN weight dropped, as in Combine's NLL` (Combine drops them
silently). A negative or NaN weight in a RooRealSumPdf channel stops with an error. The dataset
identity in the reports covers the same rows.

## Toys and goodness of fit

```bash
combine-jax -M MultiDimFit workspace.root -t 100 --toysFrequentist -s 1 --trackParameters 'rgx{.*}' ...
combine-jax -M GoodnessOfFit workspace.root --algo saturated -t 100 --toysFrequentist -s 1 ...
```

Native Combine generates the toys (`-M GenerateOnly` with the generation options given), so they are the
toys of `combine -t N` with the same seed: `--toysFrequentist` (also with `--bypassFrequentistFit`, e.g. from
`--snapshotName`), `--toysNoSystematics`, or, by default, nuisance parameters drawn from their constraints.
`--toysFile` reads them from a file of `combine --saveToys`; `--saveToys` keeps the generated file. All toys share
one import of the model and one compiled fit; each has its own data and, with `--toysFrequentist`, global
observables. With `--toysFrequentist` and no `--bypassFrequentistFit` the fit to data is native Combine's.

The output has Combine's rows, `iToy` 1 to N, and with `--trackParameters` the branches
`trackedParam_<name>`. A toy whose fit fails has no entry, as in Combine, and is listed in the JSON report
(`fit.toys`). For toys after the first, Combine's `nll0` keeps an offset of the first toy's; here it is
each toy's own. `nll`, `deltaNLL` and the parameters are not affected.

The search over RooMultiPdf indices moves one index a pass and stops after 15 passes, as Combine's. A toy moves every
channel, so with many indices it can stop there with the NLL still falling: the fit is kept, as in Combine, and
counted in the output (`discrete_pass_limit` of its record).

The saturated statistic is 2 (NLL of the fit - NLL of the saturated model), the saturated model being, as in
Combine, the data of each channel in the observables' own binning, also for unbinned channels, with every
constraint at its optimum. On a card with a template channel with autoMCStats, a parametric channel and a
counting channel it agrees with native Combine v11.1.0 within 2e-4 on data, Asimov and frequentist toys, and
the toys' deltaNLL within 6e-5.

## Combine's minimizer options and patterns

The fits run Migrad's steps (MultiDimFit) or BFGS on the JAX NLL with Migrad's EDM
stopping rule, so the CascadeMinimizer options map as follows. Other values stop with the option's name.

| Option | combine-jax |
|---|---|
| `--cminDefaultMinimizerType` | `Minuit2` only, Combine's default |
| `--cminDefaultMinimizerStrategy` | 0, 1 (Minuit2's rule, exact Hessian; the default, as Combine) or 2 (exact Hessian at the start and on every converged fit): the EDM check, see above |
| `--cminDefaultMinimizerTolerance T` | a fit stops at EDM < 0.002 T Up, Migrad's rule (default T = 0.1, as Combine); AsymptoticLimits also ends its crossing search within 0.05 T of the target NLL, as Combine. MultiDimFit's interval searches keep their own, tighter accuracy |
| `--cminFallbackAlgo` | repeatable, read as Combine reads it. A MultiDimFit or AsymptoticLimits fit that fails is continued from the point where it stopped (RooMultiPdf indices included) with each fallback in turn until one converges, as Combine's `CascadeMinimizer::improve`. A tolerance of 0.1 or none keeps the nominal tolerance, strategy -1 the nominal strategy, and a fallback equal to the nominal settings is skipped, as in Combine. combine-jax has one minimizer: a fallback naming another algorithm (Simplex, ...) runs as Migrad's rule with its tolerance and strategy, and its record says `fallback_substituted`. Each attempt is in the report; a failed one that a fallback rescued says `rescued_by_fallback`. A fallback runs in the fit's own compiled program (the tolerance is a run-time value) unless its strategy needs another. The batched impact lanes do not run fallbacks |
| `--cminDiscreteMinTol` | the NLL change below which `--discrete-policy profile` stops iterating the RooMultiPdf indices (default 0.001, as Combine) |
| `--cminRunAllDiscreteCombinations` | as Combine (`multipleMinimize`): a fit of all parameters for every choice of one index, then, with several indices, again around the best choice, dropping alternatives more than 5 in NLL above it, then for every combination of those left, and a last fit at the best. Without it, Combine's default short combinations. At most 10000 combinations |

`--freezeParameters` reads `rgx{regex}` as Combine does: the ModelConfig nuisance
parameters the regex matches in full; a regex matching none freezes none. A `rgx{}`
may contain commas and ends at its first `}`. `var{regex}` matches every workspace
variable in full; a RooCategory match stops. A plain name is an `fnmatch` pattern
that must match a variable (Combine reads it literally and only warns when it is
missing). `--setParameters rgx{regex}=value` sets every variable and RooCategory the
regex matches in full, in order with the other assignments. Regexes use Python's `re`,
which agrees with Combine's ECMAScript `std::regex` on ordinary patterns.
`--setParameterRanges` does not take `rgx{}`.

## DHI / law integration

The separate inference `jax_backend` branch provides an opt-in backend; native
Combine remains the default. After the usual inference setup and the runtime's
`setup.sh`, use:

```bash
law run MergeUpperLimits \
  --datacards /path/to/datacard.txt --version expected_validation \
  --hh-model hh_model.model_default --pois r \
  --scan-parameters kl,-5,10,16 --limit-backend jax \
  --UpperLimits-workflow htcondor --workers 1
```

Law bundles and checksums the runtime, requests one H100/A100 and eight CPU slots
(CERN assigns 24 GB host memory), fetches the bundle into worker scratch, monitors the job and writes the
ROOT output plus JSON receipt. The unchanged MergeUpperLimits loader produces
its usual NPZ. JAX filenames contain `__jax`, preserving native results.
For discrete profiling, add `--jax-discrete-policy profile`; filenames also
contain `profilediscretes`. JAX worker logs use a separate `jax_<policy>` directory
so paired native/JAX validations retain both logs.
The existing inference setup supplies and transports the native CMSSW release;
`COMBINE_JAX_NATIVE_CMSSW` is set to that worker's `CMSSW_BASE`. No manual repo
rsync, importer creation, spooled-output transfer or completed-job removal is
needed. Shared software and credentials follow the existing inference workflow.

## Internal tools: import, fit and scan

These subcommands are development tools, not the public interface. They are
documented here because the HIG-23-006 kl scans on a post-fit snapshot and on
observed data were run through them. `-M MultiDimFit -D <dataset>
--snapshotName <name>` now covers these inputs through the public interface.

`import`, `fit` and `scan` need no `private_tools/` files. Use the runtime above (or refresh its code and rebundle).
`import` runs in its isolated pip ROOT environment; `fit` and `scan` run ROOT-free
in the CUDA view. A model is a directory containing checksummed JSON and numeric
NPZ arrays, not a pickled workspace. Full HIG import/compilation needs a large
CPU worker; do not load it on a small laptop. Inputs are read-only.

On the CPU import worker, set `HIG_WORKSPACE` to your accessible compiled kl
snapshot and run:

```bash
HIG_OPTIONS="--snapshot MultiDimFit --poi kl --mass 125.38 \
  --set r=1,r_gghh=1,r_qqhh=1,r_vhh=1,kt=1,kF=1,CV=1,C2V=1,kc=1,ktau=1,ks=1,kmu=1,kb=1 \
  --freeze r,r_gghh,r_qqhh,r_vhh,kt,kF,CV,C2V,kc,ktau,ks,kmu,kb,MH --ranges kl=-15,26 \
  --freeze-attributes all --X-rtd MINIMIZER_MaxCalls=9999999 --X-rtd MINIMIZER_analytic \
  --X-rtd FAST_VERTICAL_MORPH --X-rtd OPTIMIZE_BOUNDS=0 --X-rtd SIMNLL_GROUPCONSTRAINTS=10 \
  --X-rtd CACHINGPDF_NOCLONE --X-rtd MINIMIZER_freezeDisassociatedParams \
  --X-rtd MINIMIZER_multiMin_hideConstants --X-rtd MINIMIZER_multiMin_maskConstraints \
  --X-rtd MINIMIZER_multiMin_maskChannels=2 \
  --template-convention v10_density --cbshape-convention root630 --profile-bounds-policy clip"
combine-jax import "$HIG_WORKSPACE" $HIG_OPTIONS \
  --data toys/toy_asimov --discrete fixed -o model
combine-jax fit model --device cpu --threads 2 -o fit.json
combine-jax scan model --device cpu --threads 2 --poi kl --points -15 1 10 26 -o scan.json
```

For CPU fits, reserve the worker CPUs and RAM before starting. `--threads N`
selects the N least busy **logical CPUs in the existing affinity**, without widening
a scheduler or `taskset` allocation, so jobs that share a worker without a CPU mask of
their own do not all take its first CPUs. It sets OMP/OpenBLAS/MKL and XLA CPU pool
configuration before NumPy/JAX starts. It overrides `COMBINE_JAX_CPU_THREADS=N`;
without either setting, the caller's affinity and environment are preserved.
The runtime launcher preserves caller `XLA_FLAGS` and thread variables across
LCG setup; its fallback pool settings remain one thread. Unrelated XLA flags
are retained when `--threads` overrides CPU settings. This applies to CPU
`fit`/`scan` and the `-M` methods (`--backend cpu` for those).
The JSON receipt records `cpu_threads` (request, source, affinity and exact
environment), alongside measured process thread counts and memory. Requested
threads are not a guarantee that every kernel runs concurrently on N CPUs.

For example, on a worker allocated 16 CPUs and sufficient RAM:

```bash
combine-jax fit model --device cpu --threads 16 \
  --host-memory-limit-gib 30 -o fit_cpu16.json
# Equivalent default for subsequent CPU commands:
export COMBINE_JAX_CPU_THREADS=16
combine-jax scan model --device cpu --poi kl --points -15 1 10 26 \
  --host-memory-limit-gib 30 -o scan_cpu16.json
```

These options do not request scheduler resources or change precision, EDM or
native-validation tolerances. Full-model timing depends on the worker and model;
run the same dataset and settings when comparing CPU and GPU execution.

`HIG_OPTIONS` are the published HIG-23-006 command's: snapshot `MultiDimFit`,
mass 125.38, kl range [-15,26], the other couplings at SM and frozen, its
attribute freezes and runtime definitions, and the v10-density and ROOT-6.30
RooCBShape conventions. The snapshot's kl starting value is kept. Any workspace
takes the same options (`--snapshot`, `--poi`, `--set`, `--freeze`, `--ranges`,
`--mass`, `--freeze-attributes`, repeated `--X-rtd`). Changing the POI or folded
couplings requires a new import.
In `fit`/`scan`, `--set` changes starting values; `--freeze` fixes named parameters.

For an observed study, import into a separate directory with `--data data_obs`.
Each report records that selection and the dataset identity.
The native HIG gradient gate remains open; these commands do not certify it or
claim a native-identical minimizer trajectory. Failed fits leave a report and
return nonzero; a failed global minimum prevents conditional scan fits.
The public `fit`/`scan` iteration cap is **10,000** (also selectable with
`--max-iterations 10000`). HIG observed fits can exhaust the former 1,000-step
default. Raising the cap does not relax the raw-NLL EDM threshold of `1e-4`
or guarantee convergence. Errors name the failed fit, stopping reason, iteration
count and EDM; an invalid scan denominator identifies the lower conditional fit.
Structured details are saved under `failures` in the report.
If a converged conditional point lies below the unrestricted fit, `scan`
automatically retries the unrestricted fit once from the lowest converged point.
This applies to fixed and profiled discrete choices, preserving explicit freezes.
Both attempts are retained under `fits`; `global_recovery` records the seed and
improvement. Use `scan_points` for likelihood differences against the selected
denominator. Historical `fits[].deltaNLL` values retain their explicitly named
original denominator. A failed recovery or remaining lower point still returns
nonzero; estimated EDM alone does not certify a global minimum.

Host RAM and device allocations are separate checks: the compiler guard is
8 GiB, while the default host guard is a **lifetime peak RSS of 11,264 MiB**
(11 GiB), including compilation and Python/NumPy memory. `fit` and `scan` accept
`--host-memory-limit-gib` when the allocated worker RAM permits a larger budget:

```bash
combine-jax scan model --device cpu --poi kl --points -15 1 10 26 \
  --host-memory-limit-gib 30 -o scan.json
```

The Python API is `run_model(..., host_memory_limit_gib=30)`. This only changes
the host guard; it does not change float64, convergence, the 8 GiB compiler
guard, or the batch scheduler's memory allocation. Reserve enough worker RAM
separately. `-M AsymptoticLimits` and `-M MultiDimFit` accept the same option
and apply it to both their process-group monitor and fit worker. Reports retain
the requested limit and measured peak; invalid/nonpositive limits are refused.
Reports distinguish current RSS,
lifetime peak, anonymous/file-backed pages, thread count and sampling stage.
Fewer CPU threads do not imply a lower host-memory peak; comparisons require
identical model/runtime hashes and stage measurements.

Shared-shape RooMultiPdf studies can opt into native-order batched profiling:

```bash
combine-jax import "$HIG_WORKSPACE" $HIG_OPTIONS \
  --data toys/toy_asimov --discrete profile \
  --discrete-profile-mode native-batched -o profiled_model
combine-jax scan profiled_model --device gpu --poi kl --points -15 1 10 26 \
  --candidate-batch-size 4 -o profiled_scan.json
```

This mode requires the workspace's registered category order. Reports retain
category traces, physical NLL and native masking offsets separately. Conditional
fits start from the global fit's values and categories. A lower conditional point
triggers one global recovery attempt; `scan_points` names the selected denominator.
The existing independent-shape mode remains the default. Native fixture checks
and full-HIG validation are separate; this option does not claim matching native
intermediate category choices or a certified full-HIG discrete result.

For an allocated H100/A100, replace `--device cpu` by `--device gpu`. The example
[`scripts/example_gpu_scan.sub`](scripts/example_gpu_scan.sub) transfers a runtime
and model archive and returns timing, convergence, memory and fit captures:

```bash
# On the preparation/submission host, not a memory-limited laptop:
cp "$DHI_COMBINE_JAX/runtime.tar.gz" runtime.tar.gz
tar -czf model.tar.gz model
condor_submit scripts/example_gpu_scan.sub
```

Edit the example's `arguments` to pass the exact scan grid. The published
83-point grid is -15,-14.5,...,26; an observed comparison should use the exact
HEPData point list. Fits use float64, corrected estimated EDM <1e-4 and the
8 GiB static allocation guard. Reports separate load/setup, tracing, compilation
and execution. A persistent `--cache` is optional. The LCG_110a CUDA view currently
selects ptxas 12.5.40 and triggers XLA's CUDA <=12.6.2 clamp warning; newer-compiler
and CPU fit comparisons remain necessary before a hardware agreement claim.

`--discrete profile` imports the existing independent-shape profiling path.
HIG's shared-category shapes still require the native-order batched extension;
that import fails explicitly until supported. The validated fixed-choice study
continues separately. Likewise, an r/r_gghh limit needs a separately prepared
background-only Asimov model with the selected strength floating: a kl-scan
model with those strengths folded is insufficient. The existing public
internal `combine-jax limit --model BACKGROUND_MODEL --poi r --backend gpu --output limit.json`
tool and `-M AsymptoticLimits` retain their provenance checks; HIG-specific preparation
and limit validation are still in progress.

## Development

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[standalone,test,output]'
# ROOT-dependent tests additionally need the pinned public Combine importer.
source scripts/env.sh
pytest -q tests/test_asymptotic_statistics.py tests/test_runtime_limits.py
```

[`skills/ad-port-and-validate`](skills/ad-port-and-validate/SKILL.md) is the agent
skill used to write the converters: how to port a RooFit/Combine model to an autodiff
framework and prove that values and derivatives match the native reference.

Legacy benchmark scripts are research utilities, not installation prerequisites.
Agreement and performance are dataset/configuration dependent; validate each new
model against its native reference before making a numerical or speed claim.

### Combine's code-generation math functions

`tests/test_combine_mathfuncs.py` runs the graph and tensor kernels that compute the
`RooFit::Detail::MathFuncs` functions of Combine's `interface/CombineMathFuncs.h` at about
1e4 seeded points per function, edges included. A check passes when
`|JAX - reference| <= K * eps * scale`:

| Check | Reference | K | scale |
|---|---|---|---|
| values | the C++ function | 4 | max abs reference over the outputs of one call (FastVerticalInterpHistPdf2, 2D2); abs reference per point (asymPow, parametricHistEvaluate, parametricHistIntegral); max abs reference over the points of one configuration (the other functions) |
| `jax.grad` | Clad's gradient of the C++ function; for FastVerticalInterpHistPdf2 and 2D2, of a weighted sum of its outputs | 16 | max abs Clad gradient of the argument over the configuration |
| FastVerticalInterpHistPdf2 and 2D2 built in RooFit and imported | the class's `getVal` and the C++ function on the inputs Combine's code generation builds; the three compared two by two | 4 | max abs reference over the bins of one parameter point |

The gradient check leaves out the asymPow configuration with kappas (1e-3, 1e3) and the FastVerticalInterpHistPdf2
points with a normalisation sum below 0.05, where cancellations exceed K.

Strict xfails state the differences found: Combine's `fastVerticalInterpHistPdf2D2` offsets the
morphs of each coefficient by nBinsY, and its code generation sizes the 2D2 tables
nBinsY * nBinsY; Clad 2.3 does not keep the per-iteration values of a two-declarator
declaration in `parametricMorphFunction` (gradient of `parametricHistIntegral` with two or more
morphs); combine-jax's `jax.grad` of `parametricHistEvaluate` is NaN where a bin other than
x's has parameter 0.

```bash
COMBINE_MATHFUNCS_H=/path/to/interface/CombineMathFuncs.h COMBINE_MATHFUNCS_REPORT=mathfuncs.txt \
  pytest -q -rxX tests/test_combine_mathfuncs.py
```

Without `COMBINE_MATHFUNCS_H` the header is taken from ROOT's include path, which has
`ROOT_INCLUDE_PATH` and Combine's include directories. Tests skip without the header, without Clad (gradients) or without Combine's
library (imported objects). `COMBINE_MATHFUNCS_REPORT` writes the largest
`|JAX - reference| / (eps * scale)` per test.

## License

Apache License 2.0, the same as CMS Combine. See [LICENSE](LICENSE).
