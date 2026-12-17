# AI.md

This file provides guidance to AI coding assistants (Claude Code, and others that read
this convention) when working with code in this repository.

## What this is

VISSSlib is the processing library for the VISSS (Video In Situ Snowfall Sensor), a
dual-camera instrument that images falling snow. Two stereo cameras ("leader" and
"follower") record video continuously; this library turns the raw per-camera video/CSV
files into calibrated particle-size distributions and derived microphysical products
(riming, aspect ratio, fall velocity, etc.). Companion repos: the data-acquisition
software (github.com/maahn/VISSS) and the VISSS2/VISSS3 hardware plans (Zenodo).

Background on the processing chain and the physics is in [docs/source/processing.rst](docs/source/processing.rst),
[docs/source/matching.rst](docs/source/matching.rst), and [docs/source/metaRotation.rst](docs/source/metaRotation.rst) —
read these before touching `matching.py` or the rotation/calibration retrieval code.

## Development commands

Install in editable mode (Python >= 3.11 required):

```bash
pip install -e .
```

Level 3 products additionally require PAMTRA (https://github.com/igmk/pamtra), which is
not a pip dependency and must be installed separately.

Run the full test suite:

```bash
pytest tests/
```

Run a single test file / test:

```bash
pytest tests/test_matching.py
pytest tests/test_products.py::TestProducts::test_processAll
```

There is no `pytest.ini`/`pyproject` test config and no CI workflow in this repo — plain
`pytest` defaults apply. Most tests (see `tests/helpers.py`) work against real sample data
that is lazily downloaded from a GitHub release asset (`testdata-vX.Y`, URL and SHA-256 in
`tests/helpers.py`) into `tests/data/` the first time
it's needed, so the first test run requires network access and takes noticeably longer.
Product filenames include the package version (`V1.2`), which `setuptools_scm` derives
from git tags. In a shallow clone without tags it falls back to `0.0`, and tests fail
with `IndexError` because they look for `V0.0` files. Fetch the history and tags first:

```bash
git fetch --unshallow --tags origin
pip install -e .
```

Each test reads its config via `readTestSettings("test_X.Y/testtmp_X.Y.yaml")`, which points
`tmpPath`/`fileQueue` at a per-hostname scratch dir under `tests/data/`; tests generally
`shutil.rmtree` that dir before running.

Formatting uses `black` (line-length 88, see `pyproject.toml`); there's no separate lint
config.

### Type checking (ty)

Type checking uses [ty](https://docs.astral.sh/ty/). Adoption is gradual: **only new
code is type checked**. `ty` checks only the files listed in the opt-in allowlist
`[tool.ty.src] include` in `pyproject.toml`. `tests/test_typecheck.py` (marked `unit`)
runs `ty check` as part of `pytest`, so a type error in a listed file fails the test
suite. If `ty` is not installed, the test is skipped.

```bash
ty check            # checks the allowlist only
pytest tests/test_typecheck.py
```

Rules:
- New modules: write them with type hints and add them to the allowlist.
- New functions in existing, unlisted modules: add type hints, but don't add the
  module to the allowlist until the whole module passes.
- Don't rewrite or annotate existing untyped code just to satisfy `ty`. Add a legacy
  module to the allowlist only when it already passes or needs only small fixes.
- Never remove a file from the allowlist to make the test pass. Fix the error, or use a
  targeted `# ty: ignore[rule]` with a short reason.

Build the docs (Sphinx, autodoc + `sphinx-argparse` for the CLI reference):

```bash
cd docs && make html
```

## Running the pipeline

The library is normally driven either as a Python API or via `python -m VISSSlib` (entry
point defined in `src/VISSSlib/__main__.py`, argument parser built by
`tools._create_parser()`). Every subcommand takes a YAML **settings** file (see `sample.yaml`
and `docs/source/config_files.rst`) and, for most levels, a **case** — either an integer
number of days to look back, or `"YYYYMMDD"`, `"YYYYMMDD-YYYYMMDD"`, or a comma-separated
list of dates (parsed by `tools.getCaseRange`).

```bash
python -m VISSSlib products.processAll settings.yaml YYYYMMDD-YYYYMMDD
python -m VISSSlib metadata.createEvent settings.yaml nDays --camera leader
python -m VISSSlib detection.detectParticles file.txt settings.yaml --skip-existing
python -m VISSSlib <command> --help
```

`products.submitAll` / the `worker` subcommand enqueue jobs into a `task-queue`
(`taskqueue.TaskQueue`, file-backed queue directory) that one or more `worker` processes
drain; `scripts/VISSSlib_slurm.sh` shows this pattern on a SLURM cluster. Note
`scripts/*.sh` reference an older `scripts.*` module layout and may not match the current
`__main__.py` command names — check `tools._create_parser()` for the authoritative command
list before relying on the shell scripts.

## Architecture

### Data levels and the processing DAG

Processing is organized into named **levels**, each with its own file layout and netCDF
schema. Roughly, in dependency order:

```
level0 (raw video/csv/jpg from acquisition, read-only input)
  -> metaEvents (per-camera daily status/blocking, from level0 csv+jpg)
  -> metaFrames (per-camera netCDF version of the frame timestamp csv)
  -> level1detect (per-camera, per-particle properties in pixel units; detection.py)
  -> metaRotation (leader/follower misalignment retrieval, daily; matching.py)
  -> level1match (particles matched between leader & follower cameras; matching.py)
  -> level1track (particles tracked across frames for fall velocity; tracking.py)
  -> level2detect / level2match / level2track (daily, calibrated to metric units,
     aggregated into size/shape distributions; distributions.py)
  -> level3combinedRiming (derived microphysics, e.g. riming; level3/combined_riming.py)
  -> allDone (sentinel marking a case fully processed)
```

`level1detect/level1match/level1track` are per-10-minute-file products (square corners in
the processing flowchart figure); most others are daily aggregates (rounded corners). This
dependency graph is encoded explicitly as `tools.LEVEL_REGISTRY` (`src/VISSSlib/tools.py`) —
that dict is the authoritative source of "what depends on what", not the prose above.
`products.DataProduct.__init__` resolves each level's `parentNames` from it, and each
processing function's own `tools.checkForExisting(..., fL=..., level=...)` skip-check
resolves the same declared parents (see `tools.resolveLevelParents`) rather than
hand-writing its own list — the two used to drift apart (see the `level2track`/`level2match`
case below) before they shared this one source.

One exception to the otherwise-parallel level2 products: `level2track` also depends on
`level2match` (not just `level1track`) — it reuses level2match's `zResidualTooWide` quality
flag rather than recomputing an equivalent from level1track data, since tracking's own
frame-to-frame continuity requirement already filters out most particles that would show a
wide Z-consistency residual, making an independent per-track computation largely
ineffective (see `distributions.getZResidualQuality`'s docstring). This means level2match
must be (re)built before level2track when reprocessing.

`products.DataProduct` is the central orchestration class: given a `level`, `case`,
`config`, and `camera`, it recursively builds its parent products, checks whether output
files already exist/are newer than their parents (`isComplete`, `_youngerThanParents`), and
if not, generates the shell commands needed to (re)produce them
(`generateCommands`/`generateAllCommands`). `products.processAll` / `processRealtime` /
`submitAll` are the entry points that walk this DAG for a case and either run commands
directly or push them onto the task queue. When adding a new product/level, you must wire
it into this `parentNames` block and into the module dispatch table in `__main__.py`.

### Frame mapping and per-file fallback (non-triggered cameras)

For deployments with `frameMapping` in `dataFixes` (mosaic_v1, hyytiala_v1,
gochang_v1, sail_v1), `fixes.createMosaicFrameMapping` builds a daily
`metaFrameMapping` (lag per follower run, tracked block by block because the lag
drifts, ghost frames, clock-offset knots). It is built inside `createMetaRotation`
and is a **hidden parent of level1match** (not in `LEVEL_REGISTRY`): after rebuilding
it, touch that day's metaRotation (`tools.touchOutputFile`) so children are regenerated.
`matching.matchParticles` is a thin wrapper around `_matchParticlesImpl`: with
`frameMappingFallback: true` a file whose mapping variant fails is retried once
without the mapping (plus `frameMappingFallbackFixes`); the output gets the attribute
`mosaicFrameMapping="fallback"` (attribute name kept from older files) and `fixes.mosaicUnmappedTimes` (level2 flag) respects it.
`frameMappingExclude` takes days out of the mapping altogether; use
`fixes.mosaicMappingActive(config, case_or_filename)` instead of testing `dataFixes` directly.
Do not combine with `captureIdOverflows` for 32-bit capture ids.

### Module map

- `files.py` — filename patterns and path resolution per level (`FindFiles`,
  `Filenames`); `dailyLevels`/`fileLevels`/`quicklookLevels*`/`imageLevels` in this module
  classify which levels are daily vs per-file vs quicklook-only vs image-producing.
- `metadata.py` — builds `metaEvents`/`metaFrames` from raw level0 csv/jpg.
- `detection.py` — single-camera particle detection (level1detect), OpenCV-based contour
  detection on video frames.
- `matching.py` — camera misalignment retrieval (`metaRotation`, Optimal-Estimation-based,
  see `docs/source/metaRotation.rst`) and stereo particle matching (`level1match`, see
  `docs/source/matching.rst`).
- `tracking.py` — frame-to-frame particle tracking (`level1track`) for fall velocity.
- `distributions.py` — daily calibration + aggregation into level2 distributions (imports
  `matching.py` via `from .matching import *`).
- `level3/` — derived level3 microphysical products; `combined_riming.py` implements the
  riming retrieval, `aux.py` holds shared helpers; `level3.AVAILABLE_PRODUCTS` registers
  which products exist.
- `av.py` — video (`VideoReader`)/metadata reading wrapper around the raw mov/mkv files.
- `quicklooks.py` — plotting/quicklook image generation for each level.
- `analysis.py` — higher-level/offline analysis helpers built on top of the products.
- `fixes.py` — targeted workarounds for known bugs/artifacts in specific historical data
  periods (campaign-specific patches), keyed by date/period.
- `tools.py` — grab-bag of shared infrastructure: settings loading (`readSettings`,
  `DEFAULT_SETTINGS`), the `DictNoDefault` (addict-based, KeyErrors on missing keys) config
  type, case/date-range parsing, the CLI parser (`_create_parser`), task-queue helpers
  (`runCommandInQueue`, `workers`).

### Configuration

Deployments are described by YAML settings files (see `sample.yaml`,
`docs/source/config_files.rst`) with keys like `leader`/`follower` (camera IDs),
`fps`/`frame_height`/`frame_width`, `path`/`pathOut`/`pathQuicklooks`
(templated with `{level}`), `site`, `start`/`end`, `rotate` (per-period camera
transformation priors), and `calibration`. The deployment files live in a separate
config repository, not here. `tools.readSettings` merges, via `layers.mergeLayers`
(lowest precedence first): `DEFAULT_SETTINGS`, the generation profile
`src/VISSSlib/instruments/generations/<visssGen>.yaml`, the instrument
`src/VISSSlib/instruments/<instrument>.yaml` (period valid at the deployment's start;
cameras, calibration; only if the deployment sets `instrument`), the deployment's
`include` files, and the deployment file. `dataFixes` is the union of all layers;
`${NAME}` in strings is replaced by environment variables. It warns on unknown keys
(except under `rotate`), resolves relative paths against the YAML file's directory, and
expands `$HOSTNAME`. The resulting config is an `addict`-based `DictNoDefault` — accessing
an undefined key raises `KeyError` rather than silently returning `{}`.
`python -m VISSSlib tools.showSettings settings.yaml` prints the merged result.

Where a value belongs: depends on the VISSS generation (resolution, contrast) → its
generation profile (blur tables: `blurTables.GENERATION_BLUR_TABLES`); on the physical
unit (cameras, lens, calibration) → the instrument file, as a new period when the
hardware changes; on the site or period → the deployment file. Don't add new
`if config.visssGen == ...` or `if config.site == ...` branches: add a setting to the
profile, or a named `dataFixes` entry. Algorithm constants that never vary per
deployment stay in the code.

### Logging

Logging goes through `loguru` (`from loguru import logger as log`), configured once in
`src/VISSSlib/__init__.py` (INFO+ to stdout, ERROR+ to stderr). Many top-level entry points
are wrapped in `@log.catch(reraise=True)`.
