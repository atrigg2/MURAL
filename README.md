
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)"
            srcset="assets/mural-icon-dark-transparent.png">
    <source media="(prefers-color-scheme: light)"
            srcset="assets/mural-icon-light-transparent.png">
    <img alt="MURAL Logo"
         src="assets/mural-icon-light-transparent.png"
         width="500">
  </picture>
</p>

<h1 align="center">MURAL</h1>

<p align="center">
  <strong>Magnetar Unified Record of Activity and Legacy</strong>
</p>


MURAL is a Python analysis framework for building catalogs of, and analyzing,
bursts from magnetars/soft gamma repeaters (SGRs) and other high-energy
transients.

The project is built on the Gamma-ray Data Tools (GDT) Core package
([Goldstein et al. 2024](https://github.com/USRA-STI/gdt-core)) and the
Fermi GBM mission package. MURAL coordinates event preprocessing, background
modeling, temporal analysis, spectral fitting, and the production of diagnostic
and catalog-level products. The current implementation focuses on Fermi
Gamma-ray Burst Monitor (GBM) data, with the long-term goal of supporting
additional instruments and data products.

**Current version: 0.1.1**

## Overview

MURAL provides a modular workflow for constructing reproducible transient
catalogs from event-level data while keeping instrument-specific handling
separate from the core analysis logic. GDT provides the underlying detector data
handling, background fitting, response handling, and spectral fitting.

The analysis workflow includes:

- event preprocessing and detector selection;
- source and background interval definition;
- temporal segmentation using Bayesian Blocks;
- detector-resolved polynomial background modeling;
- burst-duration measurements and temporal screening of magnetar giant-flare
  (MGF) candidates;
- time-integrated and time-resolved spectral fitting;
- spectral quality and goodness-of-fit diagnostics;
- light-curve generation;
- interactive analysis of individual events; and
- batch processing of triggered and untriggered events.

## Installation

MURAL requires Python 3.11 or later. To install from the repository in a new
virtual environment, run the following from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

For development, an editable installation can be used instead:

```bash
python -m pip install -e .
```

MURAL uses `astro-gdt-fermi>=2.2.2` and its compatible GDT dependencies, as
specified in the project configuration. Version 0.1.1 was validated using
GDT Core 2.2.3 and GDT Fermi 2.2.2 under Python 3.12. These are the tested
versions, not additional version restrictions.

If installing into an existing, compatible GDT environment, activate that
environment and use `python -m pip install --no-deps .` (or
`python -m pip install --no-deps -e .` for an editable installation) to avoid
changing its installed runtime dependencies. This assumes the required
packages are already installed. Verify dependency consistency with
`python -m pip check`.

## Analysis Workflow

The standard analysis pipeline is organized as a sequence of modular steps:

```text
Input event data and detector responses
        |
        v
Detector selection and preprocessing
        |
        v
Bayesian Blocks (timing detectors)
        |
        v
Background modeling
        |
        +--> Duration measurements
        +--> MGF temporal screening
        +--> Spectral analysis
        +--> Light curves and diagnostic products
        |
        v
Catalog-level outputs (batch mode)
```

Bayesian Blocks and background fitting are performed before the interactive
analysis menu is displayed. Subsequent analyses reuse the prepared detector
products and fitted backgrounds. Rerunning Bayesian Blocks from the menu also
reruns background fitting.

## Preprocessing Windows

The source window defines the data used to identify transient emission. The
background window defines the surrounding data available for estimating the
background. These are not necessarily the final burst integration interval or
the intervals actually used to fit the background.

Configured source and background windows are in seconds relative to the
**analysis event**. For a triggered burst analyzed at the GBM trigger time, the
analysis-event offset (`event_t0`) is zero. For an event offset from the
instrument trigger, including an untriggered burst within another trigger's
readout, MURAL translates the configured windows to trigger-relative times.
Bayesian Block edges, spectral integration intervals, and measured duration
boundary times retain the instrument-trigger time reference.

NaI detectors are used for GBM timing analysis. BGO detectors may also be
included in spectral analysis and in light curves that do not show Bayesian
Blocks. Energy selections are specified in keV and are limited by the available
instrument channels.

The standard batch CLI applies shared preprocessing settings to all events,
centered on their individual analysis-event times. Event-specific preprocessing
configurations and specialized background windows can be supplied through the
Python API. Arbitrary additional CSV columns are retained by the manifest
loader but are not automatically applied as preprocessing settings.

## Bayesian Blocks

MURAL uses Bayesian Blocks
([Scargle et al. 2013](https://ui.adsabs.harvard.edu/abs/2013ApJ...764..167S/abstract))
to identify statistically significant changes in the event rate and define
transient-analysis intervals. Counts from the selected timing detectors are
combined on a common fine time grid. Individual detector exposures are obtained
using the full-energy event streams to account for detector deadtime.

The first-run timing defaults are `p0=0.05` and `dt=0.002` s. Saved timing
settings take precedence when present.

In the current duration and time-integrated spectral workflow:

- the first and last Bayesian Blocks are excluded from the burst interval;
- the interior blocks define the burst interval; and
- the burst interval is not further restricted by a significance threshold
  relative to the fitted background.

This assumes that the source window contains suitable exterior blocks and
isolates the event of interest. Inspect the block boundaries and light curve
before interpreting the results, particularly when adjacent bursts or extended
emission are present. Longer source windows or finer time grids can increase
computation time.

## Background Modeling

MURAL uses GDT's polynomial background fitter. The default background selection
excludes the interior Bayesian Block interval with 0.5 s of padding on each side.
The background bin width is the larger of 0.256 s and the Bayesian Blocks time
bin width. The default candidate polynomial orders are zero through four, with
a sequential F-test (default `alpha=0.05`) used for order selection. The default
path may reuse a previously saved order.

Backgrounds for individual detectors retain the full native energy-channel
axis for spectral fitting. Separate energy-selected integrated background
products support timing diagnostics.

Version 0.1.1 provides two optional features in the native Python API:

- **Explicit background fitting intervals:** supply `fit_ranges` to replace
  the default Bayesian-Block-derived exclusion. Supply at least two ordered,
  disjoint intervals in seconds relative to the instrument trigger. They must
  lie within the prepared background window and use complete GDT bins. The caller is responsible for selecting
  burst-free intervals.
- **Adaptive polynomial candidate selection:** supply
  `min_bins_per_coefficient` to limit the candidate orders using the smallest
  usable full-width, positive-exposure bin count across detectors in each
  background group. With a value of 10, a polynomial of order `m` requires at
  least `10 * (m + 1)` usable bins. The sequential F-test still determines the
  selected order. Insufficient background data cause a failure rather than
  expansion of the protected intervals.

Both options are disabled by default. Neither is exposed through the standard
interactive or batch menus. Requested and actual fitted intervals, polynomial
selection information, and adaptive settings are recorded in the analysis
configuration when applicable.

## Duration Analysis

The pipeline supports the calculation of:

- **T50:** the interval between the 25% and 75% crossings of the cumulative
  background-subtracted counts;
- **T90:** the interval between the 5% and 95% crossings; and
- **T100:** the width of the interior Bayesian Blocks interval, from the second
  to the penultimate block edge.

T50 and T90 are calculated using an endpoint-anchored isotonic cumulative
net-count distribution within the burst interval. Their uncertainties, when
available, are approximate counting-only fractional RMS (FRMS) estimates,
conditional on the fitted background and fixed Bayesian Block interval. They do
not include the full uncertainty in background modeling or block selection.

The duration products include boundary times, quality diagnostics, and
uncertainty status. An uncertainty may be censored or unavailable; T100 is a
block-defined interval and has no estimated duration uncertainty. Missing
measurements or uncertainties should not be interpreted as zero.

## Spectral Analysis

The pipeline supports time-integrated and time-resolved spectral fitting using
GDT. Available spectral models include:

- power-law;
- Comptonized;
- Band;
- blackbody; and
- double blackbody.

The **best-fit model** option compares power-law, Comptonized, and Band using
fixed improvements in the fit statistic to decide whether to increase model
complexity. It does not include the two blackbody models, which can be selected
individually.

Available fit statistics are `cstat`, `pstat`, and `pgstat`. The supported
optimizers are TNC (default), Nelder-Mead, and SLSQP.

Time-integrated spectral analysis uses the interior Bayesian Blocks interval
(T100). Time-resolved fitting supports interior Bayesian Block intervals or
user-defined sub-intervals. Time-integrated products include parameter estimates,
90% asymmetric uncertainties where available, photon and energy fluences, and
spectral plots. The fluence integration energy range can be set independently
through the Python API.

### Optimizer fallback

For time-integrated P-stat fitting, the optional **TNC with Nelder-Mead fallback**
mode is available in both the interactive and batch menus. TNC-only fitting
remains the default.

A successful TNC attempt is retained without retrying. If TNC fails, does not
converge, or its convergence is unknown, MURAL attempts Nelder-Mead with a fresh
model initialization and the same prepared detector, response, and background
products. When both fits are available, the lower finite P-stat is preferred;
if the statistics tie or are both nonfinite, a converged Nelder-Mead is
preferred over a nonconverged or unknown TNC; otherwise TNC is retained. If
only one attempt completes, that fit is retained. Completed
attempt diagnostics and optimizer-specific plots are retained, with the
canonical plot corresponding to the selected fit when available.

This policy does not guarantee a global minimum or certify the preferred fit.
A nonconverged solution may be selected if its statistic is lower. Convergence,
parameter constraints, and goodness of fit must be assessed separately.

### Goodness of fit

MURAL provides Kaastra goodness-of-fit diagnostics for P-stat and Monte Carlo
goodness-of-fit diagnostics for PG-stat. Automatic goodness-of-fit diagnostics
are not currently supported for C-stat. These diagnostics do not override the
optimizer or best-fit model selection policy. Review the fit statistic, model
parameters, uncertainties, quality flags, and diagnostic plots together.

### Native fitter persistence

The Python API optionally saves native GDT fitter archives for time-integrated
P-stat fits using TNC, with or without fallback. Setting `save_fitters=True`
retains completed fitter objects, a YAML provenance manifest, checksums, and
associated plots. An unfitted Nelder-Mead fitter may also be saved when a
completed TNC fit explicitly failed to converge and there is no completed
Nelder-Mead attempt.

GDT's native fitter `save()` and `load()` methods are used; MURAL does not
implement an independent fitter serialization format. Load only trusted archives
with a compatible GDT version because the GDT loader uses pickle internally.
Archives do not provide a complete standalone MURAL session for reproducing all
duration or goodness-of-fit diagnostics. Automated independent recovery and
catalog merging are not part of this release.

## Light Curves

MURAL can generate the following light-curve products:

- light curve only;
- light curve with fitted background; and
- light curve with fitted background and Bayesian Blocks.

All three products may be selected together in batch mode. In the Bayesian
Blocks overlay, the observed light curve, fitted background, and block rates
use the same timing detectors and summed detector count-rate normalization.
The native Bayesian Block rates, which divide total counts by total detector
exposure, are not modified by plotting. The other plotting modes use all
prepared detectors.

## Usage

### Interactive analysis

The following example uses the Fermi GBM burst number `200415367`.

Start MURAL from the command line:

```bash
mural
```

When prompted, enter the nine-digit GBM burst number:

```text
Enter GRB name or burst number: 200415367
```

MURAL requests the preprocessing configuration for the burst. Pressing Enter
accepts the value shown in brackets. On a first run, the defaults are:

```text
Preprocess inputs (press Enter to accept defaults)

Use BGO data [yes]:
NaI Emin (keV) [8.0]:
NaI Emax (keV) [900.0]:
BGO Emin (keV) [200.0]:
BGO Emax (keV) [40000.0]:
Source window start (s) [-5.0]:
Source window end (s) [50.0]:
Background window start (s) [-200.0]:
Background window end (s) [50.0]:
```

For a short-burst analysis, the source and background windows and energy ranges
can be narrowed. For example:

```text
Preprocess inputs (press Enter to accept defaults)

Use BGO data [yes]:
NaI Emin (keV) [8.0]: 10.0
NaI Emax (keV) [900.0]: 500.0
BGO Emin (keV) [200.0]: 200.0
BGO Emax (keV) [40000.0]: 500.0
Source window start (s) [-5.0]: -2.0
Source window end (s) [50.0]: 2.0
Background window start (s) [-200.0]: -15.0
Background window end (s) [50.0]: 15.0
```

See [Trigg et al. (2024)](https://www.aanda.org/articles/aa/full_html/2024/07/aa48858-23/aa48858-23.html)
for scientific context on the analysis of magnetar giant flares. The settings
above are an illustrative starting point, not an exact reproduction of the
published analysis or a universal recommendation for every burst.

The selected preprocessing parameters are saved for reuse. MURAL also prompts
for a fallback localization energy band, with a standard (~50-300 keV) and a
low (~10-50 keV) option. This controls fallback localization, not the energy
range for the subsequent spectral fit. MURAL then retrieves the required GBM
data products, selects detectors, and prepares the event data.

Bayesian Blocks and background fitting run before the analysis menu:

```text
Analysis options:
 1. Bayesian Blocks analysis
 2. Light curve plotting
 3. Duration calculation
 4. MGF temporal test
 5. Spectral fitting
 0. Quit
```

For example, to calculate T90, select the duration analysis:

```text
Choose an option: 3

Duration calculation options:
 1. T50
 2. T90
 3. T100
 0. Back to main menu

Choose a duration option: 2
```

After the calculation, MURAL returns to the duration menu. Enter `0` to return
to the main analysis menu, where additional analyses can be run on the same
burst. For time-integrated spectral fitting with P-stat, select optimizer option
`4` to enable TNC with Nelder-Mead fallback.

When finished, enter `0` from the main analysis menu to exit MURAL.

### Local data

Existing local GBM TTE and response files can be used instead of downloading data:

```bash
mural --data-dir /path/to/gbm/bn200415367 \
      --detectors n0,n1,n3 \
      --output-root "$HOME/MURAL_single_bursts"
```

The detector names are illustrative; select detectors appropriate for the event
and available data. Optional `--ra` and `--dec` provide a localization override
in degrees, and `--event-t0` sets the analysis-event offset in trigger-relative
seconds. Use `mural --help` for available command-line arguments.

### Batch analysis

Batch processing is initiated with a CSV manifest. Each row must identify an
event by a GBM trigger name or event mission elapsed time (`EventMET`). Trigger
identifiers retain their leading zeros. For example, a minimal triggered-event
manifest is:

```csv
trigger_name
200415367
```

Optional manifest columns include `EventMET`, `parent_trigger_name`, `data_dir`,
`ra`, `dec`, and `DET` for detector overrides. For untriggered events, supply the
event MET and ensure that a local GBM readout with verified TTE coverage is
available. Parent association uses event coverage rather than simply choosing
the nearest trigger identifier.

Start a batch run with:

```bash
mural --file bursts.csv \
      --archive-root /path/to/gbm/triggers \
      --output-root "$HOME/MURAL_batch_results"
```

MURAL prompts for shared preprocessing settings, analyses, and analysis-specific
options. Results are written to `batch_results.csv` and per-event directories
under the output root. Time-resolved spectral fits also have a separate interval
CSV when those results are available. The batch table is updated after each
event, including failure information, so an unsuccessful event need not halt the
remaining analysis.

The optional `--catalog-background-plan` argument invokes a separate experimental
NaI-only catalog background pathway. Its energy-selected background products may
be incompatible with full-channel spectral inputs. For explicit full-channel
background fitting, use the native Python API below instead.

### Optional features through the Python API

For an existing MURAL session containing `prep` and `bb_result`, the native
background fitter can be configured as follows:

```python
from mural import bkgd_fit, spectral_fitting

# Illustrative trigger-relative intervals; select clean windows for your event.
session['bkgd_fit'] = bkgd_fit.run(
    session,
    alpha=0.05,
    orders=[0, 1, 2, 3, 4],
    fit_ranges=[(-9.984, -0.512), (1.024, 11.008)],
    min_bins_per_coefficient=10,
)

session['spectral_result'] = spectral_fitting.run(
    session,
    mode='time_integrated',
    model='comptonized',
    statistic='pstat',
    method='TNC',
    optimizer_fallback=True,
    save_fitters=True,
    fluence_energy_range=(8.0, 200.0),
)
```

This example assumes that preprocessing and Bayesian Blocks have already run
and the prepared background window covers the supplied intervals. Omitting the
new optional arguments preserves the default behavior. The source docstrings
describe the available arguments and returned scientific products.

## Outputs and Scientific Scope

MURAL records preprocessing, timing, and spectral configuration information in
YAML files and saves diagnostic plots alongside the analysis products. By
default, single-burst and batch outputs are rooted at
`~/MURAL_single_bursts` and `~/MURAL_batch_results`, respectively; these can be
changed using `--output-root`.

Version 0.1.1 is an early research-software release. The native improvements
passed 61 regression tests during development and were validated against
representative real GBM events,
including exact reproduction of reference durations and fit statistics for the
selected recovery cases. This does not establish scientific adequacy for every
burst, spectral model, detector selection, or background configuration.

The MGF temporal test is a screening tool, not a determination of physical
origin. Inspect duration quality, background choices, spectral convergence,
parameter constraints, and goodness of fit before interpreting catalog results.

MURAL consumes existing GBM detector response files through GDT. Generating
new instrument responses is outside the scope of MURAL. Additional instrument
support and broader catalog-specific analysis policies remain future work.
