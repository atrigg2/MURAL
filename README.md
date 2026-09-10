# MURAL

## Magnetar Unified Record of Activity and Legacy

A Python analysis framework for building and analyzing magnetars/soft gamma repeaters (SGRs) and other high-energy transients.

The project is built using the Gamma-ray Data Tools (GDT) Core package, ([Goldstein et al. 2024](https://github.com/USRA-STI/gdt-core)) and is designed to support transient-event preprocessing, background modeling, temporal analysis, spectral fitting, light-curve generation, and both interactive and batch workflows. The current implementation focuses on Fermi Gamma-ray Burst Monitor (GBM) data, with the long-term goal of extending the framework to additional instruments and data products.


## Overview

The MURAL provides a modular workflow for the analysis of high-energy transient events. The framework is intended to support the construction of reproducible transient catalogs from event-level data while keeping instrument-specific handling separate from the core analysis logic.

The analysis workflow includes:

- event preprocessing and detector selection;
- source and background interval definition;
- background modeling;
- temporal analysis using Bayesian Blocks;
- burst-duration measurements;
- time-integrated and time-resolved spectral fitting;
- light-curve generation;
- interactive analysis of individual events; and
- batch processing of large event samples

The current implementation supports Fermi GBM data through GDT, with additional instruments intended to be incrporated as the project develops.


## Installation

MURAL can be installed from the repository using:

To install via ``pip``, navigate to the directory where you want the virtual
environment to live and::

```bash    
    $ python3 -m venv mural
    $ source mural/bin/activate
```

This will create a new virtual environment called "mural" and activates the 
environment.

```bash
python -m pip install .
```


## Analysis Workflow

The analysis pipeline is organized as a sequence of modular processing steps:

```text
Input event data
        |
        v
Preprocessing
        |
        v
Background modeling
        |
        v
Temporal analysis
        |
        +--> Bayesian Blocks
        |
        +--> Duration measurements
        |
        v
Spectral analysis
        |
        v
Light-curve and diagnostic products
        |
        v
Catalog-level outputs
```

## Preprocessing Windows

Each event is analyzed using event-specific source and background time intervals.

The source interval defines the portion of the event data associated with the transient. The background interval defines the surrounding data available for estimating the background.

In batch mode, these intervals can be supplied directly through the input manifest using:

```text
source_start
source_stop
background_start
background_stop
```


## Bayesian Blocks

The pipeline uses Bayesian Blocks ([Scargle, J. et al. 2013](https://ui.adsabs.harvard.edu/abs/2013ApJ…764..167S)) to identify statistically significant changes in the event rate and to define time intervals for transient analysis.

In the current duration workflow:

- the first Bayesian Block is treated as background;
- the last Bayesian Block is treated as background; and
- the interior blocks define the burst interval.

Block significance relative to the fitted background may be reported diagnostically, but it does not impose an additional threshold on the burst interval selected from the Bayesian Blocks.

>[!NOTE]
The Bayesian Blocks analysis may take longer for larger background intervals.

## Duration Analysis

The pipeline supports the calculation of:

- T50;
- T90; and
- T100.

The resulting duration products include the measured duration, its uncertainty, and the corresponding lower and upper time bounds.


## Spectral Analysis

The pipeline supports both time-integrated and time-resolved spectral fitting:

Available spectral models currently include:

- best-fit model selection (which tests the three models below and compares them to determine the best-fitting model);
- power-law;
- Comptonized; and
- Band.

Available fit statistics include:

- `cstat`;
- `pstat`; and
- `pgstat`.

Time-integrated spectral analysis is performed over the T100 burst interval as determined by the Bayesian Blocks analysis. Time-resolved analysis supports fitting over user-defined or pipeline-define sub-intervals.


## Light Curves

The pipeline can generate light-curve products for visual inspection of the transient and its surrounding background.

Available light-curve modes currently include:

- light curve only;
- light curve with fitted background;
- light curve with fitted background and Bayesian Blocks; and
- generation of all available light-curve products.

These products are intended to provide a visual summary of the event-rate structure and the timing features identified during analysis.


## Usage

Mural can be used interactively to analyze a single event. The following example uses the Fermi GBM burst number '200415367'.

Start MURAL from the command line:

```bash
mural
```
When prompted, enter the nine-digit GBM burst number:

```text
Enter GRB name or burst number: 200415367
```

MURAL will then request the preprocessing configuration for the burst. Pressing Enter without supplying a value accepts the value shown in brackets.

For example:

```text
Preprocess inputs (press ENTER to accept defaults)

Use BGO data [yes]:
NaI Emin (keV) [8.0]:
NaI Emax (keV) [900.0]:
BGO Emin (keV) [200.0]:
BGO Emax (keV) [40000.0]:
Source window start (s) [-5.0]:
Source window stop (s) [5.0]:
Background window start (s) [-200.0]:
Background window stop (s) [50.0]:
```

For this example, pressing Enter at each prompt uses the default configuration shown above. 

We suggest using the following values, which are consisitent with the analysis in ([Trigg, A. C. et al. 2024](https://www.aanda.org/articles/aa/full_html/2024/07/aa48858-23/aa48858-23.html)):

```text
Preprocess inputs (press ENTER to accept defaults)

Use BGO data [yes]:
NaI Emin (keV) [8.0]: 10.0
NaI Emax (keV) [900.0]: 500.0
BGO Emin (keV) [200.0]: 10.0
BGO Emax (keV) [40000.0]: 500.0
Source window start (s) [-5.0]: -2.0
Source window stop (s) [5.0]: 2.0
Background window start (s) [-200.0]: -15.0
Background window stop (s) [50.0]: 15.0
```

The source and background times are given in seconds relative to the GBM trigger time. The selected preprocessing parameters are saved for the burst so that they can be reused is later analysis.

MURAL then retrieves the required GBM data products, selects the appropriate detectors, and prepares the event data. Bayesian Blocks and background fitting are run as part of the initial preprocessing before the interactive analysis menu is displayed.

The available single-burst analyses are:

```text
Analysis options:
 1. Bayesian Blocks analysis
 2. Light curve plotting
 3. Duration calculation
 4. MGF termporal test
 5. Spectral fitting
 0. Quit
 ```

 For example, to calculate T90 for trigger '200415367', select the duration analysis:

 ```text
 Choose an option: 3

 Duration calculation options:
  1. T50
  2. T90
  3. T100
  0. Back to main menu

Choose a duration option: 2
```

After the calculation is complete MURAL returns to the duration menu. Enter '0' to return to the main analysis menu, where additional analyses can be run on the same burst.

When finished, enter '0' fomr the main analysis menu to exit MURAL.
