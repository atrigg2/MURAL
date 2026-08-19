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

```bash
python -m pip install -e .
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

