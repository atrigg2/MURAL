# Soft Gamma Repeater Catalog

A Python analysis framework for building and analyzing soft gamma repeaters (SGRs) and other high-energy transients.

The project is built using the Gamma-ray Data Tools (GDT) Core package, ([Goldstein et al. 2024](https://github.com/USRA-STI/gdt-core)) and is designed to support transient-event preprocessing, background modeling, temporal analysis, spectral fitting, light-curve generation, and both interactive and batch workflows. The current implementation focuses on Fermi Gamma-ray Burst Monitor (GBM) data, with the long-term goal of extending the framework to additioanl instruments and data products.


## Overview

The SGR Catalog provides a modular workflow for the analysis of high-energy transient events. The framework is intended to support the construction of reporducible transient catalogs from event-level data while keeping instrument-specific handling separate from the core analysis logic.

The analysis workflow includes:

- event preprocessing and detector selection;
- source and background interval definition;
- background modeling;
- temporal analysis using Bayesian Blocks;
- burst-duration measurements;
- time-integrated and time-resolved spectral fitting;
- light-curve generation;
- interactive analysis of individual events; and
- batch processign of large event samples

The current implementation supports Fermi GBM data through GDT, with additional instruments intended to be incrporated as the project develops.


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

The source interval defines the portion of the event data associated with the tranxient. The background interval defines the surrounding data available for estimating the background.

In batch mode, these intervals can be supplied directly through the input manifest using:

```text
source_start
source_stop
background_start
background_stop
```
