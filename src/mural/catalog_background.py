"""Opt-in catalog-event polynomial backgrounds fitted with disjoint GDT intervals.

This experimental catalog background path is used by the CLI background-plan
option. All intervals are parent-trigger-relative seconds. The catalog plan,
not the fitter, selects scientifically acceptable, burst-free intervals.

This NaI-only path fits energy-sliced channels and is not equivalent to the
native full-channel background path. Its products may be incompatible with
full-channel GDT spectral inputs. For new analyses requiring spectral fits,
use ``bkgd_fit.run(session, fit_ranges=...)`` with intervals inside the prepared
background window. That API also supports optional adaptive order limits.
"""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite

import numpy as np
from gdt.core.background.binned import Polynomial
from gdt.core.background.fitter import BackgroundFitter
from gdt.core.background.primitives import BackgroundChannelRates
from gdt.core.binning.unbinned import bin_by_time

from .bkgd_fit import (
    BackgroundFitResult,
    BackgroundFitSummary,
    PolyFitResult,
    choose_poly_order_f_test,
    validate_ranges,
)


def select_plan_entry(plan, parent_trigger, event_met):
    """Select the unique catalog plan entry for a parent trigger and event.

    Args:
        plan (dict): Background plan containing an ``events`` list.
        parent_trigger (str): Parent GBM trigger identifier.
        event_met (float): Event mission elapsed time in seconds.

    Returns:
        (dict): Matching plan entry, within 1 microsecond of the event MET.

    Raises:
        ValueError: If the plan is invalid or does not contain exactly one
            matching entry.
    """
    if not isinstance(plan, Mapping) or not isinstance(plan.get("events"), list):
        raise ValueError("Catalog background plan requires an 'events' list")
    if event_met is None or not isfinite(float(event_met)):
        raise ValueError("Catalog background plan requires a finite event MET")

    parent = str(parent_trigger).lower().removeprefix("bn")
    matches = []
    for entry in plan["events"]:
        if not isinstance(entry, Mapping):
            raise ValueError("Catalog background plan entries must be mappings")
        configured_parent = str(entry.get("parent_trigger", "")).lower().removeprefix("bn")
        configured_met = entry.get("event_met")
        if configured_met is None:
            raise ValueError("Each catalog background entry needs 'event_met'")
        if configured_parent == parent and abs(float(configured_met) - float(event_met)) <= 1e-6:
            matches.append(entry)

    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one catalog background plan for parent={parent}, "
            f"EventMET={event_met}; found {len(matches)}"
        )
    return matches[0]


def run(session, policy):
    """Fit energy-selected NaI backgrounds from parent TTE using GDT.

    Args:
        session (dict): Analysis state containing prepared NaI detector data.
        policy (dict): Trigger-relative ``fit_ranges`` in seconds,
            ``polynomial_order`` (0--4 or ``"auto"``, default 1), and
            ``bin_width`` in seconds (default 0.256).

    Returns:
        (:class:`~mural.bkgd_fit.BackgroundFitResult`): Fitted backgrounds
            evaluated on the event-local background window.

    Raises:
        ValueError: If the policy, detector selection, or fitting coverage
            is invalid.

    Note:
        This experimental NaI-only path fits energy-sliced channels; its
        products are not interchangeable with full-channel spectral inputs.
        Use :func:`~mural.bkgd_fit.run` with explicit intervals for the
        full-channel workflow. Predictions must be finite and nonnegative.
    """
    prep = session.get("prep")
    if prep is None:
        raise ValueError("Catalog background fitting requires session['prep']")
    if not isinstance(policy, Mapping):
        raise ValueError("Catalog background policy must be a mapping")

    ranges = validate_ranges(policy.get("fit_ranges"))
    requested_order = policy.get("polynomial_order", 1)
    if requested_order == "auto":
        orders = list(range(5))
    elif type(requested_order) is int and requested_order in range(5):
        orders = [requested_order]
    else:
        raise ValueError("Catalog polynomial_order must be 0, 1, 2, 3, 4, or 'auto'")
    width = float(policy.get("bin_width", 0.256))
    if not isfinite(width) or width < 0.256:
        raise ValueError("Catalog background bin_width must be >= 0.256 s")
    if sum(b - a for a, b in ranges) < 10 * width * (max(orders) + 1):
        raise ValueError("Insufficient selected fitting exposure for the requested order")

    detectors = list(prep.prepared_detectors)
    if not detectors or any(det.spec.background_group != "nai" for det in detectors):
        raise ValueError("Stage 4 catalog pilot supports NaI detectors only (disable BGO)")

    # Prepare each detector once. Every polynomial order uses the exact same
    # disjoint catalog-selected fit ranges and event-local evaluation grid.
    prepared = []
    names = set()
    common_lo = common_hi = None

    for detector in prep.prepared_detectors:
        name = detector.spec.name.lower()
        if name in names:
            raise ValueError(f"Duplicate catalog background detector: {name}")
        names.add(name)

        # The legacy background_tte is event-centered and can be too short to
        # contain the selected fitting ranges. Fit from the full parent TTE.
        full_times = np.asarray(detector.tte.data.times, dtype=float)
        if not full_times.size or ranges[0][0] < full_times[0] or ranges[-1][1] > full_times[-1]:
            raise ValueError(f"{name}: fitting intervals extend outside parent TTE events")
        # Bin the full parent TTE before selecting the energy band.
        # Binning a negative-time TTE slice with time_ref=0 can produce
        # artificial bins extending beyond the slice's final event.
        fit_phaii = detector.tte.to_phaii(
            bin_by_time, width, time_ref=0.0
        ).slice_energy(tuple(detector.spec.energy_range))

        # Use only full-parent bins overlapping actual event-local TTE
        # coverage. Preserve the validated local-model span check below.
        local_times = np.asarray(detector.background_tte.data.times, dtype=float)
        if local_times.size < 2 or not np.all(np.isfinite(local_times)):
            raise ValueError(f"{name}: invalid event-local TTE time coverage")

        all_lo = np.asarray(fit_phaii.data.tstart, dtype=float)
        all_hi = np.asarray(fit_phaii.data.tstop, dtype=float)
        use = (all_lo < local_times[-1]) & (all_hi > local_times[0])
        lo, hi = all_lo[use], all_hi[use]
        if lo.size < 2 or (lo[0] < ranges[0][0] - 1e-9 or hi[-1] > ranges[-1][1] + 1e-9):
            raise ValueError(f"{name}: event background window outside fitted local span")
        if common_lo is None:
            common_lo, common_hi = lo, hi
        elif (lo.shape != common_lo.shape or
              not np.allclose(lo, common_lo, atol=1e-9, rtol=0) or
              not np.allclose(hi, common_hi, atol=1e-9, rtol=0)):
            raise ValueError("Catalog detector background evaluation grids are not aligned")

        fitter = BackgroundFitter.from_phaii(
            fit_phaii, Polynomial, time_ranges=ranges
        )
        prepared.append((detector, name, fitter, lo, hi))

    # Select one shared NaI order, as in MURAL's established background fitter.
    # Cache each interpolated result when its order is fitted, avoiding a
    # second fit of the selected order after the F-test stops.
    tested_orders = {}
    backgrounds_by_order = {}
    ftest = []
    best_order = orders[0]
    for order in orders:
        detector_backgrounds_for_order = {}
        stats, dofs = [], []
        stat_names = set()
        for detector, name, fitter, lo, hi in prepared:
            fitter.fit(order=order)
            detector_backgrounds_for_order[name] = fitter.interpolate_bins(lo, hi)
            stats.append(float(np.sum(fitter.statistic)))
            dofs.append(float(np.sum(fitter.dof)))
            stat_names.add(str(fitter.statistic_name))

        if len(stat_names) != 1:
            raise ValueError("Catalog detector fit statistics are inconsistent")
        result = PolyFitResult(
            order=order,
            stat_name=stat_names.pop(),
            stat_total=float(sum(stats)),
            dof_total=float(sum(dofs)),
            background_rates=(next(iter(detector_backgrounds_for_order.values()))
                              if len(prepared) == 1 else None),
        )
        tested_orders[order] = result
        backgrounds_by_order[order] = detector_backgrounds_for_order
        print("Catalog background NaI", order, result.stat_name,
              result.stat_total, result.dof_total)
        if requested_order == "auto" and len(tested_orders) > 1:
            fitted = sorted(tested_orders)
            best_order, ftest = choose_poly_order_f_test(
                fitted,
                [tested_orders[o].stat_total for o in fitted],
                [tested_orders[o].dof_total for o in fitted],
                alpha=0.05,
            )
            if best_order != order:
                break
        else:
            best_order = order

    detector_backgrounds = backgrounds_by_order[best_order]
    integrated_backgrounds = []
    for detector, name, _, lo, hi in prepared:
        background = detector_backgrounds[name]
        model_rates = np.asarray(background.rates, dtype=float)
        model_unc = np.asarray(background.rate_uncertainty, dtype=float)
        if (model_rates.ndim != 2 or model_rates.shape[0] != lo.size or
            not np.all(np.isfinite(model_rates)) or np.any(model_rates < 0) or
            model_unc.shape != model_rates.shape or
            not np.all(np.isfinite(model_unc)) or np.any(model_unc < 0)):
            raise ValueError(f"{name}: invalid catalog event-local channel background")
        integrated_backgrounds.append(background.integrate_energy(*detector.spec.energy_range))

    if len(integrated_backgrounds) == 1:
        integrated = integrated_backgrounds[0]
        chosen = next(iter(detector_backgrounds.values()))
    else:
        channel_backgrounds = [
            BackgroundChannelRates(
                np.asarray(bg.rates)[:, None],
                np.asarray(bg.rate_uncertainty)[:, None],
                bg.tstart, bg.tstop, np.array([0]), exposure=bg.exposure,
            )
            for bg in integrated_backgrounds
        ]
        integrated = BackgroundChannelRates.sum_time(channel_backgrounds)
        chosen = None

    summary = BackgroundFitSummary(
        best_order=best_order,
        ftest=ftest,
        tested_orders=tested_orders,
        chosen_background=chosen,
        integrated_background=integrated,
    )
    print(f"Catalog background: NaI order={best_order}; ranges={ranges}")
    return BackgroundFitResult(
        groups={"nai": summary},
        detector_backgrounds=detector_backgrounds,
    )
