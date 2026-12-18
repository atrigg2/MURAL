"""Validate the anchored isotonic duration estimator in t90_analysis.

These tests isolate the estimator from Bayesian Blocks by supplying a known
interval and a known background. Run them before and after each change.
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from mural import t90_analysis as t90

# Frozen estimator outputs from the unmodified module (see Section 1d).
BASELINE_PATH = Path(__file__).parent / "data" / "t90_estimator_baseline.json"

# Standard normal 95th percentile, hard-coded to avoid a scipy dependency.
# test_z95_constant verifies it against math.erf.
Z95 = 1.6448536269514722


def _normal_cdf(x):
    """Evaluate the standard normal CDF elementwise using math.erf.

    Uses only the standard library, so the tests need no scipy dependency.
    The loop is negligible for the few hundred edges used here.
    """
    x = np.asarray(x, dtype=float)
    values = [0.5 * (1.0 + math.erf(v / math.sqrt(2.0))) for v in x.ravel()]
    return np.array(values).reshape(x.shape)


def _gaussian_case(dt=0.01, sigma=0.3, amp=5000.0, brate=2000.0):
    """Return edges, expected source and background counts, and true T90.

    A Gaussian pulse centered at 1 s inside a known [-1, 3] s interval.
    The analytic T90 of a Gaussian is 2 * 1.645 * sigma.
    """
    edges = np.arange(-1.0, 3.0 + dt / 2, dt)
    # Expected source counts per bin: total pulse counts times the Gaussian
    # probability mass in each bin, with the pulse centered at 1 s.
    src = (
        amp * sigma * np.sqrt(2 * np.pi)
        * np.diff(_normal_cdf((edges - 1.0) / sigma))
    )
    bkg = np.full(src.size, brate * dt)
    truth = 2 * Z95 * sigma
    return edges, src, bkg, truth


def test_z95_constant():
    """The hard-coded 95th percentile reproduces a CDF of exactly 0.95."""
    assert _normal_cdf(np.array([Z95]))[0] == pytest.approx(0.95, abs=1e-12)

def _isotonic_minmax(y):
    """Equal-weight nondecreasing least-squares fit by the min-max formula.

    F_i = max over j <= i of min over k >= i of mean(y[j:k + 1]), from
    Barlow et al. (1972). An algorithm independent of PAVA; it is O(n^3), so
    use it only for short arrays.
    """
    y = np.asarray(y, dtype=float)
    n = y.size
    csum = np.r_[0.0, np.cumsum(y)]
    j = np.arange(n)[:, None]
    k = np.arange(n)[None, :]
    # Entries with j > k are undefined and never selected below.
    with np.errstate(divide="ignore", invalid="ignore"):
        means = (csum[k + 1] - csum[j]) / (k - j + 1)
    fitted = np.empty(n)
    for i in range(n):
        # Rows j <= i and columns k >= i, so every selected entry has j <= k.
        fitted[i] = means[: i + 1, i:].min(axis=1).max()
    return fitted


def _bounded_projection_violation(y, fitted, total):
    """Return feasibility and optimality violations for 0 <= F <= total.

    The feasible set {0 <= F_1 <= ... <= F_m <= total} is the convex hull of
    the m + 1 step vectors total * [i >= t]. A feasible F is the least-squares
    projection of y if and only if (y - F) . (v - F) <= 0 at every vertex v,
    so checking the vertices gives an exact optimality certificate.
    """
    y = np.asarray(y, dtype=float)
    fitted = np.asarray(fitted, dtype=float)
    m = y.size
    feasibility = max(
        -fitted[0],
        float(np.max(-np.diff(fitted), initial=0.0)),
        fitted[-1] - total,
        0.0,
    )
    residual = y - fitted
    # Row t is the vertex with value total at indices i >= t; t = 0 is all
    # total and t = m is all zero.
    vertices = total * (np.arange(m)[None, :] >= np.arange(m + 1)[:, None])
    optimality = max(float(np.max((vertices - fitted) @ residual)), 0.0)
    return feasibility, optimality


def test_pava_matches_minmax():
    """Unbounded equal-weight PAVA agrees with the independent min-max formula."""
    rng = np.random.default_rng(1)
    for _ in range(200):
        y = rng.normal(size=rng.integers(2, 60)).cumsum()
        assert np.allclose(
            t90._pava_duration_cumulative(y), _isotonic_minmax(y),
            rtol=0, atol=1e-10,
        )


def test_anchored_projection_hand_example():
    """Raw cumulative [0, 5, 1, 3, 10] projects to [0, 3, 3, 3, 10].

    PAVA pools 5 and 1 to 3, then 3 joins at the same level; the endpoints
    stay anchored. A feasible but nonoptimal running maximum must fail the
    certificate, confirming that the check can detect a wrong answer.
    """
    signed = np.array([5.0, -4.0, 2.0, 7.0])
    raw, projected = t90._anchored_isotonic_duration_cumulative(signed)
    assert np.allclose(raw, [0.0, 5.0, 1.0, 3.0, 10.0])
    assert np.allclose(projected, [0.0, 3.0, 3.0, 3.0, 10.0])
    y = raw[1:-1]
    feas, opt = _bounded_projection_violation(y, projected[1:-1], 10.0)
    assert feas == 0.0 and opt <= 1e-12
    feas_bad, opt_bad = _bounded_projection_violation(
        y, np.maximum.accumulate(y), 10.0
    )
    assert feas_bad == 0.0 and opt_bad > 1.0


def test_anchored_projection_is_bounded_optimum():
    """clip(PAVA) passes the exact bounded optimality certificate.

    Random walks are drawn so that both the lower (0) and upper (signed
    total) bounds are active in some cases; the test asserts that both
    occurred, so the clipping path cannot pass vacuously.
    """
    rng = np.random.default_rng(2)
    hit_low = hit_high = 0
    for _ in range(300):
        m = int(rng.integers(1, 40))
        total = float(rng.uniform(1.0, 20.0))
        y = np.cumsum(rng.normal(0.5, 2.0, m))
        # Signed counts that reproduce the interior cumulative y and total S.
        signed = np.diff(np.r_[0.0, y, total])
        _, projected = t90._anchored_isotonic_duration_cumulative(signed)
        interior = projected[1:-1]
        scale = 1.0 + np.sum(np.abs(y)) * total
        feas, opt = _bounded_projection_violation(y, interior, total)
        assert feas <= 1e-9 * scale
        assert opt <= 1e-9 * scale
        hit_low += int(np.any(interior == 0.0))
        hit_high += int(np.any(interior == total))
    assert hit_low > 0 and hit_high > 0


def test_monotone_input_unchanged_and_idempotent():
    """Nonnegative signed counts are unchanged; projecting twice equals once."""
    rng = np.random.default_rng(3)
    signed = rng.poisson(5, 50).astype(float) + 0.1
    raw, projected = t90._anchored_isotonic_duration_cumulative(signed)
    assert np.allclose(raw, projected)
    _, projected2 = t90._anchored_isotonic_duration_cumulative(
        np.diff(projected)
    )
    assert np.allclose(projected, projected2)

def test_uniform_profile_exact():
    """Top-hat over the full interval: T90 = 0.9 W and T50 = 0.5 W exactly.

    Net counts are 40 in every bin, so the CDF is exactly linear and the
    crossings must fall at the requested fractions of the interval width.
    """
    edges = np.linspace(0.0, 1.0, 101)
    obs, bkg = np.full(100, 50.0), np.full(100, 10.0)
    for lo, hi, expect in ((0.05, 0.95, 0.9), (0.25, 0.75, 0.5)):
        _, _, a, b, _ = t90._isotonic_background_subtracted_cdf(
            obs, bkg, edges, lo, hi
        )
        assert b - a == pytest.approx(expect, abs=1e-12)


@pytest.mark.parametrize("bkg_err", [0.0, -0.02, 0.02])
def test_injection_bias_gaussian(bkg_err):
    """Median bias against analytic truth; background errors are reported.

    Poisson realizations of a known Gaussian pulse are analyzed with the
    exact background (bkg_err = 0) or a deliberately scaled one. Only the
    unbiased case is asserted. The 5% tolerance is a starting criterion, not
    a derived bound; revise it from the measured bias, with justification.
    """
    rng = np.random.default_rng(4)
    edges, src, bkg, truth = _gaussian_case()
    durations = []
    for _ in range(300):
        obs = rng.poisson(bkg + src).astype(float)
        _, _, a, b, _ = t90._isotonic_background_subtracted_cdf(
            obs, bkg * (1 + bkg_err), edges, 0.05, 0.95
        )
        durations.append(b - a)
    durations = np.asarray(durations)
    bias = np.median(durations) - truth
    print(f"\nbkg_err={bkg_err:+.2f}: median bias={bias:+.4f} s "
          f"({bias / truth:+.1%}), scatter={np.std(durations):.4f} s")
    if bkg_err == 0.0:
        # Counting-only S/sqrt(N) is about 35 for this case.
        assert abs(bias) < 0.05 * truth
    elif bkg_err < 0.0:
        # Under-subtraction leaves a rising drift the projection cannot
        # remove, so S is inflated and both crossings move outward.
        assert bias > 0.0
    else:
        # Over-subtraction is partly absorbed by the anchored clipping, but
        # the post-burst decline still makes the CDF reach frac_hi early.
        assert bias < 0.0

def _snapshot_cases():
    """Fixed-seed synthetic cases spanning bright, faint, and noisy regimes.

    Each case returns (name, observed, background, edges). Counting-only
    S/sqrt(N) is about 35, 6, and 3, so the faint cases produce negative
    signed bins and exercise the isotonic projection.
    """
    edges, src, bkg, _ = _gaussian_case()
    cases = []
    for name, scale, seed in (("bright", 1.0, 10), ("faint", 0.15, 11),
                              ("very_faint", 0.07, 12)):
        rng = np.random.default_rng(seed)
        obs = rng.poisson(bkg + scale * src).astype(float)
        cases.append((name, obs, bkg, edges))
    return cases


def _snapshot_values():
    """Central crossings for every case and duration mode."""
    values = {}
    for name, obs, bkg, edges in _snapshot_cases():
        for mode, lo, hi in (("t90", 0.05, 0.95), ("t50", 0.25, 0.75)):
            try:
                _, _, a, b, _ = t90._isotonic_background_subtracted_cdf(
                    obs, bkg, edges, lo, hi
                )
                values[f"{name}_{mode}"] = [float(a), float(b)]
            except RuntimeError as exc:
                # Record failures too; a change in failure behavior matters.
                values[f"{name}_{mode}"] = f"RuntimeError: {exc}"
    return values


def test_regression_snapshot():
    """Central crossings must match the frozen pre-change baseline exactly.

    On first run, the baseline is written and the test is skipped. Commit
    the JSON file. Regenerate it ONLY when a change is intended to move the
    central estimate, and record why in the commit message.
    """
    current = _snapshot_values()
    if not BASELINE_PATH.exists():
        BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
        BASELINE_PATH.write_text(json.dumps(current, indent=2))
        pytest.skip(f"Baseline written to {BASELINE_PATH}; commit it")
    baseline = json.loads(BASELINE_PATH.read_text())
    assert current.keys() == baseline.keys()
    for key, expected in baseline.items():
        if isinstance(expected, str):
            assert current[key] == expected, key
        else:
            assert np.allclose(current[key], expected, rtol=0, atol=1e-12), key