"""Bayesian A/B Test from summary counts (`SummaryStatsABTestBayesian`)."""

from __future__ import annotations

import math
from typing import Any, Literal

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import optimize, special, stats

import jasp
import jasp_graphs as jg

from ._common import (
    bf_plot_mode,
    import_jaspbayes,
    make_footnotes,
    plot_prior_posterior_curve,
    plot_single_curve_or_spike,
    safe_exp,
    unwrap_qml,
)

AbPlotType = Literal["logOddsRatio", "oddsRatio", "relativeRisk", "absoluteRisk", "p1P2"]
AbPriorPlotType = Literal[
    "logOddsRatio", "oddsRatio", "relativeRisk", "absoluteRisk", "p1P2", "p1", "p2"
]
AbRobBFType = Literal["BF10", "BF+0", "BF-0", "BF01", "BF0+", "BF0-"]


class SummaryStatsABTestOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    y1: int = Field(default=0, ge=0)
    n1: int = Field(default=0, ge=0)
    y2: int = Field(default=0, ge=0)
    n2: int = Field(default=0, ge=0)
    bayes_factor_type: jg.BFType = Field(default="BF10", alias="bayesFactorType")
    normal_prior_mean: float = Field(default=0.0, alias="normalPriorMean")
    normal_prior_sd: float = Field(default=1.0, alias="normalPriorSd", gt=0.0)
    descriptives_table: bool = Field(default=False, alias="descriptivesTable")
    prior_posterior_plot: bool = Field(default=False, alias="priorPosteriorPlot")
    prior_posterior_plot_type: AbPlotType = Field(
        default="logOddsRatio", alias="priorPosteriorPlotType"
    )
    bf_sequential_plot: bool = Field(default=False, alias="bfSequentialPlot")
    prior_plot: bool = Field(default=False, alias="priorPlot")
    prior_plot_type: AbPriorPlotType = Field(default="logOddsRatio", alias="priorPlotType")
    bf_robustness_plot: bool = Field(default=False, alias="bfRobustnessPlot")
    bf_robustness_plot_type: AbRobBFType = Field(default="BF10", alias="bfRobustnessPlotType")
    bayes_factor_order: Literal["bestModelTop", "nullModelTop"] = Field(
        default="bestModelTop", alias="bayesFactorOrder"
    )
    prior_model_probability_equal: float = Field(
        default=0.5, alias="priorModelProbabilityEqual", ge=0.0, le=1.0
    )
    prior_model_probability_greater: float = Field(
        default=0.25, alias="priorModelProbabilityGreater", ge=0.0, le=1.0
    )
    prior_model_probability_less: float = Field(
        default=0.25, alias="priorModelProbabilityLess", ge=0.0, le=1.0
    )
    prior_model_probability_two_sided: float = Field(
        default=0.0, alias="priorModelProbabilityTwoSided", ge=0.0, le=1.0
    )
    samples: int = Field(default=10000, ge=100, le=1000000)
    set_seed: bool = Field(default=False, alias="setSeed")
    seed: int = 1
    bf_robustness_plot_steps_prior_mean: int = Field(
        default=5, alias="bfRobustnessPlotStepsPriorMean", ge=3, le=50
    )
    bf_robustness_plot_steps_prior_sd: int = Field(
        default=5, alias="bfRobustnessPlotStepsPriorSd", ge=3, le=50
    )
    bf_robustness_plot_lower_prior_mean: float = Field(
        default=-0.5, alias="bfRobustnessPlotLowerPriorMean"
    )
    bf_robustness_plot_upper_prior_mean: float = Field(
        default=0.5, alias="bfRobustnessPlotUpperPriorMean"
    )
    bf_robustness_plot_lower_prior_sd: float = Field(
        default=0.1, alias="bfRobustnessPlotLowerPriorSd", gt=0.0
    )
    bf_robustness_plot_upper_prior_sd: float = Field(
        default=1.0, alias="bfRobustnessPlotUpperPriorSd", gt=0.0
    )

    @model_validator(mode="before")
    @classmethod
    def _unwrap(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        return {k: unwrap_qml(v) for k, v in data.items()}


def _what_label(what: str) -> str:
    return {
        "logOddsRatio": "Log Odds Ratio",
        "oddsRatio": "Odds Ratio",
        "relativeRisk": "Relative Risk",
        "absoluteRisk": "Absolute Risk",
        "p1P2": "p1 & p2",
        "p1": "p1",
        "p2": "p2",
    }.get(what, what)


def _ab_prior_quad(mu_psi: float, sigma_psi: float, n_pts: int = 51) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, ws = np.polynomial.hermite.hermgauss(n_pts)
    zs = math.sqrt(2.0) * xs
    ps = ws / math.sqrt(math.pi)
    b_g, p_g = np.meshgrid(zs, mu_psi + sigma_psi * zs, indexing="ij")
    w_g = np.outer(ps, ps)
    return special.expit(b_g - 0.5 * p_g).ravel(), special.expit(b_g + 0.5 * p_g).ravel(), w_g.ravel()


def _ab_post_quad(
    y1: int, n1: int, y2: int, n2: int, mu_psi: float, sigma_psi: float, n_pts: int = 41
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    def neg_lp(theta: np.ndarray) -> float:
        b, p = float(theta[0]), float(theta[1])
        e1, e2 = b - 0.5 * p, b + 0.5 * p
        ll = y1 * e1 - n1 * float(np.logaddexp(0.0, e1)) + y2 * e2 - n2 * float(np.logaddexp(0.0, e2))
        lp = -0.5 * b * b - 0.5 * ((p - mu_psi) / sigma_psi) ** 2
        return -(ll + lp)

    def grad(theta: np.ndarray) -> np.ndarray:
        b, p = float(theta[0]), float(theta[1])
        p1 = float(special.expit(b - 0.5 * p))
        p2 = float(special.expit(b + 0.5 * p))
        r1, r2 = y1 - n1 * p1, y2 - n2 * p2
        return np.array([-r1 - r2 + b, 0.5 * r1 - 0.5 * r2 + (p - mu_psi) / (sigma_psi * sigma_psi)])

    opt = optimize.minimize(neg_lp, x0=np.array([0.0, mu_psi]), jac=grad, method="BFGS")
    b0, p0 = float(opt.x[0]), float(opt.x[1])
    e1, e2 = b0 - 0.5 * p0, b0 + 0.5 * p0
    w1 = n1 * float(special.expit(e1) * special.expit(-e1))
    w2 = n2 * float(special.expit(e2) * special.expit(-e2))
    h_bb = w1 + w2 + 1.0
    h_bp = -0.5 * w1 + 0.5 * w2
    h_pp = 0.25 * (w1 + w2) + 1.0 / (sigma_psi * sigma_psi)
    hess = np.array([[h_bb, h_bp], [h_bp, h_pp]], dtype=np.float64)
    cov = np.linalg.inv(hess)
    chol = np.linalg.cholesky(cov)

    xs, ws = np.polynomial.hermite.hermgauss(n_pts)
    zs = math.sqrt(2.0) * xs
    ps = ws / math.sqrt(math.pi)
    z1, z2 = np.meshgrid(zs, zs, indexing="ij")
    z_mat = np.vstack([z1.ravel(), z2.ravel()])
    theta = np.array([[b0], [p0]]) + chol @ z_mat
    b_v, p_v = theta[0], theta[1]
    e1_v, e2_v = b_v - 0.5 * p_v, b_v + 0.5 * p_v
    ll_v = y1 * e1_v - n1 * np.logaddexp(0.0, e1_v) + y2 * e2_v - n2 * np.logaddexp(0.0, e2_v)
    lp_v = -0.5 * b_v * b_v - 0.5 * ((p_v - mu_psi) / sigma_psi) ** 2
    lg_v = -0.5 * (z_mat[0] ** 2 + z_mat[1] ** 2)
    log_w = ll_v + lp_v - lg_v + np.log(np.outer(ps, ps).ravel())
    log_w -= float(np.max(log_w))
    w_norm = np.exp(log_w)
    w_norm /= float(np.sum(w_norm))
    return special.expit(e1_v), special.expit(e2_v), p_v, w_norm


def _weighted_kde(vals: np.ndarray, weights: np.ndarray, grid: np.ndarray) -> np.ndarray:
    mu = float(np.sum(weights * vals))
    var = float(np.sum(weights * (vals - mu) ** 2))
    sd = math.sqrt(max(var, 1e-12))
    bw = max(1.06 * sd * (len(vals) ** -0.2), (float(grid[-1] - grid[0])) / 60.0, 1e-4)
    u = (grid[:, None] - vals[None, :]) / bw
    dens = (np.exp(-0.5 * u * u) @ weights) / (bw * math.sqrt(2.0 * math.pi))
    return dens


def _weighted_quantiles(vals: np.ndarray, weights: np.ndarray, qs: list[float]) -> list[float]:
    order = np.argsort(vals)
    vs = vals[order]
    ws = weights[order]
    cdf = np.cumsum(ws)
    cdf /= cdf[-1]
    return [float(np.interp(q, cdf, vs)) for q in qs]


def _ab_transform(p1: np.ndarray, p2: np.ndarray, psi: np.ndarray, what: str) -> np.ndarray:
    if what == "logOddsRatio":
        return psi
    if what == "oddsRatio":
        return np.exp(np.clip(psi, -30.0, 30.0))
    if what == "relativeRisk":
        return np.clip(p2, 1e-9, 1.0) / np.clip(p1, 1e-9, 1.0)
    if what == "absoluteRisk":
        return p2 - p1
    if what == "p1":
        return p1
    return p2


@jasp.step(cache="auto")
def _ab_fit_step(
    y1: int,
    n1: int,
    y2: int,
    n2: int,
    mu_psi: float,
    sigma_psi: float,
    p_two: float,
    p_gt: float,
    p_lt: float,
    p_eq: float,
) -> dict[str, Any]:
    jb = import_jaspbayes("Summary Statistics Bayesian A/B Test")
    res = jb.ab_test_bf(
        int(y1),
        int(n1),
        int(y2),
        int(n2),
        mu_psi=float(mu_psi),
        sigma_psi=float(sigma_psi),
        mu_beta=0.0,
        sigma_beta=1.0,
        prior_probs=[float(p_two), float(p_gt), float(p_lt), float(p_eq)],
        ci_level=0.95,
    )
    return dict(res)


@jasp.step(cache="auto")
def _ab_curve_step(
    y1: int,
    n1: int,
    y2: int,
    n2: int,
    mu_psi: float,
    sigma_psi: float,
    what: str,
    include_posterior: bool,
) -> dict[str, Any]:
    p1_pr, p2_pr, w_pr = _ab_prior_quad(mu_psi, sigma_psi, n_pts=41)
    psi_pr = np.log(np.clip(p2_pr, 1e-12, 1.0 - 1e-12) / np.clip(1.0 - p2_pr, 1e-12, 1.0)) - np.log(
        np.clip(p1_pr, 1e-12, 1.0 - 1e-12) / np.clip(1.0 - p1_pr, 1e-12, 1.0)
    )

    if what == "p1P2":
        grid = np.linspace(0.002, 0.998, 180)
        curves: dict[str, list[float]] = {
            "Prior p₁": _weighted_kde(p1_pr, w_pr, grid).tolist(),
            "Prior p₂": _weighted_kde(p2_pr, w_pr, grid).tolist(),
        }
        if include_posterior:
            p1_po, p2_po, _, w_po = _ab_post_quad(y1, n1, y2, n2, mu_psi, sigma_psi, n_pts=35)
            curves["Posterior p₁"] = _weighted_kde(p1_po, w_po, grid).tolist()
            curves["Posterior p₂"] = _weighted_kde(p2_po, w_po, grid).tolist()
        return {"x": grid.tolist(), "curves": curves}

    v_pr = _ab_transform(p1_pr, p2_pr, psi_pr, what)
    if what in ("p1", "p2"):
        grid = np.linspace(0.002, 0.998, 180)
        return {"x": grid.tolist(), "prior": _weighted_kde(v_pr, w_pr, grid).tolist()}

    if include_posterior:
        p1_po, p2_po, psi_po, w_po = _ab_post_quad(y1, n1, y2, n2, mu_psi, sigma_psi, n_pts=35)
        v_po = _ab_transform(p1_po, p2_po, psi_po, what)
        lo_q, med_q, hi_q = _weighted_quantiles(v_po, w_po, [0.025, 0.5, 0.975])
        lo_g, hi_g = _weighted_quantiles(v_po, w_po, [0.002, 0.998])
        null_x = 1.0 if what in ("oddsRatio", "relativeRisk") else 0.0
        lo = min(lo_g, null_x)
        hi = max(hi_g, null_x)
        if what == "absoluteRisk":
            lo, hi = max(-1.0, lo - 0.05), min(1.0, hi + 0.05)
        elif what in ("oddsRatio", "relativeRisk"):
            lo = max(0.0, lo)
            hi = max(hi * 1.05, null_x + 0.5)
        else:
            pad = max(0.25, 0.1 * (hi - lo))
            lo, hi = lo - pad, hi + pad
        grid = np.linspace(lo, hi, 220)
        if what == "logOddsRatio":
            pr_d = stats.norm.pdf(grid, loc=mu_psi, scale=sigma_psi)
        else:
            pr_d = _weighted_kde(v_pr, w_pr, grid)
        po_d = _weighted_kde(v_po, w_po, grid)
        p0 = float(stats.norm.pdf(0.0, loc=mu_psi, scale=sigma_psi)) if what == "logOddsRatio" else float(np.interp(null_x, grid, pr_d))
        q0 = float(np.interp(null_x, grid, po_d))
        return {
            "x": grid.tolist(),
            "prior": pr_d.tolist(),
            "posterior": po_d.tolist(),
            "null_x": float(null_x),
            "prior_at_null": p0,
            "posterior_at_null": q0,
            "median": float(med_q),
            "ci_lower": float(lo_q),
            "ci_upper": float(hi_q),
        }

    lo_g, hi_g = _weighted_quantiles(v_pr, w_pr, [0.005, 0.995])
    if what == "logOddsRatio":
        grid = np.linspace(mu_psi - 3.5 * sigma_psi, mu_psi + 3.5 * sigma_psi, 220)
        pr_d = stats.norm.pdf(grid, loc=mu_psi, scale=sigma_psi)
    else:
        grid = np.linspace(lo_g, hi_g, 220)
        pr_d = _weighted_kde(v_pr, w_pr, grid)
    return {"x": grid.tolist(), "prior": pr_d.tolist()}


@jasp.step(cache="auto")
def _ab_seq_step(
    y1: int,
    n1: int,
    y2: int,
    n2: int,
    mu_psi: float,
    sigma_psi: float,
    p_two: float,
    p_gt: float,
    p_lt: float,
    p_eq: float,
) -> dict[str, list[Any]]:
    """Deterministic proportional sequential posterior probability trajectory from 0 to (n1, n2)."""
    jb = import_jaspbayes("Summary Statistics Bayesian A/B Test")
    hyps: list[tuple[str, int, float]] = []
    if p_two > 0.0:
        hyps.append(("H1", 0, p_two))
    if p_gt > 0.0:
        hyps.append(("H+", 1, p_gt))
    if p_lt > 0.0:
        hyps.append(("H-", 2, p_lt))
    if p_eq > 0.0:
        hyps.append(("H0", 3, p_eq))

    n_total = n1 + n2
    n_steps = min(max(n_total, 2), 25)
    fracs = np.linspace(1.0 / n_steps, 1.0, n_steps)
    traj: dict[str, list[float]] = {nm: [p0] for nm, _, p0 in hyps}
    n_vec: list[float] = [0.0]

    for idx, f in enumerate(fracs):
        if idx % 8 == 0:
            jasp.check_cancelled()
        n1_k = max(0, int(round(n1 * f)))
        n2_k = max(0, int(round(n2 * f)))
        y1_k = min(n1_k, int(round(y1 * f)))
        y2_k = min(n2_k, int(round(y2 * f)))
        if n1_k + n2_k == 0 or float(n1_k + n2_k) == n_vec[-1]:
            continue
        fit = jb.ab_test_bf(
            y1_k,
            n1_k,
            y2_k,
            n2_k,
            mu_psi=float(mu_psi),
            sigma_psi=float(sigma_psi),
            mu_beta=0.0,
            sigma_beta=1.0,
            prior_probs=[float(p_two), float(p_gt), float(p_lt), float(p_eq)],
            ci_level=0.95,
        )
        n_vec.append(float(n1_k + n2_k))
        for nm, pos, _ in hyps:
            traj[nm].append(float(fit["post_probs"][pos]))

    steps: list[float] = []
    probs: list[float] = []
    mods: list[str] = []
    for nm, _, _ in hyps:
        vals = traj[nm]
        steps.extend(n_vec)
        probs.extend(vals)
        mods.extend([nm] * len(vals))
    return {"step": steps, "prob": probs, "model": mods}


@jasp.step(cache="auto")
def _ab_rob_step(
    y1: int,
    n1: int,
    y2: int,
    n2: int,
    p_two: float,
    p_gt: float,
    p_lt: float,
    p_eq: float,
    mu_lo: float,
    mu_hi: float,
    sg_lo: float,
    sg_hi: float,
    mu_steps: int,
    sg_steps: int,
) -> dict[str, list[float]]:
    jb = import_jaspbayes("Summary Statistics Bayesian A/B Test")
    mu_seq = np.linspace(float(mu_lo), float(mu_hi), int(mu_steps))
    sg_seq = np.linspace(float(sg_lo), float(sg_hi), int(sg_steps))

    mu_out: list[float] = []
    sg_out: list[float] = []
    lbf10_out: list[float] = []
    lbfp_out: list[float] = []
    lbfm_out: list[float] = []
    for s_val in sg_seq.tolist():
        for m_val in mu_seq.tolist():
            jasp.check_cancelled()
            fit = jb.ab_test_bf(
                int(y1),
                int(n1),
                int(y2),
                int(n2),
                mu_psi=float(m_val),
                sigma_psi=float(s_val),
                mu_beta=0.0,
                sigma_beta=1.0,
                prior_probs=[float(p_two), float(p_gt), float(p_lt), float(p_eq)],
                ci_level=0.95,
            )
            mu_out.append(float(m_val))
            sg_out.append(float(s_val))
            lbf10_out.append(float(fit["log_bf10"]))
            lbfp_out.append(float(fit["log_bf_plus_0"]))
            lbfm_out.append(float(fit["log_bf_minus_0"]))
    return {
        "mu": mu_out,
        "sigma": sg_out,
        "log_bf10": lbf10_out,
        "log_bf_plus_0": lbfp_out,
        "log_bf_minus_0": lbfm_out,
    }


def _plot_ab_p1p2(xx: list[float], curves: dict[str, list[float]]) -> alt.Chart:
    x_col: list[float] = []
    d_col: list[float] = []
    c_col: list[str] = []
    names = list(curves.keys())
    for nm, ys in curves.items():
        x_col.extend(xx)
        d_col.extend(ys)
        c_col.extend([nm] * len(xx))
    df = pl.DataFrame({"x": x_col, "density": d_col, "curve": c_col})
    return (
        alt.Chart(df)
        .mark_line(strokeWidth=2.0, clip=True)
        .encode(
            x=alt.X("x:Q", title="p1 & p2", scale=alt.Scale(domain=[0.0, 1.0])),
            y=alt.Y("density:Q", title="Density"),
            color=alt.Color("curve:N", title=None, sort=names, legend=alt.Legend(title=None)),
            tooltip=[
                alt.Tooltip("curve:N", title="Curve"),
                alt.Tooltip("x:Q", format=".3f", title="Probability"),
                alt.Tooltip("density:Q", format=".4f", title="Density"),
            ],
        )
        .properties(width=480, height=300)
    )


def _plot_ab_seq(step: list[float], prob: list[float], model: list[str]) -> alt.LayerChart:
    df = pl.DataFrame({"step": step, "prob": prob, "model": model})
    ord_m = list(dict.fromkeys(model))
    col_enc = alt.Color("model:N", title="Model", sort=ord_m, legend=alt.Legend(title="Model"))
    lines = (
        alt.Chart(df)
        .mark_line(strokeWidth=2.0, clip=True)
        .encode(
            x=alt.X("step:Q", title="Total n"),
            y=alt.Y("prob:Q", title="Posterior Probability", scale=alt.Scale(domain=[0.0, 1.0])),
            color=col_enc,
        )
    )
    pts = (
        alt.Chart(df)
        .mark_point(filled=True, size=50, clip=True)
        .encode(
            x=alt.X("step:Q", title="Total n"),
            y=alt.Y("prob:Q", title="Posterior Probability", scale=alt.Scale(domain=[0.0, 1.0])),
            color=col_enc,
            tooltip=[
                alt.Tooltip("model:N", title="Model"),
                alt.Tooltip("step:Q", title="n"),
                alt.Tooltip("prob:Q", format=".3f", title="P(M|data)"),
            ],
        )
    )
    return (
        alt.layer(lines, pts)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=480, height=300)
    )


@jasp.analysis(
    "SummaryStatsABTestBayesian",
    options_model=SummaryStatsABTestOptions,
)
def summary_stats_ab_test_bayesian(opts: SummaryStatsABTestOptions) -> jasp.Report:
    """Deterministic exact Bayesian A/B Test from summary counts."""
    report = jasp.Report()

    if opts.y1 > opts.n1 or opts.y2 > opts.n2:
        report.callout("invalidCounts", "Successes cannot exceed sample size in either group.", level="warning")
        return report

    bf_col_label = (
        "Log(BF₁₀)"
        if opts.bayes_factor_type == "LogBF10"
        else ("BF₀₁" if opts.bayes_factor_type == "BF01" else "BF₁₀")
    )
    cols = [
        jasp.TableColumn(key="Models", label="Models", type="string"),
        jasp.TableColumn(key="P(M)", label="P(M)", type="number"),
        jasp.TableColumn(key="P(M|data)", label="P(M|data)", type="number"),
        jasp.TableColumn(key="BF", label=bf_col_label, type="number"),
    ]

    if opts.n1 == 0 or opts.n2 == 0:
        report.table("abTestBayesianTable", "Bayesian A/B Test", columns=cols, rows=[])
        return report

    p_sum = (
        opts.prior_model_probability_equal
        + opts.prior_model_probability_greater
        + opts.prior_model_probability_less
        + opts.prior_model_probability_two_sided
    )
    if p_sum <= 0.0:
        report.callout("invalidPriors", "At least one model prior probability must be positive.", level="warning")
        return report

    p_eq = opts.prior_model_probability_equal / p_sum
    p_gt = opts.prior_model_probability_greater / p_sum
    p_lt = opts.prior_model_probability_less / p_sum
    p_two = opts.prior_model_probability_two_sided / p_sum

    fit = _ab_fit_step(
        opts.y1,
        opts.n1,
        opts.y2,
        opts.n2,
        opts.normal_prior_mean,
        opts.normal_prior_sd,
        p_two,
        p_gt,
        p_lt,
        p_eq,
    )

    log_bfs = [
        float(fit["log_bf10"]),
        float(fit["log_bf_plus_0"]),
        float(fit["log_bf_minus_0"]),
        0.0,
    ]
    prior_ps = [p_two, p_gt, p_lt, p_eq]
    post_ps = [float(x) for x in fit["post_probs"]]
    labels = [
        "Log odds ratio ≠ 0",
        "Log odds ratio > 0",
        "Log odds ratio < 0",
        "Log odds ratio = 0",
    ]
    active = [i for i in (3, 1, 2, 0) if prior_ps[i] > 0.0]

    if opts.bayes_factor_order == "bestModelTop":
        ordered = sorted(active, key=lambda i: post_ps[i], reverse=True)
        top_idx = ordered[0]
    else:
        ordered = ([3] if 3 in active else []) + [i for i in (1, 2, 0) if i in active]
        top_idx = 3 if 3 in active else ordered[0]

    ref_lbf = log_bfs[top_idx]
    rows: list[dict[str, Any]] = []
    for i in ordered:
        diff_lbf = log_bfs[i] - ref_lbf
        if opts.bayes_factor_type == "LogBF10":
            bf_disp = diff_lbf
        elif opts.bayes_factor_type == "BF01":
            bf_disp = safe_exp(-diff_lbf)
        else:
            bf_disp = safe_exp(diff_lbf)
        rows.append(
            {
                "Models": labels[i],
                "P(M)": prior_ps[i],
                "P(M|data)": post_ps[i],
                "BF": bf_disp,
            }
        )

    notes = make_footnotes(
        [
            "A positive log odds ratio means that the success rate in Group 2 is higher than in Group 1."
        ]
    )
    report.table("abTestBayesianTable", "Bayesian A/B Test", columns=cols, rows=rows, footnotes=notes)

    if opts.descriptives_table:
        report.table(
            "abTestBayesianDescriptivesTable",
            "Descriptives",
            columns=[
                jasp.TableColumn(key="group", label="", type="string"),
                jasp.TableColumn(key="counts", label="Counts", type="int"),
                jasp.TableColumn(key="total", label="Total", type="int"),
                jasp.TableColumn(key="proportion", label="Proportion", type="number"),
            ],
            rows=[
                {
                    "group": "Group 1",
                    "counts": opts.y1,
                    "total": opts.n1,
                    "proportion": float(opts.y1) / float(opts.n1),
                },
                {
                    "group": "Group 2",
                    "counts": opts.y2,
                    "total": opts.n2,
                    "proportion": float(opts.y2) / float(opts.n2),
                },
            ],
        )

    if opts.prior_plot:
        pr = _ab_curve_step(
            opts.y1,
            opts.n1,
            opts.y2,
            opts.n2,
            opts.normal_prior_mean,
            opts.normal_prior_sd,
            opts.prior_plot_type,
            False,
        )
        if opts.prior_plot_type == "p1P2":
            chart_pr = _plot_ab_p1p2(pr["x"], pr["curves"])
        else:
            chart_pr = plot_single_curve_or_spike(
                pr["x"],
                pr["prior"],
                x_label=_what_label(opts.prior_plot_type),
                y_label="Density",
                x_domain=(0.0, 1.0) if opts.prior_plot_type in ("p1", "p2") else None,
            )
        report.plot("priorPlot", f"Prior ({_what_label(opts.prior_plot_type)})", chart_pr)

    if opts.prior_posterior_plot:
        pp = _ab_curve_step(
            opts.y1,
            opts.n1,
            opts.y2,
            opts.n2,
            opts.normal_prior_mean,
            opts.normal_prior_sd,
            opts.prior_posterior_plot_type,
            True,
        )
        if opts.prior_posterior_plot_type == "p1P2":
            chart_pp = _plot_ab_p1p2(pp["x"], pp["curves"])
        else:
            bf_for_pp = float(fit["bf10"])
            chart_pp = plot_prior_posterior_curve(
                pp["x"],
                pp["prior"],
                pp["posterior"],
                bf10=bf_for_pp,
                log_bf10=float(fit["log_bf10"]),
                null_x=float(pp["null_x"]),
                prior_at_null=float(pp["prior_at_null"]),
                posterior_at_null=float(pp["posterior_at_null"]),
                median=float(pp["median"]),
                ci_lower=float(pp["ci_lower"]),
                ci_upper=float(pp["ci_upper"]),
                ci_level=0.95,
                parameter_label=_what_label(opts.prior_posterior_plot_type),
                hypothesis="two-sided",
                bf_type=bf_plot_mode(opts.bayes_factor_type),
                show_info=True,
            )
        report.plot(
            "priorPosteriorPlot",
            f"Prior and Posterior ({_what_label(opts.prior_posterior_plot_type)})",
            chart_pp,
        )

    if opts.bf_sequential_plot:
        seq = _ab_seq_step(
            opts.y1,
            opts.n1,
            opts.y2,
            opts.n2,
            opts.normal_prior_mean,
            opts.normal_prior_sd,
            p_two,
            p_gt,
            p_lt,
            p_eq,
        )
        report.plot(
            "bfSequentialPlot",
            "Sequential Analysis",
            _plot_ab_seq(seq["step"], seq["prob"], seq["model"]),
        )

    if opts.bf_robustness_plot:
        mu_lo = min(opts.bf_robustness_plot_lower_prior_mean, opts.bf_robustness_plot_upper_prior_mean)
        mu_hi = max(opts.bf_robustness_plot_lower_prior_mean, opts.bf_robustness_plot_upper_prior_mean)
        sg_lo = min(opts.bf_robustness_plot_lower_prior_sd, opts.bf_robustness_plot_upper_prior_sd)
        sg_hi = max(opts.bf_robustness_plot_lower_prior_sd, opts.bf_robustness_plot_upper_prior_sd)
        rob = _ab_rob_step(
            opts.y1,
            opts.n1,
            opts.y2,
            opts.n2,
            p_two,
            p_gt,
            p_lt,
            p_eq,
            mu_lo,
            mu_hi,
            sg_lo,
            sg_hi,
            opts.bf_robustness_plot_steps_prior_mean,
            opts.bf_robustness_plot_steps_prior_sd,
        )
        rt = opts.bf_robustness_plot_type
        if rt in ("BF10", "BF01"):
            lbfs = rob["log_bf10"]
        elif rt in ("BF+0", "BF0+"):
            lbfs = rob["log_bf_plus_0"]
        else:
            lbfs = rob["log_bf_minus_0"]
        invert = rt in ("BF01", "BF0+", "BF0-")
        bf_vals = [safe_exp(-lv if invert else lv) for lv in lbfs]

        mu_u = sorted({round(float(m), 6) for m in rob["mu"]})
        sg_u = sorted({round(float(s), 6) for s in rob["sigma"]}, reverse=True)
        mu_idx = {v: i for i, v in enumerate(mu_u)}
        sg_idx = {v: i for i, v in enumerate(sg_u)}
        mat = np.full((len(sg_u), len(mu_u)), np.nan, dtype=np.float64)
        for mr, sr, bv in zip(rob["mu"], rob["sigma"], bf_vals):
            mi = mu_idx.get(round(float(mr), 6))
            si = sg_idx.get(round(float(sr), 6))
            if mi is not None and si is not None and math.isfinite(bv) and bv > 0.0:
                mat[si, mi] = bv

        hm = jg.heatmap(
            row_labels=[f"{v:.2g}" for v in sg_u],
            col_labels=[f"{v:.2g}" for v in mu_u],
            values=mat,
            value_label=rt,
            x_label="Prior mean μψ",
            y_label="Prior SD σψ",
            annotate=(len(sg_u) <= 10 and len(mu_u) <= 10),
            value_format=".2f",
            color_scheme="redblue",
            domain_mid=1.0,
            log_scale=True,
            auto_text_color=True,
            width=480,
            height=320,
        )
        report.plot("bfRobustnessPlot", "Bayes Factor Robustness Check", hm)

    return report
