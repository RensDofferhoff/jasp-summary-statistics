"""Bayesian Z-Test from summary statistics (`SummaryStatsBayesianZTest`)."""

from __future__ import annotations

import math
from typing import Any, Literal

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import stats

import jasp
import jasp_graphs as jg

from ._common import (
    CITATIONS,
    AlternativeQML,
    bf_header,
    bf_plot_mode,
    make_footnotes,
    norm_alt,
    parse_formula_allow_inf,
    parse_formula_list,
    plot_prior_posterior_curve,
    recode_bf,
    safe_exp,
    unwrap_qml,
)


class SummaryStatsBayesianZTestOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    data_type: Literal["esAndSe", "esAndCi", "esAndCiLog", "esAndN"] = Field(
        default="esAndSe", alias="dataType"
    )
    data_es: Any = Field(default="0", alias="dataEs")
    data_se: Any = Field(default="1", alias="dataSe")
    data_sd: Any = Field(default="1", alias="dataSd")
    data_n: Any = Field(default="1", alias="dataN")
    data_l_ci: Any = Field(default="-1.96", alias="dataLCi")
    data_u_ci: Any = Field(default="1.96", alias="dataUCi")
    alternative: AlternativeQML = "twoSided"
    prior_mean: Any = Field(default="0", alias="priorMean")
    prior_sd: Any = Field(default="1", alias="priorSd")
    bayes_factor_type: jg.BFType = Field(default="BF10", alias="bayesFactorType")
    default_bf: bool = Field(default=False, alias="defaultBf")
    default_bf_type: Literal["select", "cohensD", "logOr", "logHr", "custom"] = Field(
        default="select", alias="defaultBfType"
    )
    default_bf_sd: float = Field(default=1.0, alias="defaultBfSd", ge=0.0)
    prior_posterior_plot: bool = Field(default=False, alias="priorPosteriorPlot")
    prior_posterior_plot_additional_info: bool = Field(
        default=True, alias="priorPosteriorPlotAdditionalInfo"
    )
    bf_robustness_plot: bool = Field(default=False, alias="bfRobustnessPlot")
    bf_robustness_plot_prior_mean_min: float = Field(
        default=-1.0, alias="bfRobustnessPlotPriorMeanMin"
    )
    bf_robustness_plot_prior_mean_max: float = Field(
        default=1.0, alias="bfRobustnessPlotPriorMeanMax"
    )
    bf_robustness_plot_prior_sd_min: float = Field(
        default=0.0, alias="bfRobustnessPlotPriorSdMin", ge=0.0
    )
    bf_robustness_plot_prior_sd_max: float = Field(
        default=1.0, alias="bfRobustnessPlotPriorSdMax", ge=0.0
    )
    bf_robustness_plot_prior_contour: bool = Field(
        default=False, alias="bfRobustnessPlotPriorContour"
    )
    bf_robustness_plot_prior_contour_values: str = Field(
        default="1/100, 1/30, 1/10, 1/3, 1, 3, 10, 30, 100",
        alias="bfRobustnessPlotPriorContourValues",
    )

    @model_validator(mode="before")
    @classmethod
    def _unwrap(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        return {k: unwrap_qml(v) for k, v in data.items()}


def ztest_log_bf10(
    x: float, se: float, mu: float, sigma: float, alternative: str = "twoSided"
) -> float:
    """Exact closed-form Normal-Normal Bayes factor log(BF₁₀) matching `summarystatsbayesianztest.R`."""
    if se <= 0.0:
        return float("nan")
    if sigma == 0.0:
        # Point alternative N(mu, 0) vs point null N(0, 0)
        z_m = (x - mu) / se
        z_0 = x / se
        return 0.5 * (z_0 * z_0 - z_m * z_m)

    var_tot = se * se + sigma * sigma
    log_bf_unc = float(
        stats.norm.logpdf(x, loc=mu, scale=math.sqrt(var_tot))
        - stats.norm.logpdf(x, loc=0.0, scale=se)
    )
    if alternative == "twoSided":
        return log_bf_unc

    post_var = (se * se * sigma * sigma) / var_tot
    post_sd = math.sqrt(post_var)
    post_mean = (mu * se * se + x * sigma * sigma) / var_tot
    if alternative == "greater":
        num = float(stats.norm.logcdf(post_mean / post_sd))
        den = float(stats.norm.logcdf(mu / sigma))
        return log_bf_unc + num - den
    if alternative == "less":
        num = float(stats.norm.logcdf(-post_mean / post_sd))
        den = float(stats.norm.logcdf(-mu / sigma))
        return log_bf_unc + num - den
    return float("nan")


@jasp.step(cache="auto")
def _ztest_fit_step(
    es: float,
    se: float,
    mu: float,
    sigma: float,
    alternative: str,
    default_sd: float | None,
) -> dict[str, float]:
    log_bf10 = ztest_log_bf10(es, se, mu, sigma, alternative)
    z0 = es / se
    log_max_bf = 0.5 * z0 * z0
    log_def_bf = ztest_log_bf10(es, se, 0.0, default_sd, "twoSided") if default_sd is not None else float("nan")
    return {
        "es": float(es),
        "se": float(se),
        "log_bf10": float(log_bf10),
        "bf10": float(safe_exp(log_bf10)),
        "log_max_bf": float(log_max_bf),
        "max_bf": float(safe_exp(log_max_bf)),
        "log_def_bf": float(log_def_bf),
        "def_bf": float(safe_exp(log_def_bf)) if math.isfinite(log_def_bf) else float("nan"),
    }


@jasp.step(cache="auto")
def _ztest_curve_step(
    es: float,
    se: float,
    mu: float,
    sigma: float,
    alternative: str,
    is_log: bool,
    n_points: int = 241,
) -> dict[str, Any]:
    if sigma <= 0.0:
        raise ValueError("Prior standard deviation must be positive for prior/posterior plot.")

    var_tot = se * se + sigma * sigma
    post_sd = math.sqrt((se * se * sigma * sigma) / var_tot)
    post_mean = (mu * se * se + es * sigma * sigma) / var_tot

    if alternative == "greater":
        lo = 0.0
        hi = max(mu + 3.0 * sigma, post_mean + 3.5 * post_sd, 0.5)
        grid = np.linspace(lo, hi, int(n_points))
        z_pr = float(stats.norm.sf(0.0, loc=mu, scale=sigma))
        z_po = float(stats.norm.sf(0.0, loc=post_mean, scale=post_sd))
        median = float(stats.norm.ppf(stats.norm.cdf(0.0, post_mean, post_sd) + 0.5 * z_po, loc=post_mean, scale=post_sd))
        ci_lo = float(stats.norm.ppf(stats.norm.cdf(0.0, post_mean, post_sd) + 0.025 * z_po, loc=post_mean, scale=post_sd))
        ci_hi = float(stats.norm.ppf(stats.norm.cdf(0.0, post_mean, post_sd) + 0.975 * z_po, loc=post_mean, scale=post_sd))
    elif alternative == "less":
        lo = min(mu - 3.0 * sigma, post_mean - 3.5 * post_sd, -0.5)
        hi = 0.0
        grid = np.linspace(lo, hi, int(n_points))
        z_pr = float(stats.norm.cdf(0.0, loc=mu, scale=sigma))
        z_po = float(stats.norm.cdf(0.0, loc=post_mean, scale=post_sd))
        median = float(stats.norm.ppf(0.5 * z_po, loc=post_mean, scale=post_sd))
        ci_lo = float(stats.norm.ppf(0.025 * z_po, loc=post_mean, scale=post_sd))
        ci_hi = float(stats.norm.ppf(0.975 * z_po, loc=post_mean, scale=post_sd))
    else:
        lo = min(mu - 3.0 * sigma, post_mean - 3.5 * post_sd)
        hi = max(mu + 3.0 * sigma, post_mean + 3.5 * post_sd)
        grid = np.linspace(lo, hi, int(n_points))
        z_pr = 1.0
        z_po = 1.0
        median = float(post_mean)
        ci_lo = float(stats.norm.ppf(0.025, loc=post_mean, scale=post_sd))
        ci_hi = float(stats.norm.ppf(0.975, loc=post_mean, scale=post_sd))

    y_pr = stats.norm.pdf(grid, loc=mu, scale=sigma) / z_pr if z_pr > 0.0 else np.zeros_like(grid)
    y_po = stats.norm.pdf(grid, loc=post_mean, scale=post_sd) / z_po if z_po > 0.0 else np.zeros_like(grid)
    p0 = float(stats.norm.pdf(0.0, loc=mu, scale=sigma) / z_pr) if z_pr > 0.0 else float("nan")
    q0 = float(stats.norm.pdf(0.0, loc=post_mean, scale=post_sd) / z_po) if z_po > 0.0 else float("nan")

    if is_log:
        exp_grid = np.exp(np.clip(grid, -20.0, 20.0))
        y_pr = y_pr / exp_grid
        y_po = y_po / exp_grid
        return {
            "x": exp_grid.tolist(),
            "prior": y_pr.tolist(),
            "posterior": y_po.tolist(),
            "null_x": 1.0,
            "prior_at_null": p0,
            "posterior_at_null": q0,
            "median": float(safe_exp(median)),
            "ci_lower": float(safe_exp(ci_lo)),
            "ci_upper": float(safe_exp(ci_hi)),
        }

    return {
        "x": grid.tolist(),
        "prior": y_pr.tolist(),
        "posterior": y_po.tolist(),
        "null_x": 0.0,
        "prior_at_null": p0,
        "posterior_at_null": q0,
        "median": median,
        "ci_lower": ci_lo,
        "ci_upper": ci_hi,
    }


@jasp.step(cache="auto")
def _ztest_robustness_grid_step(
    es: float,
    se: float,
    alternative: str,
    mu_min: float,
    mu_max: float,
    sd_min: float,
    sd_max: float,
    bf_min: float,
    bf_max: float,
    n_grid: int = 40,
) -> dict[str, list[float]]:
    mu_vals = np.linspace(float(mu_min), float(mu_max), int(n_grid))
    sd_raw = np.linspace(float(sd_min), float(sd_max), int(n_grid))
    sd_vals = sd_raw[sd_raw > 0.001]
    if sd_vals.size == 0:
        sd_vals = np.array([max(float(sd_max), 0.01)])

    lo_log = math.log(max(bf_min, 1e-12))
    hi_log = math.log(max(bf_max, 1e-12))

    # Bin step sizes for contiguous mark_rect heatmap cells
    mu_step = float(mu_vals[1] - mu_vals[0]) if mu_vals.size > 1 else 0.1
    sd_step = float(sd_vals[1] - sd_vals[0]) if sd_vals.size > 1 else 0.1

    m_col: list[float] = []
    m2_col: list[float] = []
    s_col: list[float] = []
    s2_col: list[float] = []
    log10_bf_col: list[float] = []
    bf_col: list[float] = []

    for s_v in sd_vals.tolist():
        for m_v in mu_vals.tolist():
            lbf = ztest_log_bf10(es, se, m_v, s_v, alternative)
            lbf_c = min(max(lbf, lo_log), hi_log) if math.isfinite(lbf) else 0.0
            m_col.append(m_v - 0.5 * mu_step)
            m2_col.append(m_v + 0.5 * mu_step)
            s_col.append(s_v - 0.5 * sd_step)
            s2_col.append(s_v + 0.5 * sd_step)
            log10_bf_col.append(lbf_c / math.log(10.0))
            bf_col.append(safe_exp(lbf_c))

    return {
        "m1": m_col,
        "m2": m2_col,
        "s1": s_col,
        "s2": s2_col,
        "log10_bf10": log10_bf_col,
        "bf10": bf_col,
    }


def _plot_ztest_robustness(
    grid: dict[str, list[float]],
    *,
    is_log: bool,
    bf_min: float,
    bf_max: float,
) -> alt.Chart:
    df = pl.DataFrame(grid)
    dom_abs = max(abs(math.log10(max(bf_min, 1e-12))), abs(math.log10(max(bf_max, 1e-12))), 0.5)
    y_title = "exp(Prior mean)" if is_log else "Prior mean"
    return (
        alt.Chart(df)
        .mark_rect(clip=True)
        .encode(
            x=alt.X("s1:Q", title="Prior standard deviation"),
            x2="s2:Q",
            y=alt.Y("m1:Q", title=y_title),
            y2="m2:Q",
            color=alt.Color(
                "log10_bf10:Q",
                title="log₁₀(BF₁₀)",
                scale=alt.Scale(scheme="redblue", domain=[-dom_abs, 0.0, dom_abs]),
            ),
            tooltip=[
                alt.Tooltip("s1:Q", format=".3f", title="Prior SD"),
                alt.Tooltip("m1:Q", format=".3f", title=y_title),
                alt.Tooltip("bf10:Q", format=".3g", title="BF₁₀"),
            ],
        )
        .properties(width=480, height=340)
    )


@jasp.analysis(
    "SummaryStatsBayesianZTest",
    options_model=SummaryStatsBayesianZTestOptions,
)
def summary_stats_bayesian_z_test(opts: SummaryStatsBayesianZTestOptions) -> jasp.Report:
    """Bayesian Z-Test from effect size and SE / CI / (SD, N)."""
    report = jasp.Report()

    try:
        mu = parse_formula_allow_inf(opts.prior_mean, 0.0, "priorMean")
        sigma = parse_formula_allow_inf(opts.prior_sd, 1.0, "priorSd")
        raw_es = parse_formula_allow_inf(opts.data_es, 0.0, "dataEs")
        if opts.data_type == "esAndSe":
            es = raw_es
            se = parse_formula_allow_inf(opts.data_se, 1.0, "dataSe")
        elif opts.data_type == "esAndCi":
            lci = parse_formula_allow_inf(opts.data_l_ci, -1.96, "dataLCi")
            uci = parse_formula_allow_inf(opts.data_u_ci, 1.96, "dataUCi")
            es = raw_es
            se = (uci - lci) / (2.0 * float(stats.norm.ppf(0.975)))
        elif opts.data_type == "esAndCiLog":
            lci = parse_formula_allow_inf(opts.data_l_ci, math.exp(-1.96), "dataLCi")
            uci = parse_formula_allow_inf(opts.data_u_ci, math.exp(1.96), "dataUCi")
            if raw_es <= 0.0 or lci <= 0.0 or uci <= 0.0:
                report.callout("invalidLogInput", "Effect size and CI bounds must be positive for log scale.", level="warning")
                return report
            es = math.log(raw_es)
            se = (math.log(uci) - math.log(lci)) / (2.0 * float(stats.norm.ppf(0.975)))
        else:
            sd_v = parse_formula_allow_inf(opts.data_sd, 1.0, "dataSd")
            n_v = parse_formula_allow_inf(opts.data_n, 1.0, "dataN")
            if n_v <= 0.0:
                report.callout("invalidN", "Sample size N must be positive.", level="warning")
                return report
            es = raw_es
            se = sd_v / math.sqrt(n_v)
    except Exception as exc:
        report.callout("formulaError", f"Could not parse formula input: {exc}", level="warning")
        return report

    if se <= 0.0 or not (math.isfinite(es) and math.isfinite(se)):
        report.callout("invalidSE", "Standard error must be finite and positive.", level="warning")
        return report
    if sigma < 0.0 or not (math.isfinite(mu) and math.isfinite(sigma)):
        report.callout("invalidPrior", "Prior mean must be finite and prior SD must be non-negative.", level="warning")
        return report

    show_default = opts.default_bf and opts.default_bf_type != "select"
    default_sd: float | None = None
    if show_default:
        default_sd = float(opts.default_bf_sd) if opts.default_bf_type == "custom" else 2.0

    fit = _ztest_fit_step(es, se, mu, sigma, opts.alternative, default_sd)
    bf_title = bf_header(opts.bayes_factor_type, alternative="twoSided")

    cols = [
        jasp.TableColumn(key="es", label="Effect size", type="number"),
        jasp.TableColumn(key="se", label="Standard error", type="number"),
        jasp.TableColumn(key="bf", label=bf_title, type="number"),
        jasp.TableColumn(key="maxBf", label=f"Max {bf_title}", type="number"),
    ]
    row: dict[str, Any] = {
        "es": fit["es"],
        "se": fit["se"],
        "bf": recode_bf(fit["bf10"], opts.bayes_factor_type, log_bf10=fit["log_bf10"]),
        "maxBf": recode_bf(fit["max_bf"], opts.bayes_factor_type, log_bf10=fit["log_max_bf"]),
    }

    notes_raw: list[str | None] = []
    if show_default and default_sd is not None:
        cols.append(jasp.TableColumn(key="defBf", label=f"Default {bf_title}", type="number"))
        row["defBf"] = recode_bf(fit["def_bf"], opts.bayes_factor_type, log_bf10=fit["log_def_bf"])
        lbl = {
            "cohensD": "Cohen's d",
            "logOr": "log(OR)",
            "logHr": "log(HR)",
            "custom": "custom",
        }[opts.default_bf_type]
        notes_raw.append(
            f"The default Bayes factor is based on unit information prior corresponding to a {lbl} effect size, a normal distribution with mean = 0 and sd = {default_sd}."
        )
    notes_raw.append(f"{CITATIONS['BartosEtAl2022']} {CITATIONS['Dienes2014']} {CITATIONS['SpiegelhalterEtAl2004']}")

    report.table(
        "summaryTable",
        "Model Summary",
        columns=cols,
        rows=[row],
        footnotes=make_footnotes(notes_raw),
    )

    if opts.prior_posterior_plot:
        if sigma <= 0.0:
            report.callout(
                "priorPosteriorPlotError",
                "Prior standard deviation must be positive for the prior and posterior plot.",
                level="warning",
            )
        else:
            curve = _ztest_curve_step(
                es,
                se,
                mu,
                sigma,
                opts.alternative,
                opts.data_type == "esAndCiLog",
            )
            chart = plot_prior_posterior_curve(
                curve["x"],
                curve["prior"],
                curve["posterior"],
                bf10=fit["bf10"],
                log_bf10=fit["log_bf10"],
                null_x=float(curve["null_x"]),
                prior_at_null=float(curve["prior_at_null"]),
                posterior_at_null=float(curve["posterior_at_null"]),
                median=float(curve["median"]),
                ci_lower=float(curve["ci_lower"]),
                ci_upper=float(curve["ci_upper"]),
                ci_level=0.95,
                parameter_label="exp(Effect size)" if opts.data_type == "esAndCiLog" else "Effect size",
                hypothesis=norm_alt(opts.alternative),
                bf_type=bf_plot_mode(opts.bayes_factor_type),
                show_info=opts.prior_posterior_plot_additional_info,
            )
            report.plot("priorPosteriorPlot", "Prior and Posterior", chart)

    if opts.bf_robustness_plot:
        if opts.bf_robustness_plot_prior_contour:
            try:
                breaks = parse_formula_list(opts.bf_robustness_plot_prior_contour_values)
            except Exception as exc:
                report.callout("contourParseError", str(exc), level="warning")
                return report
            if any(b <= 0.0 for b in breaks):
                report.callout("contourPositive", "Bayes factor contours breaks must be positive.", level="warning")
                return report
            if any(b2 <= b1 for b1, b2 in zip(breaks, breaks[1:])):
                report.callout("contourIncreasing", "Bayes factor contours breaks must be increasing.", level="warning")
                return report
        else:
            breaks = [1 / 100, 1 / 30, 1 / 10, 1 / 3, 1, 3, 10, 30, 100]

        bf_lo, bf_hi = breaks[0] * 0.95, breaks[-1] * 1.05
        mu_min = min(opts.bf_robustness_plot_prior_mean_min, opts.bf_robustness_plot_prior_mean_max)
        mu_max = max(opts.bf_robustness_plot_prior_mean_min, opts.bf_robustness_plot_prior_mean_max)
        sd_min = min(opts.bf_robustness_plot_prior_sd_min, opts.bf_robustness_plot_prior_sd_max)
        sd_max = max(opts.bf_robustness_plot_prior_sd_min, opts.bf_robustness_plot_prior_sd_max)
        grid = _ztest_robustness_grid_step(
            es, se, opts.alternative, mu_min, mu_max, sd_min, sd_max, bf_lo, bf_hi
        )
        report.plot(
            "robustnessPlot",
            "Bayes Factor Robustness Plot",
            _plot_ztest_robustness(
                grid,
                is_log=(opts.data_type == "esAndCiLog"),
                bf_min=bf_lo,
                bf_max=bf_hi,
            ),
        )

    return report
