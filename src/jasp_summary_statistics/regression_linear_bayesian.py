"""Bayesian Linear Regression from R² summary statistics (`SummaryStatsRegressionLinearBayesian`)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import integrate

import jasp
import jasp_bayes as jbayes
import jasp_graphs as jg

from ._common import (
    CITATIONS,
    bf_header,
    bf_plot_mode,
    make_footnotes,
    recode_bf,
    safe_exp,
    unwrap_qml,
)


class SummaryStatsRegressionOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    sample_size: int = Field(default=3, alias="sampleSize", ge=3)
    null_number_of_covariates: int = Field(default=0, alias="nullNumberOfCovariates", ge=0)
    null_unadjusted_r_squared: float = Field(
        default=0.0, alias="nullUnadjustedRSquared", ge=0.0, lt=1.0
    )
    alternative_number_of_covariates: int = Field(
        default=1, alias="alternativeNumberOfCovariates", ge=1
    )
    alternative_unadjusted_r_squared: float = Field(
        default=0.0, alias="alternativeUnadjustedRSquared", ge=0.0, lt=1.0
    )
    bayes_factor_type: jg.BFType = Field(default="BF10", alias="bayesFactorType")
    bf_robustness_plot: bool = Field(default=False, alias="bfRobustnessPlot")
    bf_robustness_plot_additional_info: bool = Field(
        default=True, alias="bfRobustnessPlotAdditionalInfo"
    )
    prior_r_scale: float = Field(default=0.354, alias="priorRScale", gt=0.0, le=2.0)

    @model_validator(mode="before")
    @classmethod
    def _unwrap(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        return {k: unwrap_qml(v) for k, v in data.items()}


def linear_reg_r2_log_bf10(n: int, p: int, r2: float, rscale: float) -> tuple[float, float]:
    """Exact Liang et al. (2008) / Rouder & Morey (2012) JZS regression log(BF₁₀) from (N, p, R², r).

    Matches `BayesFactor::linearReg.R2stat` via Laplace-shifted 1D quadrature in `u = log(g)`.
    Returns `(log_bf10, rel_error)`.
    """
    if p < 1:
        raise ValueError("Number of predictors must be > 0.")
    if p >= n - 1:
        raise ValueError("Number of predictors must be less than N - 1.")
    if not (0.0 <= r2 < 1.0):
        raise ValueError("R² must satisfy 0 <= R² < 1.")
    if rscale <= 0.0:
        raise ValueError("r scale must be positive.")

    rscale2 = float(rscale) * float(rscale)
    shape = 0.5
    scale = rscale2 * float(n) / 2.0
    log1mr2 = math.log1p(-float(r2))
    log_scale_const = shape * math.log(scale) - math.lgamma(shape)

    def log_f(u: float) -> float:
        if u < -700.0:
            return float("-inf")
        a = 0.5 * (
            (n - p - 1.0) * float(np.logaddexp(0.0, u))
            - (n - 1.0) * float(np.logaddexp(0.0, u + log1mr2))
        )
        log_ig = log_scale_const - (shape + 1.0) * u - scale * math.exp(-u)
        return a + log_ig + u

    # Exact cubic mode equation from BayesFactor::linearReg.R2stat
    g3 = -(1.0 - r2) * (p + 3.0)
    g2 = float(n - p - 4) - 2.0 * (1.0 - r2)
    g1 = float(n) * (2.0 - r2) - 3.0
    g0 = float(n)
    roots = np.roots([g3, g2, g1, g0])
    modeg = float(np.real(roots[int(np.argmin(np.imag(roots) ** 2))]))
    if not math.isfinite(modeg) or modeg <= 0.0:
        modeg = float(n) / 20.0

    shift = math.log(modeg)
    log_c = log_f(shift)

    def integrand(t: float) -> float:
        lf = log_f(t + shift) - log_c
        return math.exp(lf) if lf > -745.0 else 0.0

    val, abs_err = integrate.quad(
        integrand, -np.inf, np.inf, epsabs=1e-10, epsrel=1e-8, limit=200
    )
    if val <= 0.0 or not math.isfinite(val):
        return (float("nan"), float("nan"))
    return (math.log(val) + log_c, abs_err / val)


@jasp.step(cache="auto")
def _lm_r2_fit_step(n: int, p: int, r2: float, rscale: float) -> dict[str, float]:
    log_bf10, rel_err = linear_reg_r2_log_bf10(int(n), int(p), float(r2), float(rscale))
    return {
        "log_bf10": float(log_bf10),
        "bf10": float(safe_exp(log_bf10)),
        "error_pct": float(rel_err) * 100.0 if math.isfinite(rel_err) else float("nan"),
    }


@jasp.step(cache="auto")
def _lm_r2_robustness_step(
    n: int,
    p_alt: int,
    r2_alt: float,
    p_null: int,
    r2_null: float,
    compare_null: bool,
    user_rscale: float,
) -> dict[str, list[float]]:
    hi = 2.0 if user_rscale > 1.5 else 1.5
    n_pts = 535 if user_rscale > 1.5 else 400
    grid = jbayes.make_prior_width_grid(
        low=0.0005,
        high=hi,
        n_points=n_pts,
        include_points=(float(user_rscale), math.sqrt(0.5), 1.0, math.sqrt(2.0)),
    )

    def _eval_r(r: float) -> tuple[float, float]:
        lbf1, _ = linear_reg_r2_log_bf10(n, p_alt, r2_alt, r)
        if compare_null:
            lbf0, _ = linear_reg_r2_log_bf10(n, p_null, r2_null, r)
            lbf = lbf1 - lbf0
        else:
            lbf = lbf1
        return (safe_exp(lbf), lbf)

    rob = jbayes.run_robustness_bf(grid, _eval_r, check_every=16)
    return {"rscale": rob.scales, "bf10": rob.bf10, "log_bf10": rob.log_bf10}


@jasp.analysis(
    "SummaryStatsRegressionLinearBayesian",
    options_model=SummaryStatsRegressionOptions,
)
def summary_stats_regression_linear_bayesian(opts: SummaryStatsRegressionOptions) -> jasp.Report:
    """Bayesian Linear Regression (and model comparison) from R² summary statistics."""
    report = jasp.Report()

    n = opts.sample_size
    p1 = opts.alternative_number_of_covariates
    r2_1 = opts.alternative_unadjusted_r_squared
    p0 = opts.null_number_of_covariates
    r2_0 = opts.null_unadjusted_r_squared
    rscale = opts.prior_r_scale

    if p1 != 0 and (n - p1) < 2:
        report.callout("altCovariatesError", "Number of Covariates must be less than N-1 (sample size minus 1)", level="warning")
        return report
    if p0 != 0 and (n - p0) < 2:
        report.callout("nullCovariatesError", "Number of Covariates must be less than N-1 (sample size minus 1)", level="warning")
        return report
    if p1 > p0 and r2_1 < r2_0:
        report.callout(
            "r2OrderError",
            "Input: When number of covariates for Alternative hypothesis is greater than that of Null hypothesis, the R² has to be higher under Alternative than under Null hypothesis",
            level="warning",
        )
        return report

    compare_null = not (p0 == 0 and r2_0 == 0.0)
    h1 = _lm_r2_fit_step(n, p1, r2_1, rscale)

    bf_title = bf_header(opts.bayes_factor_type, alternative="twoSided")
    notes = make_footnotes(
        [
            f"r scale used is: {rscale}.",
            f"{CITATIONS['LiangEtAl2008']} {CITATIONS['RouderMorey2012']}",
        ]
    )

    if compare_null:
        if p0 < 1:
            report.callout("nullModelError", "Null model with non-zero R² must have at least 1 covariate.", level="warning")
            return report
        h0 = _lm_r2_fit_step(n, p0, r2_0, rscale)
        log_bf10 = h1["log_bf10"] - h0["log_bf10"]
        bf10 = safe_exp(log_bf10)
        bf_h1 = recode_bf(bf10, opts.bayes_factor_type, log_bf10=log_bf10)
        bf_h0 = recode_bf(safe_exp(-log_bf10), opts.bayes_factor_type, log_bf10=-log_bf10)
        col_bf_label = bf_title if opts.bayes_factor_type == "LogBF10" else "BF"
        cols = [
            jasp.TableColumn(key="sampleSize", label=f"n = {n}", type="string"),
            jasp.TableColumn(key="nCovariates", label="Number of covariates", type="int"),
            jasp.TableColumn(key="R2", label="R²", type="number"),
            jasp.TableColumn(key="BF", label=col_bf_label, type="number"),
            jasp.TableColumn(key="error", label="error %", type="number"),
        ]
        rows = [
            {
                "sampleSize": "Null model",
                "nCovariates": p0,
                "R2": r2_0,
                "BF": bf_h0,
                "error": h0["error_pct"],
            },
            {
                "sampleSize": "Alternative model",
                "nCovariates": p1,
                "R2": r2_1,
                "BF": bf_h1,
                "error": h1["error_pct"],
            },
        ]
        report.table("regressionTable", "Model Comparison", columns=cols, rows=rows, footnotes=notes)
    else:
        log_bf10 = h1["log_bf10"]
        bf10 = h1["bf10"]
        cols = [
            jasp.TableColumn(key="sampleSize", label="n", type="int"),
            jasp.TableColumn(key="nCovariates", label="Number of covariates", type="int"),
            jasp.TableColumn(key="R2", label="R²", type="number"),
            jasp.TableColumn(key="BF", label=bf_title, type="number"),
            jasp.TableColumn(key="error", label="error %", type="number"),
        ]
        rows = [
            {
                "sampleSize": n,
                "nCovariates": p1,
                "R2": r2_1,
                "BF": recode_bf(bf10, opts.bayes_factor_type, log_bf10=log_bf10),
                "error": h1["error_pct"],
            }
        ]
        report.table(
            "regressionTable",
            "Bayesian Linear Regression",
            columns=cols,
            rows=rows,
            footnotes=notes,
        )

    if opts.bf_robustness_plot:
        rob = _lm_r2_robustness_step(n, p1, r2_1, p0, r2_0, compare_null, rscale)
        chart = jg.bf_robustness(
            rob["rscale"],
            rob["bf10"],
            log_bf10=rob["log_bf10"],
            user_rscale=float(rscale),
            user_bf10=bf10,
            user_log_bf10=log_bf10,
            hypothesis="two-sided",
            bf_type=bf_plot_mode(opts.bayes_factor_type),
            show_max_bf=opts.bf_robustness_plot_additional_info,
            show_pizza=opts.bf_robustness_plot_additional_info,
        )
        report.plot("bfRobustnessPlot", "Robustness Plot", chart)

    return report
