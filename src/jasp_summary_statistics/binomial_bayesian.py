"""Bayesian Binomial Test from summary statistics (`SummaryStatsBinomialTestBayesian`)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import stats

import jasp
import jasp_graphs as jg

from ._common import (
    CITATIONS,
    AlternativeQML,
    bf_header,
    import_jaspbayes,
    make_footnotes,
    norm_alt,
    parse_formula,
    plot_prior_posterior_curve,
    raw_formula_str,
    recode_bf,
    unwrap_qml,
)


class SummaryStatsBinomialOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    successes: int = Field(default=0, ge=0)
    failures: int = Field(default=0, ge=0)
    test_value: Any = Field(default="0.5", alias="testValue")
    alternative: AlternativeQML = "twoSided"
    prior_posterior_plot: bool = Field(default=False, alias="priorPosteriorPlot")
    prior_posterior_plot_additional_info: bool = Field(
        default=True, alias="priorPosteriorPlotAdditionalInfo"
    )
    bayes_factor_type: jg.BFType = Field(default="BF10", alias="bayesFactorType")
    beta_prior_a: float = Field(default=1.0, alias="betaPriorA", gt=0.0, le=10000.0)
    beta_prior_b: float = Field(default=1.0, alias="betaPriorB", gt=0.0, le=10000.0)

    @model_validator(mode="before")
    @classmethod
    def _unwrap(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        return {k: unwrap_qml(v) for k, v in data.items()}


def _truncated_beta_stats(
    a: float, b: float, theta0: float, alternative: str
) -> tuple[float, float, float]:
    """Exact median and equal-tailed 95% credible interval for (optionally truncated) Beta(a, b)."""
    if alternative == "greater":
        lo_cdf = float(stats.beta.cdf(theta0, a, b))
        hi_cdf = 1.0
    elif alternative == "less":
        lo_cdf = 0.0
        hi_cdf = float(stats.beta.cdf(theta0, a, b))
    else:
        lo_cdf = 0.0
        hi_cdf = 1.0

    mass = hi_cdf - lo_cdf
    if not math.isfinite(mass) or mass <= 0.0:
        return (float("nan"), float("nan"), float("nan"))

    def q(p: float) -> float:
        return float(stats.beta.ppf(lo_cdf + p * mass, a, b))

    return (q(0.5), q(0.025), q(0.975))


@jasp.step(cache="auto")
def _binomial_bf_step(
    successes: int,
    failures: int,
    theta0: float,
    prior_a: float,
    prior_b: float,
    alternative: str,
) -> dict[str, Any]:
    jb = import_jaspbayes("Summary Statistics Bayesian Binomial Test")
    n = int(successes) + int(failures)
    alt_rs = norm_alt(alternative)
    res = jb.binomial_bf(
        int(successes),
        n,
        theta0=float(theta0),
        prior_a=float(prior_a),
        prior_b=float(prior_b),
        alternative=alt_rs,
        ci_level=0.95,
    )
    scipy_alt = {"twoSided": "two-sided", "greater": "greater", "less": "less"}[alternative]
    try:
        p_val = float(stats.binomtest(int(successes), n, p=float(theta0), alternative=scipy_alt).pvalue)
    except Exception:
        p_val = float("nan")
    return {
        "successes": int(successes),
        "failures": int(failures),
        "trials": n,
        "proportion": float(successes) / float(n),
        "theta0": float(theta0),
        "bf10": float(res["bf10"]),
        "bf01": float(res["bf01"]),
        "log_bf10": float(res["log_bf10"]),
        "p_value": p_val,
    }


@jasp.step(cache="auto")
def _binomial_curves_step(
    successes: int,
    failures: int,
    theta0: float,
    prior_a: float,
    prior_b: float,
    alternative: str,
    n_points: int = 401,
) -> dict[str, Any]:
    post_a = float(prior_a) + float(successes)
    post_b = float(prior_b) + float(failures)
    median, ci_lo, ci_hi = _truncated_beta_stats(post_a, post_b, float(theta0), alternative)

    if alternative == "greater":
        grid = np.linspace(max(float(theta0), 0.0), 1.0, int(n_points))
        z_pr = float(1.0 - stats.beta.cdf(theta0, prior_a, prior_b))
        z_po = float(1.0 - stats.beta.cdf(theta0, post_a, post_b))
    elif alternative == "less":
        grid = np.linspace(0.0, min(float(theta0), 1.0), int(n_points))
        z_pr = float(stats.beta.cdf(theta0, prior_a, prior_b))
        z_po = float(stats.beta.cdf(theta0, post_a, post_b))
    else:
        grid = np.linspace(0.0, 1.0, int(n_points))
        z_pr = 1.0
        z_po = 1.0

    # Clip interior slightly away from exact endpoints when shape < 1 to avoid infinite endpoint density spikes
    eval_grid = np.clip(grid, 1e-6, 1.0 - 1e-6)
    pr_d = (stats.beta.pdf(eval_grid, prior_a, prior_b) / z_pr) if z_pr > 0.0 else np.full_like(grid, np.nan)
    po_d = (stats.beta.pdf(eval_grid, post_a, post_b) / z_po) if z_po > 0.0 else np.full_like(grid, np.nan)

    p0 = float(stats.beta.pdf(theta0, prior_a, prior_b) / z_pr) if z_pr > 0.0 else float("nan")
    q0 = float(stats.beta.pdf(theta0, post_a, post_b) / z_po) if z_po > 0.0 else float("nan")
    return {
        "x": grid.tolist(),
        "prior_density": pr_d.tolist(),
        "posterior_density": po_d.tolist(),
        "prior_at_null": p0,
        "posterior_at_null": q0,
        "median": float(median),
        "ci_lower": float(ci_lo),
        "ci_upper": float(ci_hi),
    }


@jasp.analysis(
    "SummaryStatsBinomialTestBayesian",
    options_model=SummaryStatsBinomialOptions,
)
def summary_stats_binomial_test_bayesian(opts: SummaryStatsBinomialOptions) -> jasp.Report:
    """Bayesian Binomial Test from successes/failures counts."""
    report = jasp.Report()

    try:
        theta0 = parse_formula(opts.test_value, 0.5, "testValue")
    except Exception as exc:
        report.callout("invalidTestValue", f"Invalid test value expression: {exc}", level="warning")
        return report

    if not (0.0 <= theta0 <= 1.0):
        report.callout("testValueRange", "Test value must be between 0 and 1.", level="warning")
        return report
    if theta0 == 1.0 and opts.alternative == "greater":
        report.callout(
            "invalidHypGreater",
            "Cannot test the hypothesis that the test value is greater than 1.",
            level="warning",
        )
        return report
    if theta0 == 0.0 and opts.alternative == "less":
        report.callout(
            "invalidHypLess",
            "Cannot test the hypothesis that the test value is less than 0.",
            level="warning",
        )
        return report

    bf_title = bf_header(opts.bayes_factor_type, alternative=opts.alternative)
    cols = [
        jasp.TableColumn(key="successes", label="Successes", type="int"),
        jasp.TableColumn(key="failures", label="Failures", type="int"),
        jasp.TableColumn(key="proportion", label="Proportion", type="number"),
        jasp.TableColumn(key="theta0", label="Test value", type="number"),
        jasp.TableColumn(key="BF", label=bf_title, type="number"),
        jasp.TableColumn(key="pValue", label="p", type="pvalue"),
    ]

    if opts.successes + opts.failures == 0:
        report.table("bayesianBinomialTable", "Bayesian Binomial Test", columns=cols, rows=[])
        return report

    res = _binomial_bf_step(
        opts.successes,
        opts.failures,
        theta0,
        opts.beta_prior_a,
        opts.beta_prior_b,
        opts.alternative,
    )
    bf_disp = recode_bf(res["bf10"], opts.bayes_factor_type, log_bf10=res["log_bf10"])

    raw_tv = raw_formula_str(opts.test_value, theta0)
    if opts.alternative == "twoSided":
        alt_note = f"Proportions tested against value: {raw_tv}."
    elif opts.alternative == "greater":
        alt_note = f"For all tests, the alternative hypothesis specifies that the proportion is greater than {raw_tv}."
    else:
        alt_note = f"For all tests, the alternative hypothesis specifies that the proportion is less than {raw_tv}."

    notes = make_footnotes(
        [
            alt_note,
            f"{CITATIONS['Jeffreys1961']} {CITATIONS['OHaganForster2004']} {CITATIONS['Haldane1932']}",
        ]
    )
    report.table(
        "bayesianBinomialTable",
        "Bayesian Binomial Test",
        columns=cols,
        rows=[
            {
                "successes": res["successes"],
                "failures": res["failures"],
                "proportion": res["proportion"],
                "theta0": res["theta0"],
                "BF": bf_disp,
                "pValue": res["p_value"],
            }
        ],
        footnotes=notes,
    )

    if opts.prior_posterior_plot:
        curves = _binomial_curves_step(
            opts.successes,
            opts.failures,
            theta0,
            opts.beta_prior_a,
            opts.beta_prior_b,
            opts.alternative,
        )
        ci_lo = curves["ci_lower"]
        ci_hi = curves["ci_upper"]
        if not (math.isfinite(ci_lo) and math.isfinite(ci_hi)) or abs(ci_hi - ci_lo) <= 1e-12:
            report.callout(
                "priorPosteriorPlotError",
                "Plotting not possible: Posterior too peaked!",
                level="warning",
            )
            return report

        pr_arr = np.asarray(curves["prior_density"], dtype=np.float64)
        po_arr = np.asarray(curves["posterior_density"], dtype=np.float64)
        p0 = float(curves["prior_at_null"])
        q0 = float(curves["posterior_at_null"])
        if not (np.all(np.isfinite(pr_arr)) and np.all(np.isfinite(po_arr))):
            report.callout(
                "priorPosteriorPlotError",
                "Plotting not possible: Cannot evaluate prior or posterior density!",
                level="warning",
            )
            return report

        if not (math.isfinite(p0) and math.isfinite(q0)):
            p0_use: float | None = None
            q0_use: float | None = None
        else:
            p0_use = p0
            q0_use = q0

        chart = plot_prior_posterior_curve(
            curves["x"],
            pr_arr,
            po_arr,
            bf10=res["bf10"],
            log_bf10=res["log_bf10"],
            null_x=float(theta0),
            prior_at_null=p0_use,
            posterior_at_null=q0_use,
            median=curves["median"],
            ci_lower=ci_lo,
            ci_upper=ci_hi,
            ci_level=0.95,
            parameter_label="Population proportion θ",
            hypothesis=norm_alt(opts.alternative),
            bf_type=opts.bayes_factor_type,
            show_info=opts.prior_posterior_plot_additional_info,
        )
        report.plot("priorPosteriorPlot", "Prior and Posterior", chart)

    return report
