"""Bayesian T-Tests from summary statistics (Independent, Paired, One-Sample)."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

import jasp
import jasp_bayes as jbayes
import jasp_graphs as jg

from ._common import (
    CITATIONS,
    AlternativeQML,
    bf_header,
    bf_plot_mode,
    import_jaspbayes,
    make_footnotes,
    norm_alt,
    p_value_from_t,
    plot_prior_posterior_curve,
    recode_bf,
    unwrap_qml,
)


class _SubjectivePriorsMixin(BaseModel):
    """All option fields bound by `JASP.Controls/SubjectivePriors.qml` and `BayesFactorType.qml`."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    alternative: AlternativeQML = "twoSided"
    bayes_factor_type: jg.BFType = Field(default="BF10", alias="bayesFactorType")

    prior_posterior_plot: bool = Field(default=False, alias="priorPosteriorPlot")
    prior_posterior_plot_additional_info: bool = Field(
        default=True, alias="priorPosteriorPlotAdditionalInfo"
    )
    bf_robustness_plot: bool = Field(default=False, alias="bfRobustnessPlot")
    bf_robustness_plot_additional_info: bool = Field(
        default=True, alias="bfRobustnessPlotAdditionalInfo"
    )

    effect_size: str = Field(default="standardized", alias="effectSize")
    effect_size_standardized: Literal["default", "informative"] = Field(
        default="default", alias="effectSizeStandardized"
    )
    default_standardized_effect_size: str = Field(
        default="cauchy", alias="defaultStandardizedEffectSize"
    )
    prior_width: float = Field(default=0.707, alias="priorWidth", gt=0.0, le=2.0)

    informative_standardized_effect_size: Literal["cauchy", "normal", "t"] = Field(
        default="cauchy", alias="informativeStandardizedEffectSize"
    )
    informative_cauchy_location: float = Field(default=0.0, alias="informativeCauchyLocation")
    informative_cauchy_scale: float = Field(
        default=0.707, alias="informativeCauchyScale", gt=0.0, le=2.0
    )
    informative_normal_mean: float = Field(default=0.0, alias="informativeNormalMean")
    informative_normal_std: float = Field(
        default=0.707, alias="informativeNormalStd", gt=0.0, le=2.0
    )
    informative_t_location: float = Field(default=0.0, alias="informativeTLocation")
    informative_t_scale: float = Field(
        default=0.707, alias="informativeTScale", gt=0.0, le=2.0
    )
    informative_t_df: float = Field(default=1.0, alias="informativeTDf", ge=1.0, le=100.0)

    dienes_effect_size: str = Field(default="uniform", alias="dienesEffectSize")
    uniform_dienes_lower_bound: float = Field(default=0.707, alias="uniformDienesLowerBound")
    uniform_dienes_upper_bound: float = Field(default=0.707, alias="uniformDienesUpperBound")
    half_normal_dienes_std: float = Field(default=0.707, alias="halfNormalDienesStd")
    normal_dienes_mean: float = Field(default=0.707, alias="normalDienesMean")
    normal_dienes_std: float = Field(default=0.707, alias="normalDienesStd")

    @model_validator(mode="before")
    @classmethod
    def _unwrap(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        return {k: unwrap_qml(v) for k, v in data.items()}


class SummaryStatsTTestIndependentOptions(_SubjectivePriorsMixin):
    input_type: Literal["tAndN", "cohensD", "meansAndSDs"] = Field(
        default="tAndN", alias="inputType"
    )
    t_statistic: float = Field(default=0.0, alias="tStatistic")
    cohens_d: float = Field(default=0.0, alias="cohensD")
    mean1: float = 0.0
    sd1: float = 1.0
    mean2: float = 0.0
    sd2: float = 1.0
    sample_size_group_one: int = Field(default=0, alias="sampleSizeGroupOne", ge=0)
    sample_size_group_two: int = Field(default=0, alias="sampleSizeGroupTwo", ge=0)


class SummaryStatsTTestPairedOptions(_SubjectivePriorsMixin):
    input_type: Literal["tAndN", "cohensD", "meanDiffAndSD"] = Field(
        default="tAndN", alias="inputType"
    )
    t_statistic: float = Field(default=0.0, alias="tStatistic")
    cohens_d: float = Field(default=0.0, alias="cohensD")
    mean_difference: float = Field(default=0.0, alias="meanDifference")
    sd_difference: float = Field(default=1.0, alias="sdDifference")
    sample_size: int = Field(default=0, alias="sampleSize", ge=0)


class SummaryStatsTTestOneSampleOptions(_SubjectivePriorsMixin):
    input_type: Literal["tAndN", "cohensD", "meanAndSD"] = Field(
        default="tAndN", alias="inputType"
    )
    t_statistic: float = Field(default=0.0, alias="tStatistic")
    cohens_d: float = Field(default=0.0, alias="cohensD")
    mean: float = 0.0
    sd: float = 1.0
    test_value: float = Field(default=0.0, alias="testValue")
    sample_size: int = Field(default=0, alias="sampleSize", ge=0)


def _prior_params(opts: _SubjectivePriorsMixin) -> tuple[str, float, float, float]:
    if opts.effect_size_standardized == "default":
        return ("default", 0.0, float(opts.prior_width), 1.0)
    kind = opts.informative_standardized_effect_size
    if kind == "cauchy":
        return (
            "cauchy",
            float(opts.informative_cauchy_location),
            float(opts.informative_cauchy_scale),
            1.0,
        )
    if kind == "normal":
        return (
            "normal",
            float(opts.informative_normal_mean),
            float(opts.informative_normal_std),
            1.0,
        )
    return (
        "t",
        float(opts.informative_t_location),
        float(opts.informative_t_scale),
        float(opts.informative_t_df),
    )


@jasp.step(cache="auto")
def _ttest_bf_step(
    t_stat: float,
    n1: int,
    n2: int | None,
    prior_type: str,
    location: float,
    scale: float,
    df: float,
    alternative: str,
) -> dict[str, Any]:
    jb = import_jaspbayes("Summary Statistics Bayesian T-Test")
    alt_rs = norm_alt(alternative)
    if prior_type == "default":
        res = jb.ttest_bf_from_stat(float(t_stat), int(n1), n2, rscale=float(scale), alternative=alt_rs)
    else:
        res = jb.informed_ttest_bf(
            float(t_stat),
            int(n1),
            n2,
            prior_type=prior_type,
            location=float(location),
            scale=float(scale),
            df=float(df),
            alternative=alt_rs,
        )
    rel_err = res.get("rel_error")
    err_pct = (
        float(rel_err) * 100.0
        if (rel_err is not None and math.isfinite(float(rel_err)) and prior_type != "normal")
        else float("nan")
    )
    pvals = p_value_from_t(float(t_stat), float(n1 + (n2 or 0) - (2 if n2 else 1)))
    return {
        "t": float(t_stat),
        "n1": int(n1),
        "n2": int(n2) if n2 is not None else None,
        "bf10": float(res["bf10"]),
        "bf01": float(res["bf01"]),
        "log_bf10": float(res["log_bf10"]),
        "error_pct": err_pct,
        "p_value": float(pvals[alternative]),
    }


@jasp.step(cache="auto")
def _ttest_posterior_step(
    t_stat: float,
    n1: int,
    n2: int | None,
    prior_type: str,
    location: float,
    scale: float,
    df: float,
    alternative: str,
    ci_level: float = 0.95,
    n_points: int = 400,
) -> dict[str, Any]:
    jb = import_jaspbayes("Summary Statistics Bayesian T-Test")
    alt_rs = norm_alt(alternative)
    if prior_type == "default":
        res = jb.ttest_posterior_summary(
            float(t_stat),
            int(n1),
            n2,
            rscale=float(scale),
            alternative=alt_rs,
            ci_level=float(ci_level),
            n_points=int(n_points),
        )
    else:
        res = jb.informed_posterior_summary(
            float(t_stat),
            int(n1),
            n2,
            prior_type=prior_type,
            location=float(location),
            scale=float(scale),
            df=float(df),
            alternative=alt_rs,
            ci_level=float(ci_level),
            n_points=int(n_points),
        )
    return {
        "x": [float(v) for v in res["x"]],
        "prior_density": [float(v) for v in res["prior_density"]],
        "posterior_density": [float(v) for v in res["posterior_density"]],
        "prior_at_zero": float(res["prior_at_zero"]),
        "posterior_at_zero": float(res["posterior_at_zero"]),
        "median": float(res["median"]),
        "ci_lower": float(res["ci_lower"]),
        "ci_upper": float(res["ci_upper"]),
        "ci_level": float(res["ci_level"]),
    }


@jasp.step(cache="auto")
def _ttest_robustness_step(
    t_stat: float,
    n1: int,
    n2: int | None,
    user_rscale: float,
    alternative: str,
) -> dict[str, list[float]]:
    jb = import_jaspbayes("Summary Statistics Bayesian T-Test")
    hi = 2.0 if user_rscale > 1.5 else 1.5
    n_pts = 535 if user_rscale > 1.5 else 400
    grid = jbayes.make_prior_width_grid(
        low=0.0005,
        high=hi,
        n_points=n_pts,
        include_points=(float(user_rscale), math.sqrt(0.5), 1.0, math.sqrt(2.0)),
    )
    res = jb.robustness_curve(
        float(t_stat),
        int(n1),
        n2,
        r_values=grid.tolist(),
        alternative=norm_alt(alternative),
    )
    return {
        "rscale": [float(v) for v in res["rscales"]],
        "bf10": [float(v) for v in res["bf10"]],
        "log_bf10": [float(v) for v in res["log_bf10"]],
    }


def _emit_ttest_report(
    *,
    kind: Literal["independent", "paired", "oneSample"],
    t_stat: float | None,
    n1: int,
    n2: int | None,
    opts: _SubjectivePriorsMixin,
    validation_error: str | None = None,
) -> jasp.Report:
    report = jasp.Report()

    table_title = {
        "independent": "Bayesian Independent Samples T-Test",
        "paired": "Bayesian Paired Samples T-Test",
        "oneSample": "Bayesian One Sample T-Test",
    }[kind]
    bf_title = bf_header(opts.bayes_factor_type, alternative=opts.alternative)

    if kind == "independent":
        cols = [
            jasp.TableColumn(key="t", label="t", type="number"),
            jasp.TableColumn(key="n1", label="n₁", type="int"),
            jasp.TableColumn(key="n2", label="n₂", type="int"),
            jasp.TableColumn(key="BF", label=bf_title, type="number"),
            jasp.TableColumn(key="error", label="error %", type="number"),
            jasp.TableColumn(key="pValue", label="p", type="pvalue"),
        ]
    else:
        cols = [
            jasp.TableColumn(key="t", label="t", type="number"),
            jasp.TableColumn(key="n1", label="n", type="int"),
            jasp.TableColumn(key="BF", label=bf_title, type="number"),
            jasp.TableColumn(key="error", label="error %", type="number"),
            jasp.TableColumn(key="pValue", label="p", type="pvalue"),
        ]

    if validation_error:
        report.callout("inputError", validation_error, level="warning")
        report.table("ttestTable", table_title, columns=cols, rows=[])
        return report

    if kind == "independent":
        ready = t_stat is not None and n1 >= 2 and n2 is not None and n2 >= 2
    else:
        ready = t_stat is not None and n1 >= 2

    if not ready:
        if (n1 == 1) or (kind == "independent" and n2 == 1):
            report.callout("notEnoughObs", "Not enough observations.", level="warning")
        report.table("ttestTable", table_title, columns=cols, rows=[])
        return report

    assert t_stat is not None
    prior_type, loc, scale, df_prior = _prior_params(opts)
    res = _ttest_bf_step(t_stat, n1, n2, prior_type, loc, scale, df_prior, opts.alternative)

    bf_disp = recode_bf(res["bf10"], opts.bayes_factor_type, log_bf10=res["log_bf10"])
    row: dict[str, Any] = {
        "t": res["t"],
        "n1": res["n1"],
        "BF": bf_disp,
        "error": res["error_pct"],
        "pValue": res["p_value"],
    }
    if kind == "independent":
        row["n2"] = res["n2"]

    alt_note: str | None = None
    if opts.alternative == "greater":
        alt_note = {
            "independent": "For all tests, the alternative hypothesis specifies that group 1 is greater than group 2.",
            "paired": "For all tests, the alternative hypothesis specifies that measure 1 is greater than measure 2.",
            "oneSample": "For all tests, the alternative hypothesis specifies that the mean is greater than 0.",
        }[kind]
    elif opts.alternative == "less":
        alt_note = {
            "independent": "For all tests, the alternative hypothesis specifies that group 1 is less than group 2.",
            "paired": "For all tests, the alternative hypothesis specifies that measure 1 is less than measure 2.",
            "oneSample": "For all tests, the alternative hypothesis specifies that the mean is less than 0.",
        }[kind]

    err_note = (
        "Proportional error estimate could not be computed."
        if not math.isfinite(res["error_pct"])
        else None
    )
    notes = make_footnotes([alt_note, err_note])
    if prior_type == "default":
        notes.append(
            jasp.Footnote(
                id="fn_ref",
                text=f"{CITATIONS['MoreyRouder2015']} {CITATIONS['RouderEtAl2009']}",
            )
        )
    else:
        notes.append(jasp.Footnote(id="fn_ref", text=CITATIONS["GronauEtAl2017"]))

    report.table("ttestTable", table_title, columns=cols, rows=[row], footnotes=notes)

    hyp = norm_alt(opts.alternative)
    if opts.prior_posterior_plot:
        post = _ttest_posterior_step(t_stat, n1, n2, prior_type, loc, scale, df_prior, opts.alternative)
        chart = plot_prior_posterior_curve(
            post["x"],
            post["prior_density"],
            post["posterior_density"],
            bf10=res["bf10"],
            log_bf10=res["log_bf10"],
            null_x=0.0,
            prior_at_null=post["prior_at_zero"],
            posterior_at_null=post["posterior_at_zero"],
            median=post["median"],
            ci_lower=post["ci_lower"],
            ci_upper=post["ci_upper"],
            ci_level=post["ci_level"],
            parameter_label="Effect size δ",
            hypothesis=hyp,
            bf_type=opts.bayes_factor_type,
            show_info=opts.prior_posterior_plot_additional_info,
        )
        report.plot("priorPosteriorPlot", "Prior and Posterior", chart)

    if opts.bf_robustness_plot:
        if prior_type != "default":
            report.callout(
                "robustnessPlotError",
                "Plotting not possible: Bayes factor robustness check plot currently not supported for informed prior.",
                level="warning",
            )
        else:
            rob = _ttest_robustness_step(t_stat, n1, n2, scale, opts.alternative)
            chart = jg.bf_robustness(
                rob["rscale"],
                rob["bf10"],
                log_bf10=rob["log_bf10"],
                user_rscale=float(scale),
                user_bf10=res["bf10"],
                user_log_bf10=res["log_bf10"],
                hypothesis=hyp,
                bf_type=bf_plot_mode(opts.bayes_factor_type),
                show_max_bf=opts.bf_robustness_plot_additional_info,
                show_pizza=opts.bf_robustness_plot_additional_info,
            )
            report.plot("bfRobustnessPlot", "Bayes Factor Robustness Check", chart)

    return report


@jasp.analysis(
    "SummaryStatsTTestBayesianIndependentSamples",
    options_model=SummaryStatsTTestIndependentOptions,
)
def summary_stats_ttest_bayesian_independent_samples(
    opts: SummaryStatsTTestIndependentOptions,
) -> jasp.Report:
    """Bayesian Independent Samples T-Test from sufficient statistics."""
    n1 = opts.sample_size_group_one
    n2 = opts.sample_size_group_two
    t_stat: float | None = None
    err: str | None = None

    if opts.input_type == "tAndN":
        t_stat = float(opts.t_statistic)
    elif opts.input_type == "cohensD":
        if n1 > 0 and n2 > 0:
            t_stat = float(opts.cohens_d) * math.sqrt((n1 * n2) / float(n1 + n2))
    elif opts.input_type == "meansAndSDs":
        if n1 >= 2 and n2 >= 2:
            if opts.sd1 <= 0.0 or opts.sd2 <= 0.0:
                err = "Standard deviations must be positive."
            else:
                sp2 = ((opts.sd1 ** 2) * (n1 - 1) + (opts.sd2 ** 2) * (n2 - 1)) / float(n1 + n2 - 2)
                sp = math.sqrt(sp2)
                t_stat = (opts.mean1 - opts.mean2) / (sp * math.sqrt(1.0 / n1 + 1.0 / n2))

    return _emit_ttest_report(
        kind="independent",
        t_stat=t_stat,
        n1=n1,
        n2=n2,
        opts=opts,
        validation_error=err,
    )


@jasp.analysis(
    "SummaryStatsTTestBayesianPairedSamples",
    options_model=SummaryStatsTTestPairedOptions,
)
def summary_stats_ttest_bayesian_paired_samples(
    opts: SummaryStatsTTestPairedOptions,
) -> jasp.Report:
    """Bayesian Paired Samples T-Test from sufficient statistics."""
    n = opts.sample_size
    t_stat: float | None = None
    err: str | None = None

    if opts.input_type == "tAndN":
        t_stat = float(opts.t_statistic)
    elif opts.input_type == "cohensD":
        if n > 0:
            t_stat = float(opts.cohens_d) * math.sqrt(float(n))
    elif opts.input_type == "meanDiffAndSD":
        if n >= 2:
            if opts.sd_difference <= 0.0:
                err = "Standard deviation of differences must be positive."
            else:
                t_stat = opts.mean_difference / (opts.sd_difference / math.sqrt(float(n)))

    return _emit_ttest_report(
        kind="paired",
        t_stat=t_stat,
        n1=n,
        n2=None,
        opts=opts,
        validation_error=err,
    )


@jasp.analysis(
    "SummaryStatsTTestBayesianOneSample",
    options_model=SummaryStatsTTestOneSampleOptions,
)
def summary_stats_ttest_bayesian_one_sample(
    opts: SummaryStatsTTestOneSampleOptions,
) -> jasp.Report:
    """Bayesian One Sample T-Test from sufficient statistics."""
    n = opts.sample_size
    t_stat: float | None = None
    err: str | None = None

    if opts.input_type == "tAndN":
        t_stat = float(opts.t_statistic)
    elif opts.input_type == "cohensD":
        if n > 0:
            t_stat = float(opts.cohens_d) * math.sqrt(float(n))
    elif opts.input_type == "meanAndSD":
        if n >= 2:
            if opts.sd <= 0.0:
                err = "Standard deviation must be positive."
            else:
                t_stat = (opts.mean - opts.test_value) / (opts.sd / math.sqrt(float(n)))

    return _emit_ttest_report(
        kind="oneSample",
        t_stat=t_stat,
        n1=n,
        n2=None,
        opts=opts,
        validation_error=err,
    )
