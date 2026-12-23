"""Comprehensive 4-layer verification suite for `jasp_summary_statistics` (all 10 analyses)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

import jasp
import jasp.testing as jt
from jasp.cache import LocalDiskCas
from jasp_summary_statistics import (
    MODULE,
    summary_stats_ab_test_bayesian,
    summary_stats_bayesian_z_test,
    summary_stats_binomial_test_bayesian,
    summary_stats_correlation_bayesian_pairs,
    summary_stats_general_bayesian_tests,
    summary_stats_regression_linear_bayesian,
    summary_stats_test_statistics,
    summary_stats_ttest_bayesian_independent_samples,
    summary_stats_ttest_bayesian_one_sample,
    summary_stats_ttest_bayesian_paired_samples,
)


def _walk_plots(nodes: list[dict], analysis_name: str) -> list[dict]:
    out = []
    for n in nodes:
        if n.get("type") == "plot" and isinstance(n.get("spec"), dict):
            spec_str = json.dumps(n["spec"])
            assert "jasp_zoom" not in spec_str, f"Forbidden jasp_zoom in {analysis_name}/{n.get('id')}"
            out.append({"analysis": analysis_name, "id": n.get("id", ""), "spec": n["spec"]})
        elif n.get("type") == "section" and isinstance(n.get("children"), list):
            out.extend(_walk_plots(n["children"], analysis_name))
    return out


def _run(fn, opts: dict, **kwargs):
    res = jt.run(fn, None, opts, **kwargs)
    doc_dict = res.document.model_dump(by_alias=True)
    jt.assert_valid_document(res.document)
    jt.assert_no_leaked_tokens(res.document, check_ids=True)
    cap = os.environ.get("JASP_CAPTURE_SPECS_FILE")
    if cap:
        plots = _walk_plots(doc_dict.get("nodes", []), getattr(fn, "__name__", "unknown"))
        if plots:
            with open(cap, "a", encoding="utf-8") as fh:
                for p in plots:
                    fh.write(json.dumps(p) + "\n")
    return res


def _all_plot_ids(res) -> list[str]:
    doc_dict = res.document.model_dump(by_alias=True)
    return [p["id"] for p in _walk_plots(doc_dict.get("nodes", []), "")]


# ── Layer 0: Manifest & strict QML options check ─────────────────────────────


def test_layer0_module_valid_and_zero_qml_warnings():
    warns = jt.assert_valid_module(MODULE, check_qml_options=True)
    assert warns == [], f"Unexpected module/QML warnings: {warns}"
    assert len(MODULE.analyses) == 10


# ── Layer 1: Classical Test Statistics ───────────────────────────────────────


def test_test_statistics_exact_parity():
    r_z = _run(
        summary_stats_test_statistics,
        {"testType": "z", "zStatistic": 1.96, "alternative": "twoSided"},
    )
    row_z = r_z.table("testStatisticsTable").rows[0]
    assert row_z["testType"] == "z"
    assert math.isclose(row_z["statistic"], 1.96, rel_tol=1e-9)
    assert math.isclose(row_z["pValue"], 2.0 * stats.norm.sf(1.96), rel_tol=1e-9)

    r_z_lt = _run(
        summary_stats_test_statistics,
        {"testType": "z", "zStatistic": -1.5, "alternative": "less"},
    )
    assert math.isclose(
        r_z_lt.table("testStatisticsTable").rows[0]["pValue"], stats.norm.cdf(-1.5), rel_tol=1e-9
    )

    r_t = _run(
        summary_stats_test_statistics,
        {"testType": "t", "tStatistic": 2.0, "tDf": 10, "alternative": "greater"},
    )
    row_t = r_t.table("testStatisticsTable").rows[0]
    assert row_t["testType"] == "t"
    assert row_t["df"] == 10
    assert math.isclose(row_t["pValue"], stats.t.sf(2.0, df=10), rel_tol=1e-9)

    r_c = _run(
        summary_stats_test_statistics,
        {"testType": "chi2", "chi2Statistic": 3.84, "chi2Df": 1},
    )
    row_c = r_c.table("testStatisticsTable").rows[0]
    assert row_c["testType"] == "χ²"
    assert row_c["df"] == 1
    assert math.isclose(row_c["pValue"], stats.chi2.sf(3.84, df=1), rel_tol=1e-9)

    r_f = _run(
        summary_stats_test_statistics,
        {"testType": "f", "fStatistic": 4.0, "fDf1": 2, "fDf2": 10},
    )
    row_f = r_f.table("testStatisticsTable").rows[0]
    assert row_f["testType"] == "F"
    assert row_f["df1"] == 2 and row_f["df2"] == 10
    assert math.isclose(row_f["pValue"], stats.f.sf(4.0, 2, 10), rel_tol=1e-9)

    # Edge cases: zero statistics
    assert math.isclose(
        _run(summary_stats_test_statistics, {"testType": "z", "zStatistic": 0.0})
        .table("testStatisticsTable")
        .rows[0]["pValue"],
        1.0,
    )
    assert math.isclose(
        _run(summary_stats_test_statistics, {"testType": "chi2", "chi2Statistic": 0.0, "chi2Df": 3})
        .table("testStatisticsTable")
        .rows[0]["pValue"],
        1.0,
    )
    assert math.isclose(
        _run(summary_stats_test_statistics, {"testType": "f", "fStatistic": 0.0, "fDf1": 2, "fDf2": 5})
        .table("testStatisticsTable")
        .rows[0]["pValue"],
        1.0,
    )


# ── Layer 1: Bayesian T-Tests (Independent, Paired, One-Sample) ──────────────


def test_ttest_independent_oracles_and_plots():
    # Classic snapshot: informed Cauchy loc=1, less, t=2.3, n1=n2=20
    r_inf = _run(
        summary_stats_ttest_bayesian_independent_samples,
        {
            "tStatistic": 2.3,
            "sampleSizeGroupOne": 20,
            "sampleSizeGroupTwo": 20,
            "alternative": "less",
            "effectSizeStandardized": "informative",
            "informativeStandardizedEffectSize": "cauchy",
            "informativeCauchyLocation": 1.0,
            "informativeCauchyScale": 0.707,
            "priorPosteriorPlot": True,
            "bfRobustnessPlot": True,
        },
    )
    row = r_inf.table("ttestTable").rows[0]
    assert math.isclose(row["BF"], 0.08420871462257624, rel_tol=1e-5)
    assert math.isclose(row["pValue"], 0.9864836625350436, rel_tol=1e-9)
    assert "priorPosteriorPlot" in _all_plot_ids(r_inf)
    # Informed robustness check is unsupported -> emits warning, no crash
    assert "bfRobustnessPlot" not in _all_plot_ids(r_inf)

    # Classic snapshot: informed normal (error is NaN)
    r_norm = _run(
        summary_stats_ttest_bayesian_independent_samples,
        {
            "tStatistic": 2.0,
            "sampleSizeGroupOne": 20,
            "sampleSizeGroupTwo": 20,
            "effectSizeStandardized": "informative",
            "informativeStandardizedEffectSize": "normal",
        },
    )
    row_n = r_norm.table("ttestTable").rows[0]
    assert math.isclose(row_n["BF"], 2.047562252329447, rel_tol=1e-6)
    assert row_n["error"] == "NaN" or (isinstance(row_n["error"], float) and math.isnan(row_n["error"]))

    # Classic snapshot: informed t
    r_t = _run(
        summary_stats_ttest_bayesian_independent_samples,
        {
            "tStatistic": 2.0,
            "sampleSizeGroupOne": 20,
            "sampleSizeGroupTwo": 20,
            "effectSizeStandardized": "informative",
            "informativeStandardizedEffectSize": "t",
        },
    )
    assert math.isclose(r_t.table("ttestTable").rows[0]["BF"], 1.4540001267828389, rel_tol=1e-6)

    # Default JZS + plots (BF10 and BF01)
    r_def = _run(
        summary_stats_ttest_bayesian_independent_samples,
        {
            "tStatistic": 2.3,
            "sampleSizeGroupOne": 20,
            "sampleSizeGroupTwo": 20,
            "alternative": "less",
            "bayesFactorType": "BF01",
            "priorPosteriorPlot": True,
            "bfRobustnessPlot": True,
        },
    )
    assert set(_all_plot_ids(r_def)) == {"priorPosteriorPlot", "bfRobustnessPlot"}

    # Input conversion: cohensD & meansAndSDs produce matching t
    r_d = _run(
        summary_stats_ttest_bayesian_independent_samples,
        {
            "inputType": "cohensD",
            "cohensD": 0.5,
            "sampleSizeGroupOne": 20,
            "sampleSizeGroupTwo": 20,
        },
    )
    assert math.isclose(r_d.table("ttestTable").rows[0]["t"], 0.5 * math.sqrt(10.0), rel_tol=1e-9)

    r_m = _run(
        summary_stats_ttest_bayesian_independent_samples,
        {
            "inputType": "meansAndSDs",
            "mean1": 10.0,
            "sd1": 2.0,
            "mean2": 9.0,
            "sd2": 2.0,
            "sampleSizeGroupOne": 20,
            "sampleSizeGroupTwo": 20,
        },
    )
    assert math.isclose(r_m.table("ttestTable").rows[0]["t"], 0.5 * math.sqrt(10.0), rel_tol=1e-9)
    assert math.isclose(
        r_m.table("ttestTable").rows[0]["BF"], r_d.table("ttestTable").rows[0]["BF"], rel_tol=1e-9
    )

    # Edge cases: t=0 favors null; large t favors alt; n1=1 warns gracefully
    r_zero = _run(
        summary_stats_ttest_bayesian_independent_samples,
        {"tStatistic": 0.0, "sampleSizeGroupOne": 20, "sampleSizeGroupTwo": 20},
    )
    assert r_zero.table("ttestTable").rows[0]["BF"] < 1.0
    r_big = _run(
        summary_stats_ttest_bayesian_independent_samples,
        {"tStatistic": 12.0, "sampleSizeGroupOne": 20, "sampleSizeGroupTwo": 20},
    )
    assert r_big.table("ttestTable").rows[0]["BF"] > 1e6
    r_small = _run(
        summary_stats_ttest_bayesian_independent_samples,
        {"tStatistic": 1.0, "sampleSizeGroupOne": 1, "sampleSizeGroupTwo": 10},
    )
    assert r_small.table("ttestTable").rows == []


def test_ttest_paired_and_one_sample_oracles():
    # Paired default less
    r_p1 = _run(
        summary_stats_ttest_bayesian_paired_samples,
        {
            "tStatistic": 2.3,
            "sampleSize": 20,
            "alternative": "less",
            "priorPosteriorPlot": True,
            "bfRobustnessPlot": True,
        },
    )
    row_p1 = r_p1.table("ttestTable").rows[0]
    assert math.isclose(row_p1["BF"], 0.08210092642654346, rel_tol=1e-6)
    assert math.isclose(row_p1["pValue"], 0.9835237087683025, rel_tol=1e-9)
    assert set(_all_plot_ids(r_p1)) == {"priorPosteriorPlot", "bfRobustnessPlot"}

    # Paired informed Cauchy loc=1 less
    r_p2 = _run(
        summary_stats_ttest_bayesian_paired_samples,
        {
            "tStatistic": 2.3,
            "sampleSize": 20,
            "alternative": "less",
            "effectSizeStandardized": "informative",
            "informativeCauchyLocation": 1.0,
        },
    )
    assert math.isclose(r_p2.table("ttestTable").rows[0]["BF"], 0.06443494162047156, rel_tol=1e-5)

    # Paired meanDiffAndSD
    r_p3 = _run(
        summary_stats_ttest_bayesian_paired_samples,
        {"inputType": "meanDiffAndSD", "meanDifference": 1.0, "sdDifference": 2.0, "sampleSize": 16},
    )
    assert math.isclose(r_p3.table("ttestTable").rows[0]["t"], 2.0, rel_tol=1e-9)

    # One-sample LogBF10 greater
    r_o1 = _run(
        summary_stats_ttest_bayesian_one_sample,
        {
            "tStatistic": 2.3,
            "sampleSize": 23,
            "bayesFactorType": "LogBF10",
            "alternative": "greater",
        },
    )
    row_o1 = r_o1.table("ttestTable").rows[0]
    assert math.isclose(row_o1["BF"], 1.3245067064133922, rel_tol=1e-6)
    assert math.isclose(row_o1["pValue"], 0.015654342509862966, rel_tol=1e-9)

    # One-sample t=6, n=20 with plots and rscale > 1.5
    r_o2 = _run(
        summary_stats_ttest_bayesian_one_sample,
        {
            "tStatistic": 6.0,
            "sampleSize": 20,
            "priorWidth": 1.6,
            "priorPosteriorPlot": True,
            "bfRobustnessPlot": True,
        },
    )
    r_o2_def = _run(
        summary_stats_ttest_bayesian_one_sample,
        {"tStatistic": 6.0, "sampleSize": 20},
    )
    assert math.isclose(r_o2_def.table("ttestTable").rows[0]["BF"], 2428.056755772947, rel_tol=1e-6)
    assert set(_all_plot_ids(r_o2)) == {"priorPosteriorPlot", "bfRobustnessPlot"}

    # One-sample meanAndSD with non-zero testValue
    r_o3 = _run(
        summary_stats_ttest_bayesian_one_sample,
        {"inputType": "meanAndSD", "mean": 12.0, "sd": 4.0, "testValue": 10.0, "sampleSize": 16},
    )
    assert math.isclose(r_o3.table("ttestTable").rows[0]["t"], 2.0, rel_tol=1e-9)


# ── Layer 1: Bayesian Correlation ────────────────────────────────────────────


def test_correlation_bayesian_oracles_and_plots():
    # Classic snapshot: Kendall tau=-0.3, n=50, kappa=1.2, greater, ci=0.69, BF01
    r_k = _run(
        summary_stats_correlation_bayesian_pairs,
        {
            "method": "kendall",
            "n": 50,
            "tauObs": -0.3,
            "ci": True,
            "ciLevel": 0.69,
            "priorWidth": 1.2,
            "alternative": "greater",
            "bayesFactorType": "BF01",
            "priorPosteriorPlot": True,
            "bfRobustnessPlot": True,
        },
    )
    row_k = r_k.table("corBayesTable").rows[0]
    assert math.isclose(row_k["bf"], 25.38303676056084, rel_tol=1e-4)
    assert math.isclose(row_k["p"], 0.9989442544966647, rel_tol=1e-6)
    assert math.isclose(row_k["lowerCi"], 0.004502251125562795, abs_tol=5e-3)
    assert math.isclose(row_k["upperCi"], 0.05002501250625313, abs_tol=5e-3)
    assert set(_all_plot_ids(r_k)) == {"priorPosteriorPlot", "bfRobustnessPlot"}

    # Classic snapshot: Pearson r=0.7, n=120, kappa=2.0, ci=0.42, LogBF10
    r_p = _run(
        summary_stats_correlation_bayesian_pairs,
        {
            "method": "pearson",
            "n": 120,
            "rObs": 0.7,
            "ci": True,
            "ciLevel": 0.42,
            "priorWidth": 2.0,
            "bayesFactorType": "LogBF10",
            "priorPosteriorPlot": True,
            "bfRobustnessPlot": True,
        },
    )
    row_p = r_p.table("corBayesTable").rows[0]
    assert math.isclose(row_p["bf"], 36.7814001246542, rel_tol=1e-6)
    assert math.isclose(row_p["p"], 5.79337195224991e-19, rel_tol=1e-3)
    assert math.isclose(row_p["lowerCi"], 0.667382482991797, abs_tol=5e-3)
    assert math.isclose(row_p["upperCi"], 0.720332241216609, abs_tol=5e-3)
    assert set(_all_plot_ids(r_p)) == {"priorPosteriorPlot", "bfRobustnessPlot"}

    # Exact small-n Kendall DP (n=5, tau=1.0 -> p_greater = 1/120)
    r_k_small = _run(
        summary_stats_correlation_bayesian_pairs,
        {"method": "kendall", "n": 5, "tauObs": 0.8, "alternative": "greater"},
    )
    assert 0.0 < r_k_small.table("corBayesTable").rows[0]["p"] < 0.1

    # Spearman latent-normal mode + disclosure footnote
    r_s = _run(
        summary_stats_correlation_bayesian_pairs,
        {"method": "spearman", "n": 40, "rhoSObs": 0.5, "priorPosteriorPlot": True, "bfRobustnessPlot": True},
    )
    assert r_s.table("corBayesTable").rows[0]["bf"] > 1.0
    assert any("latent-normal" in f.text for f in r_s.table("corBayesTable").footnotes)

    # Edge cases: r=0 favors null; n=2 warns gracefully
    r_zero = _run(
        summary_stats_correlation_bayesian_pairs,
        {"method": "pearson", "n": 50, "rObs": 0.0},
    )
    assert r_zero.table("corBayesTable").rows[0]["bf"] < 1.0
    r_n2 = _run(
        summary_stats_correlation_bayesian_pairs,
        {"method": "pearson", "n": 2, "rObs": 0.5},
    )
    assert r_n2.table("corBayesTable").rows == []


# ── Layer 1: Bayesian Linear Regression (R²) ─────────────────────────────────


def test_regression_linear_bayesian_oracles_and_plots():
    # Single model snapshot: N=51, p=4, R2=0.82, r=0.5, LogBF10
    r1 = _run(
        summary_stats_regression_linear_bayesian,
        {
            "sampleSize": 51,
            "nullNumberOfCovariates": 0,
            "nullUnadjustedRSquared": 0.0,
            "alternativeNumberOfCovariates": 4,
            "alternativeUnadjustedRSquared": 0.82,
            "priorRScale": 0.5,
            "bayesFactorType": "LogBF10",
        },
    )
    assert math.isclose(r1.table("regressionTable").rows[0]["BF"], 31.726885875692677, rel_tol=1e-9)

    # Model comparison snapshot: N=51, (2, 0.62) vs (4, 0.82), r=0.5, LogBF10
    r2 = _run(
        summary_stats_regression_linear_bayesian,
        {
            "sampleSize": 51,
            "nullNumberOfCovariates": 2,
            "nullUnadjustedRSquared": 0.62,
            "alternativeNumberOfCovariates": 4,
            "alternativeUnadjustedRSquared": 0.82,
            "priorRScale": 0.5,
            "bayesFactorType": "LogBF10",
        },
    )
    rows2 = r2.table("regressionTable").rows
    assert math.isclose(rows2[0]["BF"], -12.988900264443945, rel_tol=1e-8)
    assert math.isclose(rows2[1]["BF"], 12.988900264443945, rel_tol=1e-8)

    # Large N=750 model comparison + robustness plot without additional info
    r3 = _run(
        summary_stats_regression_linear_bayesian,
        {
            "sampleSize": 750,
            "nullNumberOfCovariates": 4,
            "nullUnadjustedRSquared": 0.45,
            "alternativeNumberOfCovariates": 5,
            "alternativeUnadjustedRSquared": 0.55,
            "bayesFactorType": "LogBF10",
            "bfRobustnessPlot": True,
            "bfRobustnessPlotAdditionalInfo": False,
        },
    )
    assert math.isclose(r3.table("regressionTable").rows[1]["BF"], 71.56048165187573, rel_tol=1e-8)
    assert "bfRobustnessPlot" in _all_plot_ids(r3)

    # Default R2=0, N=3, p=1, r=0.354 + robustness plot with info
    r4 = _run(
        summary_stats_regression_linear_bayesian,
        {"bfRobustnessPlot": True, "bfRobustnessPlotAdditionalInfo": True},
    )
    assert math.isclose(r4.table("regressionTable").rows[0]["BF"], 0.6514074360252287, rel_tol=1e-8)
    assert "bfRobustnessPlot" in _all_plot_ids(r4)

    # BF01 robustness plot & validation error (p >= N-1)
    r_err = _run(
        summary_stats_regression_linear_bayesian,
        {"sampleSize": 5, "alternativeNumberOfCovariates": 4},
    )
    assert r_err.document.nodes[0].type == "callout" and r_err.document.nodes[0].level == "warning"


# ── Layer 1: Bayesian Binomial Test ──────────────────────────────────────────


def test_binomial_bayesian_oracles_and_plots():
    r1 = _run(
        summary_stats_binomial_test_bayesian,
        {
            "successes": 58,
            "failures": 42,
            "betaPriorA": 4.0,
            "betaPriorB": 2.0,
            "testValue": "0.2",
            "bayesFactorType": "BF01",
            "priorPosteriorPlot": True,
            "priorPosteriorPlotAdditionalInfo": True,
        },
    )
    row1 = r1.table("bayesianBinomialTable").rows[0]
    assert math.isclose(row1["BF"], 4.323375076424245e-15, rel_tol=1e-6)
    assert math.isclose(row1["pValue"], 8.413755890594924e-17, rel_tol=1e-6)
    assert "priorPosteriorPlot" in _all_plot_ids(r1)

    # Three-Sided Coin snapshots
    rc1 = _run(
        summary_stats_binomial_test_bayesian,
        {"successes": 132, "failures": 868, "testValue": "0.3333", "bayesFactorType": "LogBF10"},
    )
    assert math.isclose(rc1.table("bayesianBinomialTable").rows[0]["BF"], 103.14076772928766, rel_tol=1e-7)
    rc2 = _run(
        summary_stats_binomial_test_bayesian,
        {"successes": 410, "failures": 590, "testValue": "0.3333", "bayesFactorType": "LogBF10"},
    )
    assert math.isclose(rc2.table("bayesianBinomialTable").rows[0]["BF"], 9.563115314686769, rel_tol=1e-7)

    # Peaked posterior plot error check (upstream test 3)
    r_peak = _run(
        summary_stats_binomial_test_bayesian,
        {
            "successes": 10,
            "failures": 0,
            "betaPriorA": 0.001,
            "betaPriorB": 9999.0,
            "testValue": "0.5",
            "alternative": "greater",
            "priorPosteriorPlot": True,
            "priorPosteriorPlotAdditionalInfo": True,
        },
    )
    assert "priorPosteriorPlot" not in _all_plot_ids(r_peak)
    assert any("too peaked" in str(n.model_dump()) for n in r_peak.document.nodes if getattr(n, "type", "") == "callout")

    # Zero counts -> empty table, no error
    r0 = _run(summary_stats_binomial_test_bayesian, {"successes": 0, "failures": 0})
    assert r0.table("bayesianBinomialTable").rows == []


# ── Layer 1: Bayesian A/B Test ───────────────────────────────────────────────


def test_ab_test_bayesian_oracles_and_all_plots():
    r = _run(
        summary_stats_ab_test_bayesian,
        {
            "y1": 5,
            "n1": 25,
            "y2": 10,
            "n2": 27,
            "descriptivesTable": True,
            "priorPlot": True,
            "priorPlotType": "p1P2",
            "priorPosteriorPlot": True,
            "priorPosteriorPlotType": "logOddsRatio",
            "bfSequentialPlot": True,
            "bfRobustnessPlot": True,
            "bfRobustnessPlotType": "BF10",
            "bayesFactorOrder": "bestModelTop",
        },
    )
    rows = {row["Models"]: row for row in r.table("abTestBayesianTable").rows}
    # Deterministic quadrature matches exact abtest::ab_test (note Classic snapshot used only samples=100)
    assert math.isclose(sum(x["P(M|data)"] for x in rows.values()), 1.0, rel_tol=1e-9)
    assert rows["Log odds ratio = 0"]["BF"] == 1.0
    assert math.isclose(rows["Log odds ratio = 0"]["P(M|data)"], 0.4955, abs_tol=0.01)
    assert math.isclose(rows["Log odds ratio > 0"]["P(M|data)"], 0.4418, abs_tol=0.01)
    assert math.isclose(rows["Log odds ratio < 0"]["P(M|data)"], 0.0627, abs_tol=0.01)

    desc = r.table("abTestBayesianDescriptivesTable").rows
    assert math.isclose(desc[0]["proportion"], 0.2, rel_tol=1e-9)
    assert math.isclose(desc[1]["proportion"], 10.0 / 27.0, rel_tol=1e-9)
    assert set(_all_plot_ids(r)) == {
        "priorPlot",
        "priorPosteriorPlot",
        "bfSequentialPlot",
        "bfRobustnessPlot",
    }

    # Check additional plot types compile cleanly
    for ptype in ("oddsRatio", "relativeRisk", "absoluteRisk", "p1P2"):
        rp = _run(
            summary_stats_ab_test_bayesian,
            {"y1": 5, "n1": 25, "y2": 10, "n2": 27, "priorPosteriorPlot": True, "priorPosteriorPlotType": ptype},
        )
        assert "priorPosteriorPlot" in _all_plot_ids(rp)

    # Zero counts -> empty table
    r0 = _run(summary_stats_ab_test_bayesian, {"y1": 0, "n1": 0, "y2": 0, "n2": 0})
    assert r0.table("abTestBayesianTable").rows == []


# ── Layer 1: Bayesian Z-Test ─────────────────────────────────────────────────


def test_bayesian_z_test_oracles_and_plots():
    # Analytical check: x=0, se=1, mu=0, sigma=1 => BF10 = 1/sqrt(2), maxBF = 1
    r0 = _run(
        summary_stats_bayesian_z_test,
        {
            "dataType": "esAndSe",
            "dataEs": "0",
            "dataSe": "1",
            "priorMean": "0",
            "priorSd": "1",
            "defaultBf": True,
            "defaultBfType": "cohensD",
            "priorPosteriorPlot": True,
            "bfRobustnessPlot": True,
            "bfRobustnessPlotPriorContour": True,
        },
    )
    row0 = r0.table("summaryTable").rows[0]
    assert math.isclose(row0["bf"], 1.0 / math.sqrt(2.0), rel_tol=1e-12)
    assert math.isclose(row0["maxBf"], 1.0, rel_tol=1e-12)
    assert math.isclose(row0["defBf"], 1.0 / math.sqrt(5.0), rel_tol=1e-12)
    assert set(_all_plot_ids(r0)) == {"priorPosteriorPlot", "robustnessPlot"}

    # esAndCiLog mode + one-sided greater + plot
    r_log = _run(
        summary_stats_bayesian_z_test,
        {
            "dataType": "esAndCiLog",
            "dataEs": "2",
            "dataLCi": "1.1",
            "dataUCi": "3.6",
            "alternative": "greater",
            "priorMean": "0",
            "priorSd": "1",
            "priorPosteriorPlot": True,
        },
    )
    row_l = r_log.table("summaryTable").rows[0]
    assert math.isclose(row_l["es"], math.log(2.0), rel_tol=1e-9)
    assert row_l["bf"] > 1.0
    assert "priorPosteriorPlot" in _all_plot_ids(r_log)

    # esAndN mode + sigma=0 point alternative
    r_pt = _run(
        summary_stats_bayesian_z_test,
        {"dataType": "esAndN", "dataEs": "1", "dataSd": "2", "dataN": "4", "priorMean": "1", "priorSd": "0"},
    )
    assert math.isclose(r_pt.table("summaryTable").rows[0]["bf"], math.exp(0.5), rel_tol=1e-9)

    # Invalid contour order -> graceful warning
    r_bad = _run(
        summary_stats_bayesian_z_test,
        {
            "bfRobustnessPlot": True,
            "bfRobustnessPlotPriorContour": True,
            "bfRobustnessPlotPriorContourValues": "10, 1, 3",
        },
    )
    assert any(getattr(n, "type", "") == "callout" and getattr(n, "level", "") == "warning" for n in r_bad.document.nodes)


# ── Layer 1: General Bayesian Tests (all 5 upstream golden suites + d2) ──────


def test_general_bayesian_tests_all_five_golden_suites_and_plots():
    # Suite 1: Normal likelihood vs all 6 priors + all 4 plot groups
    r1 = _run(
        summary_stats_general_bayesian_tests,
        {
            "likelihood": "normal",
            "dataMean": "0",
            "dataSd": "1",
            "nullType": "spike",
            "nullParLocation": "0",
            "priorsAlt": [
                {"type": "normal", "parMean": "0", "parScale": "1"},
                {"type": "t", "parMean": "0", "parScale": "1", "parDf": "2"},
                {"type": "cauchy", "parLocation": "0", "parScale2": "1"},
                {"type": "beta", "parAlpha": "1", "parBeta": "1"},
                {"type": "uniform", "parA": "0", "parB": "1"},
                {"type": "spike", "parLocation": "0"},
            ],
            "priorPlot": True,
            "predictionPlot": True,
            "likelihoodPlot": True,
            "posteriorPlot": True,
            "posteriorPlotPrior": True,
        },
    )
    bfs1 = {row["prior"]: row["bf"] for row in r1.table("summaryTable").rows}
    expected1 = {
        "Normal(0, 1)": 0.7071067811870348,
        "Student-t(0, 1, 2)": 0.6034501612215087,
        "Cauchy(0, 1)": 0.5231565837312654,
        "Beta(1, 1)": 0.8556243918921488,
        "Uniform(0, 1)": 0.8556243918921488,
        "Spike(0)": 1.0,
    }
    for k, exp in expected1.items():
        assert math.isclose(bfs1[k], exp, rel_tol=1e-9), f"{k}: {bfs1[k]} != {exp}"
    pids1 = _all_plot_ids(r1)
    assert "likelihoodPlot" in pids1
    assert "priorsPlot/priorNullPlot" in pids1
    assert "predictionsPlot/predictionsNullPlot" in pids1
    assert "posteriorsPlot/posteriorNullPlot" in pids1

    # Suite 2: Student-t likelihood, BF01
    r2 = _run(
        summary_stats_general_bayesian_tests,
        {
            "likelihood": "t",
            "dataMean": "0.5",
            "dataSd": "1",
            "dataDf": 25,
            "nullType": "normal",
            "nullParMean": "0",
            "nullParScale": "1",
            "bayesFactorType": "BF01",
            "priorsAlt": [
                {"type": "normal", "parMean": "0", "parScale": "1", "truncationLower": "0", "truncationUpper": "Inf"},
                {"type": "spike", "parLocation": "0"},
                {"type": "uniform", "parA": "0", "parB": "1"},
            ],
            "posteriorPlot": True,
        },
    )
    bfs2 = {row["prior"]: row["bf"] for row in r2.table("summaryTable").rows}
    assert math.isclose(bfs2["Normal(0, 1)[0,Inf]"], 0.7837569756244247, rel_tol=1e-9)
    assert math.isclose(bfs2["Spike(0)"], 0.7545023799301988, rel_tol=1e-9)
    assert math.isclose(bfs2["Uniform(0, 1)"], 0.6917118889477561, rel_tol=1e-9)

    # Suite 3: Binomial likelihood, LogBF10 + discrete prediction plot
    r3 = _run(
        summary_stats_general_bayesian_tests,
        {
            "likelihood": "binomial",
            "dataSuccesses": 9,
            "dataObservations": 10,
            "nullType": "beta",
            "nullParAlpha": "1",
            "nullParBeta": "1",
            "bayesFactorType": "LogBF10",
            "priorsAlt": [
                {"type": "normal", "parMean": "1", "parScale": "1", "truncationLower": "0", "truncationUpper": "1"},
                {"type": "spike", "parLocation": ".99"},
            ],
            "predictionPlot": True,
            "likelihoodPlot": True,
            "posteriorPlot": True,
        },
    )
    bfs3 = {row["prior"]: row["bf"] for row in r3.table("summaryTable").rows}
    assert math.isclose(bfs3["Normal(1, 1)[0,1]"], 0.13696075115137876, rel_tol=1e-9)
    assert math.isclose(bfs3["Spike(0.99)"], 0.00485715712281234, rel_tol=1e-9)

    # Suite 4: Non-central d (one-sample)
    r4 = _run(
        summary_stats_general_bayesian_tests,
        {
            "likelihood": "nonCentralD",
            "dataD": "0",
            "dataObservations": 10,
            "nullType": "cauchy",
            "nullParLocation": "0",
            "nullParScale2": "1",
            "priorsAlt": [
                {"type": "cauchy", "parLocation": "0", "parScale2": "1"},
                {"type": "spike", "parLocation": ".99"},
            ],
        },
    )
    bfs4 = {row["prior"]: row["bf"] for row in r4.table("summaryTable").rows}
    assert math.isclose(bfs4["Cauchy(0, 1)"], 1.0, rel_tol=1e-9)
    assert math.isclose(bfs4["Spike(0.99)"], 0.03203623907287346, rel_tol=1e-8)

    # Suite 5: Non-central t with R formula expressions ("2/4", "1/2")
    r5 = _run(
        summary_stats_general_bayesian_tests,
        {
            "likelihood": "nonCentralT",
            "dataT": "0",
            "dataDf": 10,
            "nullType": "spike",
            "nullParLocation": "2/4",
            "priorsAlt": [
                {"type": "uniform", "parA": "0", "parB": "1"},
                {"type": "spike", "parLocation": "1/2"},
            ],
        },
    )
    bfs5 = {row["prior"]: row["bf"] for row in r5.table("summaryTable").rows}
    assert math.isclose(bfs5["Uniform(0, 1)"], 0.9695494560788324, rel_tol=1e-9)
    assert math.isclose(bfs5["Spike(0.5)"], 1.0, rel_tol=1e-9)

    # Non-central d (two-sample) symmetry check
    r6 = _run(
        summary_stats_general_bayesian_tests,
        {
            "likelihood": "nonCentralD2",
            "dataD": "0",
            "dataObservationsGroup1": 20,
            "dataObservationsGroup2": 20,
            "nullType": "spike",
            "nullParLocation": "0",
            "priorsAlt": [{"type": "cauchy", "parLocation": "0", "parScale2": "0.707"}],
            "likelihoodPlot": True,
        },
    )
    assert 0.0 < r6.table("summaryTable").rows[0]["bf"] < 1.0


# ── Layer 2: Step DAG & LocalDiskCas warm cache hit assertions ───────────────


def test_layer2_cas_warm_hits(tmp_path: Path):
    cas = LocalDiskCas(tmp_path / "cas")

    # T-test: toggling bayesFactorType hits CAS on the BF compute step
    r_cold = _run(
        summary_stats_ttest_bayesian_independent_samples,
        {"tStatistic": 2.3, "sampleSizeGroupOne": 20, "sampleSizeGroupTwo": 20, "bayesFactorType": "BF10"},
        cache=cas,
        cas_threshold_ms=0,
    )
    assert r_cold.stats.hits == 0 and r_cold.stats.misses_persisted >= 1

    r_warm = _run(
        summary_stats_ttest_bayesian_independent_samples,
        {"tStatistic": 2.3, "sampleSizeGroupOne": 20, "sampleSizeGroupTwo": 20, "bayesFactorType": "BF01"},
        cache=cas,
        cas_threshold_ms=0,
    )
    assert r_warm.stats.hits >= 1 and r_warm.stats.misses_persisted == 0
    assert math.isclose(
        r_warm.table("ttestTable").rows[0]["BF"],
        1.0 / r_cold.table("ttestTable").rows[0]["BF"],
        rel_tol=1e-12,
    )

    # General Bayesian Tests: editing one alternative prior leaves null + sibling as warm CAS hits!
    cas2 = LocalDiskCas(tmp_path / "cas_gbt")
    _run(
        summary_stats_general_bayesian_tests,
        {
            "likelihood": "normal",
            "dataMean": "0.5",
            "dataSd": "1",
            "priorsAlt": [
                {"type": "normal", "parMean": "0", "parScale": "1"},
                {"type": "cauchy", "parLocation": "0", "parScale2": "1"},
            ],
        },
        cache=cas2,
        cas_threshold_ms=0,
    )
    r_gbt_edit = _run(
        summary_stats_general_bayesian_tests,
        {
            "likelihood": "normal",
            "dataMean": "0.5",
            "dataSd": "1",
            "priorsAlt": [
                {"type": "normal", "parMean": "0", "parScale": "1"},
                {"type": "uniform", "parA": "0", "parB": "2"},
            ],
        },
        cache=cas2,
        cas_threshold_ms=0,
    )
    # Null marginal + untouched Normal(0,1) marginal hit CAS; only new Uniform(0,2) misses!
    assert r_gbt_edit.stats.hits == 2 and r_gbt_edit.stats.misses_persisted == 1


def test_general_bayesian_tests_live_qml_wire_sentinels():
    """Live JASPHeadless Qt QML sends ComponentsList `name: ['#']` and `$jaspFloat` ±Inf sentinels."""
    r = _run(
        summary_stats_general_bayesian_tests,
        {
            "likelihood": "normal",
            "dataMean": "2.0",
            "dataSd": "1.0",
            "nullType": "spike",
            "nullParLocation": 0.0,
            "nullTruncationLower": {"$jaspFloat": "-Inf"},
            "nullTruncationUpper": {"$jaspFloat": "Inf"},
            "priorsAlt": [
                {
                    "name": ["#"],
                    "type": "normal",
                    "parMean": 0.0,
                    "parScale": 1.0,
                    "truncationLower": {"$jaspFloat": "-Inf"},
                    "truncationUpper": {"$jaspFloat": "Inf"},
                }
            ],
            "priorPlot": True,
            "posteriorPlot": True,
        },
    )
    tbl = r.table("summaryTable")
    assert len(tbl.rows) == 1
    assert tbl.rows[0]["prior"] == "Normal(0, 1)"
    # Analytical BF10 for Normal(0, 1) prior vs Spike(0) at x=2, sd=1:
    # (1/sqrt(2)) * exp(x^2 / 4) = exp(1) / sqrt(2) = 1.922115514079557
    assert math.isclose(tbl.rows[0]["bf"], math.exp(1.0) / math.sqrt(2.0), rel_tol=1e-9)
    pids = _all_plot_ids(r)
    assert "priorsPlot/priorNullPlot" in pids
    assert "priorsPlot/priorAltPlot1" in pids
    assert "posteriorsPlot/posteriorNullPlot" in pids
    assert "posteriorsPlot/posteriorAltPlot1" in pids
