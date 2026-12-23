"""JASP Summary Statistics (NEO) module in pure Python + pure-Rust `jaspbayes_rs`."""

from importlib.resources import files
from pathlib import Path

import jasp

from .ab_test_bayesian import SummaryStatsABTestOptions, summary_stats_ab_test_bayesian
from .binomial_bayesian import SummaryStatsBinomialOptions, summary_stats_binomial_test_bayesian
from .correlation_bayesian import (
    SummaryStatsCorrelationOptions,
    summary_stats_correlation_bayesian_pairs,
)
from .general_bayesian_tests import (
    SummaryStatsGeneralBayesianTestsOptions,
    summary_stats_general_bayesian_tests,
)
from .regression_linear_bayesian import (
    SummaryStatsRegressionOptions,
    summary_stats_regression_linear_bayesian,
)
from .test_statistics import SummaryStatsTestStatisticsOptions, summary_stats_test_statistics
from .ttest_bayesian import (
    SummaryStatsTTestIndependentOptions,
    SummaryStatsTTestOneSampleOptions,
    SummaryStatsTTestPairedOptions,
    summary_stats_ttest_bayesian_independent_samples,
    summary_stats_ttest_bayesian_one_sample,
    summary_stats_ttest_bayesian_paired_samples,
)
from .z_test_bayesian import SummaryStatsBayesianZTestOptions, summary_stats_bayesian_z_test

_UI_DIR = Path(str(files("jasp_summary_statistics") / "jaspSummaryStatisticsNeo"))

MODULE = jasp.JaspModule(
    name="jaspSummaryStatisticsNeo",
    version="0.1.0",
    analyses={
        "SummaryStatsTestStatistics": summary_stats_test_statistics,
        "SummaryStatsTTestBayesianIndependentSamples": summary_stats_ttest_bayesian_independent_samples,
        "SummaryStatsTTestBayesianPairedSamples": summary_stats_ttest_bayesian_paired_samples,
        "SummaryStatsTTestBayesianOneSample": summary_stats_ttest_bayesian_one_sample,
        "SummaryStatsCorrelationBayesianPairs": summary_stats_correlation_bayesian_pairs,
        "SummaryStatsRegressionLinearBayesian": summary_stats_regression_linear_bayesian,
        "SummaryStatsBinomialTestBayesian": summary_stats_binomial_test_bayesian,
        "SummaryStatsABTestBayesian": summary_stats_ab_test_bayesian,
        "SummaryStatsBayesianZTest": summary_stats_bayesian_z_test,
        "SummaryStatsGeneralBayesianTests": summary_stats_general_bayesian_tests,
    },
    isolation="shared",
    ui_dir=_UI_DIR if _UI_DIR.is_dir() else None,
)

__all__ = [
    "MODULE",
    "SummaryStatsABTestOptions",
    "SummaryStatsBayesianZTestOptions",
    "SummaryStatsBinomialOptions",
    "SummaryStatsCorrelationOptions",
    "SummaryStatsGeneralBayesianTestsOptions",
    "SummaryStatsRegressionOptions",
    "SummaryStatsTTestIndependentOptions",
    "SummaryStatsTTestOneSampleOptions",
    "SummaryStatsTTestPairedOptions",
    "SummaryStatsTestStatisticsOptions",
    "summary_stats_ab_test_bayesian",
    "summary_stats_bayesian_z_test",
    "summary_stats_binomial_test_bayesian",
    "summary_stats_correlation_bayesian_pairs",
    "summary_stats_general_bayesian_tests",
    "summary_stats_regression_linear_bayesian",
    "summary_stats_test_statistics",
    "summary_stats_ttest_bayesian_independent_samples",
    "summary_stats_ttest_bayesian_one_sample",
    "summary_stats_ttest_bayesian_paired_samples",
]
