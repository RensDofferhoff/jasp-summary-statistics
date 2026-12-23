"""Classical test statistics (`SummaryStatsTestStatistics`)."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import stats

import jasp

from ._common import AlternativeQML, unwrap_qml


class SummaryStatsTestStatisticsOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    test_type: Literal["z", "t", "chi2", "f"] = Field(default="z", alias="testType")
    z_statistic: float = Field(default=0.0, alias="zStatistic")
    t_statistic: float = Field(default=0.0, alias="tStatistic")
    t_df: int = Field(default=1, alias="tDf", ge=1)
    chi2_statistic: float = Field(default=0.0, alias="chi2Statistic", ge=0.0)
    chi2_df: int = Field(default=1, alias="chi2Df", ge=1)
    f_statistic: float = Field(default=0.0, alias="fStatistic", ge=0.0)
    f_df1: int = Field(default=1, alias="fDf1", ge=1)
    f_df2: int = Field(default=1, alias="fDf2", ge=1)
    alternative: AlternativeQML = "twoSided"

    @model_validator(mode="before")
    @classmethod
    def _unwrap(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        return {k: unwrap_qml(v) for k, v in data.items()}


@jasp.step(cache="auto")
def _compute_test_statistic_step(
    test_type: str,
    statistic: float,
    df1: int | None,
    df2: int | None,
    alternative: str,
) -> dict[str, Any]:
    stat = float(statistic)
    if test_type == "z":
        if alternative == "twoSided":
            p_val = float(2.0 * stats.norm.cdf(-abs(stat)))
        elif alternative == "greater":
            p_val = float(stats.norm.sf(stat))
        else:
            p_val = float(stats.norm.cdf(stat))
        return {"test_type": "z", "statistic": stat, "p_value": p_val}

    if test_type == "t":
        df = int(df1 or 1)
        if alternative == "twoSided":
            p_val = float(2.0 * stats.t.cdf(-abs(stat), df=df))
        elif alternative == "greater":
            p_val = float(stats.t.sf(stat, df=df))
        else:
            p_val = float(stats.t.cdf(stat, df=df))
        return {"test_type": "t", "statistic": stat, "df": df, "p_value": p_val}

    if test_type == "chi2":
        df = int(df1 or 1)
        p_val = float(stats.chi2.sf(stat, df=df))
        return {"test_type": "χ²", "statistic": stat, "df": df, "p_value": p_val}

    # F-test
    d1 = int(df1 or 1)
    d2 = int(df2 or 1)
    p_val = float(stats.f.sf(stat, dfn=d1, dfd=d2))
    return {"test_type": "F", "statistic": stat, "df1": d1, "df2": d2, "p_value": p_val}


@jasp.analysis(
    "SummaryStatsTestStatistics",
    options_model=SummaryStatsTestStatisticsOptions,
)
def summary_stats_test_statistics(opts: SummaryStatsTestStatisticsOptions) -> jasp.Report:
    """Compute exact p-values from summary z, t, χ², or F statistics."""
    report = jasp.Report()

    if opts.test_type == "z":
        res = _compute_test_statistic_step("z", opts.z_statistic, None, None, opts.alternative)
        cols = [
            jasp.TableColumn(key="testType", label="Test", type="string"),
            jasp.TableColumn(key="statistic", label="Statistic", type="number"),
            jasp.TableColumn(key="pValue", label="p", type="pvalue"),
        ]
        row = {
            "testType": res["test_type"],
            "statistic": res["statistic"],
            "pValue": res["p_value"],
        }
    elif opts.test_type == "t":
        res = _compute_test_statistic_step("t", opts.t_statistic, opts.t_df, None, opts.alternative)
        cols = [
            jasp.TableColumn(key="testType", label="Test", type="string"),
            jasp.TableColumn(key="statistic", label="Statistic", type="number"),
            jasp.TableColumn(key="df", label="df", type="int"),
            jasp.TableColumn(key="pValue", label="p", type="pvalue"),
        ]
        row = {
            "testType": res["test_type"],
            "statistic": res["statistic"],
            "df": res["df"],
            "pValue": res["p_value"],
        }
    elif opts.test_type == "chi2":
        res = _compute_test_statistic_step("chi2", opts.chi2_statistic, opts.chi2_df, None, "greater")
        cols = [
            jasp.TableColumn(key="testType", label="Test", type="string"),
            jasp.TableColumn(key="statistic", label="Statistic", type="number"),
            jasp.TableColumn(key="df", label="df", type="int"),
            jasp.TableColumn(key="pValue", label="p", type="pvalue"),
        ]
        row = {
            "testType": res["test_type"],
            "statistic": res["statistic"],
            "df": res["df"],
            "pValue": res["p_value"],
        }
    else:
        res = _compute_test_statistic_step("f", opts.f_statistic, opts.f_df1, opts.f_df2, "greater")
        cols = [
            jasp.TableColumn(key="testType", label="Test", type="string"),
            jasp.TableColumn(key="statistic", label="Statistic", type="number"),
            jasp.TableColumn(key="df1", label="df1", type="int"),
            jasp.TableColumn(key="df2", label="df2", type="int"),
            jasp.TableColumn(key="pValue", label="p", type="pvalue"),
        ]
        row = {
            "testType": res["test_type"],
            "statistic": res["statistic"],
            "df1": res["df1"],
            "df2": res["df2"],
            "pValue": res["p_value"],
        }

    notes = []
    if opts.test_type in ("z", "t") and opts.alternative == "greater":
        notes.append(jasp.Footnote(id="fn_alt", text="One-sided alternative hypothesis: greater."))
    elif opts.test_type in ("z", "t") and opts.alternative == "less":
        notes.append(jasp.Footnote(id="fn_alt", text="One-sided alternative hypothesis: less."))

    if not math.isfinite(float(row["pValue"])):
        notes.append(jasp.Footnote(id="fn_nan", text="p-value could not be computed."))

    report.table(
        "testStatisticsTable",
        "Test Statistics",
        columns=cols,
        rows=[row],
        footnotes=notes,
    )
    return report
