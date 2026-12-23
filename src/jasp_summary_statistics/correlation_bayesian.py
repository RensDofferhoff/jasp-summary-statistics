"""Bayesian Correlation from summary statistics (`SummaryStatsCorrelationBayesianPairs`)."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import integrate, special, stats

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
    normalize_ci_level,
    p_value_from_cor,
    plot_prior_posterior_curve,
    recode_bf,
    unwrap_qml,
)


class SummaryStatsCorrelationOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    n: int = Field(default=0, ge=0)
    method: Literal["pearson", "kendall", "spearman"] = "pearson"
    r_obs: float = Field(default=0.0, alias="rObs", ge=-1.0, le=1.0)
    tau_obs: float = Field(default=0.0, alias="tauObs", ge=-1.0, le=1.0)
    rho_s_obs: float = Field(default=0.0, alias="rhoSObs", ge=-1.0, le=1.0)
    alternative: AlternativeQML = "twoSided"
    ci: bool = False
    ci_level: float = Field(default=0.95, alias="ciLevel", gt=0.0, lt=1.0)
    prior_posterior_plot: bool = Field(default=False, alias="priorPosteriorPlot")
    prior_posterior_plot_additional_estimation_info: bool = Field(
        default=True, alias="priorPosteriorPlotAdditionalEstimationInfo"
    )
    prior_posterior_plot_additional_testing_info: bool = Field(
        default=True, alias="priorPosteriorPlotAdditionalTestingInfo"
    )
    bf_robustness_plot: bool = Field(default=False, alias="bfRobustnessPlot")
    bf_robustness_plot_additional_info: bool = Field(
        default=True, alias="bfRobustnessPlotAdditionalInfo"
    )
    bayes_factor_type: jg.BFType = Field(default="BF10", alias="bayesFactorType")
    prior_width: float = Field(default=1.0, alias="priorWidth", ge=0.003, le=2.0)

    @model_validator(mode="before")
    @classmethod
    def _unwrap(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = {k: unwrap_qml(v) for k, v in data.items()}
        for k in ("ciLevel", "ci_level"):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        return out


def _stretched_beta_pdf(x: np.ndarray, kappa: float) -> np.ndarray:
    """Symmetric stretched Beta(1/kappa, 1/kappa) prior on [-1, 1]."""
    a = 1.0 / float(kappa)
    u = np.clip((x + 1.0) * 0.5, 1e-12, 1.0 - 1e-12)
    return 0.5 * stats.beta.pdf(u, a, a)


def _pearson_posterior_pdf(
    rho: np.ndarray, r_obs: float, n: int, kappa: float, alternative: str
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Compute exact normalized prior & posterior density curves on [-1, 1] for Pearson ρ (Ly et al., 2018)."""
    a = 1.0 / float(kappa)
    # Use log-space h_n(r | rho) integrand matching Ly et al. (2018) Eq. (2) via log-sum-exp quadrature
    log_prior_unnorm = (a - 1.0) * np.log(np.clip(1.0 - rho * rho, 1e-30, 1.0))
    # Likelihood for Pearson r: (1 - rho^2)^((n-1)/2) * (1 - r*rho)^(1/2 - n) * 2F1(1/2, 1/2; n-1/2; (1+r*rho)/2)
    z_arg = np.clip(0.5 * (1.0 + r_obs * rho), 0.0, 1.0 - 1e-15)
    hyp = special.hyp2f1(0.5, 0.5, float(n) - 0.5, z_arg)
    log_lik = (
        0.5 * (n - 1.0) * np.log(np.clip(1.0 - rho * rho, 1e-30, 1.0))
        + (0.5 - n) * np.log(np.clip(1.0 - r_obs * rho, 1e-30, 1.0))
        + np.log(np.clip(hyp, 1e-300, np.inf))
    )

    if alternative == "greater":
        mask = rho >= 0.0
    elif alternative == "less":
        mask = rho <= 0.0
    else:
        mask = np.ones_like(rho, dtype=bool)

    log_prior = np.where(mask, log_prior_unnorm, -np.inf)
    log_post = np.where(mask, log_prior_unnorm + log_lik, -np.inf)

    lp_max = float(np.max(log_prior[np.isfinite(log_prior)]))
    prior_raw = np.where(np.isfinite(log_prior), np.exp(log_prior - lp_max), 0.0)
    z_p = float(np.trapezoid(prior_raw, rho))
    prior_d = prior_raw / z_p if z_p > 0.0 else prior_raw

    lq_max = float(np.max(log_post[np.isfinite(log_post)]))
    post_raw = np.where(np.isfinite(log_post), np.exp(log_post - lq_max), 0.0)
    z_q = float(np.trapezoid(post_raw, rho))
    post_d = post_raw / z_q if z_q > 0.0 else post_raw

    # Exact density at 0 via interpolation near 0 (or analytic prior at 0)
    p0_full = float(_stretched_beta_pdf(np.array([0.0]), kappa)[0])
    p0 = p0_full * (2.0 if alternative in ("greater", "less") else 1.0)
    q0 = float(np.interp(0.0, rho, post_d))
    return prior_d, post_d, p0, q0


def _kendall_posterior_pdf(
    tau_grid: np.ndarray, tau_obs: float, n: int, kappa: float, alternative: str
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Stretched-beta prior & asymptotic normal likelihood posterior for Kendall's τ (van Doorn et al., 2018)."""
    prior_full = _stretched_beta_pdf(tau_grid, kappa)
    var_tau = 2.0 * (2.0 * n + 5.0) / (9.0 * n * (n - 1.0))
    # Approximate likelihood p(tau_obs | tau) via Fisher-transformed/asymptotic normal on tau (van Doorn et al., 2018)
    log_lik = -0.5 * ((tau_obs - tau_grid) ** 2) / var_tau
    if alternative == "greater":
        mask = tau_grid >= 0.0
    elif alternative == "less":
        mask = tau_grid <= 0.0
    else:
        mask = np.ones_like(tau_grid, dtype=bool)

    prior_m = np.where(mask, prior_full, 0.0)
    z_p = float(np.trapezoid(prior_m, tau_grid))
    prior_d = prior_m / z_p if z_p > 0.0 else prior_m

    lq = np.where(mask & (prior_full > 0.0), np.log(np.clip(prior_full, 1e-300, np.inf)) + log_lik, -np.inf)
    lq_max = float(np.max(lq[np.isfinite(lq)]))
    post_raw = np.where(np.isfinite(lq), np.exp(lq - lq_max), 0.0)
    z_q = float(np.trapezoid(post_raw, tau_grid))
    post_d = post_raw / z_q if z_q > 0.0 else post_raw

    p0_full = float(_stretched_beta_pdf(np.array([0.0]), kappa)[0])
    p0 = p0_full * (2.0 if alternative in ("greater", "less") else 1.0)
    q0 = float(np.interp(0.0, tau_grid, post_d))
    return prior_d, post_d, p0, q0


@jasp.step(cache="auto")
def _cor_bf_step(
    stat_obs: float,
    n: int,
    method: str,
    kappa: float,
    alternative: str,
    ci_level: float,
) -> dict[str, Any]:
    jb = import_jaspbayes("Summary Statistics Bayesian Correlation")
    alt_rs = norm_alt(alternative)
    pvals = p_value_from_cor(stat_obs, n, method)
    eff_stat = float(stat_obs)

    if method == "pearson":
        res = jb.pearson_bf_from_stat(eff_stat, int(n), kappa=float(kappa), alternative=alt_rs, ci_level=float(ci_level))
    elif method == "kendall":
        res = jb.kendall_bf_from_stat(eff_stat, int(n), kappa=float(kappa), alternative=alt_rs, ci_level=float(ci_level))
    else:
        # Spearman summary-stat latent-normal conversion r = 2 sin(pi * rho_s / 6)
        r_latent = max(-0.999999, min(0.999999, 2.0 * math.sin(math.pi * eff_stat / 6.0)))
        res = jb.pearson_bf_from_stat(r_latent, int(n), kappa=float(kappa), alternative=alt_rs, ci_level=float(ci_level))

    return {
        "n": int(n),
        "stat": eff_stat,
        "bf10": float(res["bf10"]),
        "bf01": float(res["bf01"]),
        "log_bf10": float(res["log_bf10"]),
        "post_median": float(res.get("post_median", float("nan"))),
        "ci_lower": float(res.get("ci_lower", float("nan"))),
        "ci_upper": float(res.get("ci_upper", float("nan"))),
        "ci_level": float(res.get("ci_level", ci_level)),
        "p_value": pvals[alternative],
    }


@jasp.step(cache="auto")
def _cor_robustness_step(
    stat_obs: float,
    n: int,
    method: str,
    alternative: str,
) -> dict[str, list[float]]:
    jb = import_jaspbayes("Summary Statistics Bayesian Correlation")
    alt_rs = norm_alt(alternative)
    kappas = jbayes.make_correlation_kappa_grid(50).tolist()
    if method == "kendall":
        res = jb.kendall_robustness_curve(float(stat_obs), int(n), kappas, alt_rs)
    elif method == "pearson":
        res = jb.pearson_robustness_curve(float(stat_obs), int(n), kappas, alt_rs)
    else:
        r_latent = max(-0.999999, min(0.999999, 2.0 * math.sin(math.pi * float(stat_obs) / 6.0)))
        res = jb.pearson_robustness_curve(r_latent, int(n), kappas, alt_rs)
    return {
        "rscale": [float(v) for v in res["rscale"]],
        "bf10": [float(v) for v in res["bf10"]],
        "log_bf10": [float(v) for v in res["log_bf10"]],
    }


@jasp.step(cache="auto")
def _cor_curves_step(
    stat_obs: float,
    n: int,
    method: str,
    kappa: float,
    alternative: str,
    n_points: int = 401,
) -> dict[str, Any]:
    grid = np.linspace(-0.999, 0.999, int(n_points))
    if method == "kendall":
        pr, po, p0, q0 = _kendall_posterior_pdf(grid, float(stat_obs), int(n), float(kappa), alternative)
    else:
        eff_r = (
            float(stat_obs)
            if method == "pearson"
            else max(-0.999999, min(0.999999, 2.0 * math.sin(math.pi * float(stat_obs) / 6.0)))
        )
        pr, po, p0, q0 = _pearson_posterior_pdf(grid, eff_r, int(n), float(kappa), alternative)
    return {
        "x": grid.tolist(),
        "prior_density": pr.tolist(),
        "posterior_density": po.tolist(),
        "prior_at_zero": float(p0),
        "posterior_at_zero": float(q0),
    }


@jasp.analysis(
    "SummaryStatsCorrelationBayesianPairs",
    options_model=SummaryStatsCorrelationOptions,
)
def summary_stats_correlation_bayesian_pairs(opts: SummaryStatsCorrelationOptions) -> jasp.Report:
    """Bayesian Correlation (Pearson's r, Kendall's τ, Spearman's ρ) from summary statistics."""
    report = jasp.Report()

    stat_obs = {"pearson": opts.r_obs, "kendall": opts.tau_obs, "spearman": opts.rho_s_obs}[opts.method]
    stat_label = {"pearson": "r", "kendall": "tau", "spearman": "rho"}[opts.method]
    bf_title = bf_header(opts.bayes_factor_type, alternative=opts.alternative)

    cols = [
        jasp.TableColumn(key="n", label="n", type="int"),
        jasp.TableColumn(key="stat", label=stat_label, type="number"),
        jasp.TableColumn(key="bf", label=bf_title, type="number"),
        jasp.TableColumn(key="p", label="p", type="pvalue"),
    ]
    if opts.ci:
        pct = int(round(opts.ci_level * 100))
        grp = f"{pct}% Credible interval"
        cols.extend(
            [
                jasp.TableColumn(key="lowerCi", label="Lower", type="number", overtitle=grp),
                jasp.TableColumn(key="upperCi", label="Upper", type="number", overtitle=grp),
            ]
        )

    if opts.n < 3:
        if opts.n > 0:
            report.callout("nTooSmall", "Sample size must be at least 3 for Bayesian correlation.", level="warning")
        report.table("corBayesTable", "Bayesian Correlation Table", columns=cols, rows=[])
        return report

    if abs(stat_obs) >= 1.0:
        report.callout("extremeCorr", "Correlation must lie strictly in (-1, 1).", level="warning")
        report.table("corBayesTable", "Bayesian Correlation Table", columns=cols, rows=[])
        return report

    res = _cor_bf_step(stat_obs, opts.n, opts.method, opts.prior_width, opts.alternative, opts.ci_level)
    bf_disp = recode_bf(res["bf10"], opts.bayes_factor_type, log_bf10=res["log_bf10"])

    row: dict[str, Any] = {
        "n": res["n"],
        "stat": res["stat"],
        "bf": bf_disp,
        "p": res["p_value"],
    }
    if opts.ci:
        row["lowerCi"] = res["ci_lower"]
        row["upperCi"] = res["ci_upper"]

    alt_note = None
    if opts.alternative == "greater":
        alt_note = "For all tests, the alternative hypothesis specifies that the correlation is positive."
    elif opts.alternative == "less":
        alt_note = "For all tests, the alternative hypothesis specifies that the correlation is negative."

    method_note = (
        "Spearman's rho from summary statistics uses the latent-normal Pearson transformation r = 2 sin(π ρₛ / 6)."
        if opts.method == "spearman"
        else None
    )
    cit_text = (
        CITATIONS["vanDoornEtAl2018"]
        if opts.method == "kendall"
        else f"{CITATIONS['LyEtAl2016']} {CITATIONS['LyEtAl2018']}"
    )
    notes = make_footnotes([alt_note, method_note, cit_text])
    report.table("corBayesTable", "Bayesian Correlation Table", columns=cols, rows=[row], footnotes=notes)

    hyp = norm_alt(opts.alternative)
    param_label = {"pearson": "Pearson's ρ", "kendall": "Kendall's τ", "spearman": "Spearman's ρₛ"}[opts.method]

    if opts.prior_posterior_plot:
        curves = _cor_curves_step(stat_obs, opts.n, opts.method, opts.prior_width, opts.alternative)
        # Match Savage-Dickey consistency: q(0)/p(0) = BF01
        p0 = float(curves["prior_at_zero"])
        q0 = p0 * float(res["bf01"]) if math.isfinite(res["bf01"]) and p0 > 0.0 else float(curves["posterior_at_zero"])
        chart = plot_prior_posterior_curve(
            curves["x"],
            curves["prior_density"],
            curves["posterior_density"],
            bf10=res["bf10"],
            log_bf10=res["log_bf10"],
            null_x=0.0,
            prior_at_null=p0,
            posterior_at_null=q0,
            median=res["post_median"],
            ci_lower=res["ci_lower"],
            ci_upper=res["ci_upper"],
            ci_level=res["ci_level"],
            parameter_label=param_label,
            hypothesis=hyp,
            bf_type=opts.bayes_factor_type,
            show_estimation_info=opts.prior_posterior_plot_additional_estimation_info,
            show_testing_info=opts.prior_posterior_plot_additional_testing_info,
        )
        report.plot("priorPosteriorPlot", "Prior and Posterior", chart)

    if opts.bf_robustness_plot:
        rob = _cor_robustness_step(stat_obs, opts.n, opts.method, opts.alternative)
        chart = jg.bf_robustness(
            rob["rscale"],
            rob["bf10"],
            log_bf10=rob["log_bf10"],
            user_rscale=float(opts.prior_width),
            user_bf10=res["bf10"],
            user_log_bf10=res["log_bf10"],
            hypothesis=hyp,
            bf_type=bf_plot_mode(opts.bayes_factor_type),
            show_max_bf=opts.bf_robustness_plot_additional_info,
            show_pizza=opts.bf_robustness_plot_additional_info,
        )
        report.plot("bfRobustnessPlot", "Bayes Factor Robustness Check", chart)

    return report
