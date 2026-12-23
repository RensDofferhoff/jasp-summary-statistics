"""General Bayesian Tests via exact 1D numerical integration (`SummaryStatsGeneralBayesianTests`)."""

from __future__ import annotations

import math
from typing import Any, Callable, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import integrate, stats

import jasp
import jasp_graphs as jg

from ._common import (
    CITATIONS,
    bf_header,
    make_footnotes,
    parse_formula_allow_inf,
    plot_single_curve_or_spike,
    recode_bf,
    safe_exp,
    unwrap_qml,
)

LikelihoodKind = Literal["normal", "t", "binomial", "nonCentralD", "nonCentralD2", "nonCentralT"]
PriorKind = Literal["spike", "normal", "t", "cauchy", "beta", "uniform"]


class PriorSpec(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    name: str = ""
    type: PriorKind = "normal"
    par_mean: Any = Field(default="0", alias="parMean")
    par_location: Any = Field(default="0", alias="parLocation")
    par_scale: Any = Field(default="1", alias="parScale")
    par_scale2: Any = Field(default="1", alias="parScale2")
    par_df: Any = Field(default="2", alias="parDf")
    par_alpha: Any = Field(default="1", alias="parAlpha")
    par_beta: Any = Field(default="1", alias="parBeta")
    par_a: Any = Field(default="0", alias="parA")
    par_b: Any = Field(default="1", alias="parB")
    truncation_lower: Any = Field(default="-Inf", alias="truncationLower")
    truncation_upper: Any = Field(default="Inf", alias="truncationUpper")

    @model_validator(mode="before")
    @classmethod
    def _unwrap(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = {k: unwrap_qml(v) for k, v in data.items()}
        if isinstance(out.get("name"), list):
            out["name"] = str(out["name"][0]) if out["name"] else ""
        elif out.get("name") is None:
            out["name"] = ""
        return out


class SummaryStatsGeneralBayesianTestsOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    likelihood: LikelihoodKind = "normal"
    data_mean: Any = Field(default="0", alias="dataMean")
    data_t: Any = Field(default="0", alias="dataT")
    data_d: Any = Field(default="0", alias="dataD")
    data_sd: Any = Field(default="1", alias="dataSd")
    data_df: int = Field(default=25, alias="dataDf", ge=1)
    data_successes: int = Field(default=5, alias="dataSuccesses", ge=0)
    data_observations: int = Field(default=10, alias="dataObservations", ge=1)
    data_observations_group1: int = Field(default=10, alias="dataObservationsGroup1", ge=1)
    data_observations_group2: int = Field(default=10, alias="dataObservationsGroup2", ge=1)

    null_type: PriorKind = Field(default="spike", alias="nullType")
    null_par_mean: Any = Field(default="0", alias="nullParMean")
    null_par_location: Any = Field(default="0", alias="nullParLocation")
    null_par_scale: Any = Field(default="1", alias="nullParScale")
    null_par_scale2: Any = Field(default="1", alias="nullParScale2")
    null_par_df: Any = Field(default="2", alias="nullParDf")
    null_par_alpha: Any = Field(default="1", alias="nullParAlpha")
    null_par_beta: Any = Field(default="1", alias="nullParBeta")
    null_par_a: Any = Field(default="0", alias="nullParA")
    null_par_b: Any = Field(default="1", alias="nullParB")
    null_truncation_lower: Any = Field(default="-Inf", alias="nullTruncationLower")
    null_truncation_upper: Any = Field(default="Inf", alias="nullTruncationUpper")

    priors_alt: list[PriorSpec] = Field(
        default_factory=lambda: [PriorSpec(type="normal")],
        alias="priorsAlt",
    )

    prior_plot: bool = Field(default=False, alias="priorPlot")
    prediction_plot: bool = Field(default=False, alias="predictionPlot")
    likelihood_plot: bool = Field(default=False, alias="likelihoodPlot")
    posterior_plot: bool = Field(default=False, alias="posteriorPlot")
    posterior_plot_prior: bool = Field(default=False, alias="posteriorPlotPrior")
    bayes_factor_type: jg.BFType = Field(default="BF10", alias="bayesFactorType")

    # Inner `ComponentsList` row-control names and commented-out QML control for strict check_qml_options coverage.
    par_a: Any = Field(default=None, alias="parA")
    par_alpha: Any = Field(default=None, alias="parAlpha")
    par_b: Any = Field(default=None, alias="parB")
    par_beta: Any = Field(default=None, alias="parBeta")
    par_df: Any = Field(default=None, alias="parDf")
    par_location: Any = Field(default=None, alias="parLocation")
    par_mean: Any = Field(default=None, alias="parMean")
    par_scale: Any = Field(default=None, alias="parScale")
    par_scale2: Any = Field(default=None, alias="parScale2")
    truncation_lower: Any = Field(default=None, alias="truncationLower")
    truncation_upper: Any = Field(default=None, alias="truncationUpper")
    alt_item_type: Any = Field(default=None, alias="type")
    prediction_plot_ratio: Any = Field(default=None, alias="predictionPlotRatio")

    @model_validator(mode="before")
    @classmethod
    def _unwrap(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = {k: unwrap_qml(v) for k, v in data.items()}
        if "priorsAlt" in out and isinstance(out["priorsAlt"], list):
            out["priorsAlt"] = [unwrap_qml(item) for item in out["priorsAlt"]]
        return out


def _fmt_num(x: float) -> str:
    if not math.isfinite(x):
        return "-Inf" if x < 0 else "Inf"
    if abs(x - round(x)) < 1e-12:
        return str(int(round(x)))
    return f"{x:g}"


def _resolve_prior(spec: dict[str, Any]) -> tuple[str, dict[str, float]]:
    """Parse a raw prior dict into canonical `(prior_type, numeric_params)`."""
    ptype = str(spec["type"])
    if ptype == "normal":
        params = {
            "mean": parse_formula_allow_inf(spec.get("parMean", "0"), 0.0, "parMean"),
            "sd": parse_formula_allow_inf(spec.get("parScale", "1"), 1.0, "parScale"),
            "lo": parse_formula_allow_inf(spec.get("truncationLower", "-Inf"), float("-inf"), "truncationLower"),
            "hi": parse_formula_allow_inf(spec.get("truncationUpper", "Inf"), float("inf"), "truncationUpper"),
        }
        if params["sd"] <= 0.0:
            raise ValueError("Normal prior scale (σ) must be positive.")
    elif ptype == "t":
        params = {
            "mean": parse_formula_allow_inf(spec.get("parMean", "0"), 0.0, "parMean"),
            "sd": parse_formula_allow_inf(spec.get("parScale", "1"), 1.0, "parScale"),
            "df": parse_formula_allow_inf(spec.get("parDf", "2"), 2.0, "parDf"),
            "lo": parse_formula_allow_inf(spec.get("truncationLower", "-Inf"), float("-inf"), "truncationLower"),
            "hi": parse_formula_allow_inf(spec.get("truncationUpper", "Inf"), float("inf"), "truncationUpper"),
        }
        if params["sd"] <= 0.0 or params["df"] <= 0.0:
            raise ValueError("Student-t prior scale and df must be positive.")
    elif ptype == "cauchy":
        params = {
            "location": parse_formula_allow_inf(spec.get("parLocation", "0"), 0.0, "parLocation"),
            "scale": parse_formula_allow_inf(spec.get("parScale2", "1"), 1.0, "parScale2"),
            "lo": parse_formula_allow_inf(spec.get("truncationLower", "-Inf"), float("-inf"), "truncationLower"),
            "hi": parse_formula_allow_inf(spec.get("truncationUpper", "Inf"), float("inf"), "truncationUpper"),
        }
        if params["scale"] <= 0.0:
            raise ValueError("Cauchy prior scale (θ) must be positive.")
    elif ptype == "beta":
        params = {
            "alpha": parse_formula_allow_inf(spec.get("parAlpha", "1"), 1.0, "parAlpha"),
            "beta": parse_formula_allow_inf(spec.get("parBeta", "1"), 1.0, "parBeta"),
            "lo": 0.0,
            "hi": 1.0,
        }
        if params["alpha"] <= 0.0 or params["beta"] <= 0.0:
            raise ValueError("Beta prior parameters α and β must be positive.")
    elif ptype == "uniform":
        params = {
            "a": parse_formula_allow_inf(spec.get("parA", "0"), 0.0, "parA"),
            "b": parse_formula_allow_inf(spec.get("parB", "1"), 1.0, "parB"),
        }
        if not (math.isfinite(params["a"]) and math.isfinite(params["b"]) and params["b"] > params["a"]):
            raise ValueError("Uniform prior bounds must be finite with b > a.")
        params["lo"] = params["a"]
        params["hi"] = params["b"]
    else:
        params = {
            "point": parse_formula_allow_inf(spec.get("parLocation", "0"), 0.0, "parLocation"),
        }
        if not math.isfinite(params["point"]):
            raise ValueError("Spike location (x₀) must be finite.")
    if ptype != "spike" and params["hi"] <= params["lo"]:
        raise ValueError("Prior upper truncation bound must exceed lower bound.")
    return ptype, params


def _prior_label(ptype: str, p: dict[str, float]) -> str:
    if ptype == "normal":
        base = f"Normal({_fmt_num(p['mean'])}, {_fmt_num(p['sd'])})"
        if math.isfinite(p["lo"]) or math.isfinite(p["hi"]):
            return f"{base}[{_fmt_num(p['lo'])},{_fmt_num(p['hi'])}]"
        return base
    if ptype == "t":
        base = f"Student-t({_fmt_num(p['mean'])}, {_fmt_num(p['sd'])}, {_fmt_num(p['df'])})"
        if math.isfinite(p["lo"]) or math.isfinite(p["hi"]):
            return f"{base}[{_fmt_num(p['lo'])},{_fmt_num(p['hi'])}]"
        return base
    if ptype == "cauchy":
        base = f"Cauchy({_fmt_num(p['location'])}, {_fmt_num(p['scale'])})"
        if math.isfinite(p["lo"]) or math.isfinite(p["hi"]):
            return f"{base}[{_fmt_num(p['lo'])},{_fmt_num(p['hi'])}]"
        return base
    if ptype == "beta":
        return f"Beta({_fmt_num(p['alpha'])}, {_fmt_num(p['beta'])})"
    if ptype == "uniform":
        return f"Uniform({_fmt_num(p['a'])}, {_fmt_num(p['b'])})"
    return f"Spike({_fmt_num(p['point'])})"


def _prior_pdf_fn(ptype: str, p: dict[str, float]) -> Callable[[float], float]:
    if ptype == "normal":
        mu, sd, lo, hi = p["mean"], p["sd"], p["lo"], p["hi"]
        z = float(stats.norm.cdf(hi, loc=mu, scale=sd) - stats.norm.cdf(lo, loc=mu, scale=sd))
        if z <= 0.0:
            raise ValueError("Normal truncation interval has zero probability mass.")
        return lambda th: float(stats.norm.pdf(th, loc=mu, scale=sd) / z) if lo <= th <= hi else 0.0
    if ptype == "t":
        mu, sd, df, lo, hi = p["mean"], p["sd"], p["df"], p["lo"], p["hi"]
        z = float(stats.t.cdf(hi, df, loc=mu, scale=sd) - stats.t.cdf(lo, df, loc=mu, scale=sd))
        if z <= 0.0:
            raise ValueError("Student-t truncation interval has zero probability mass.")
        return lambda th: float(stats.t.pdf(th, df, loc=mu, scale=sd) / z) if lo <= th <= hi else 0.0
    if ptype == "cauchy":
        loc, sc, lo, hi = p["location"], p["scale"], p["lo"], p["hi"]
        z = float(stats.cauchy.cdf(hi, loc=loc, scale=sc) - stats.cauchy.cdf(lo, loc=loc, scale=sc))
        if z <= 0.0:
            raise ValueError("Cauchy truncation interval has zero probability mass.")
        return lambda th: float(stats.cauchy.pdf(th, loc=loc, scale=sc) / z) if lo <= th <= hi else 0.0
    if ptype == "beta":
        a, b = p["alpha"], p["beta"]
        return lambda th: float(stats.beta.pdf(th, a, b)) if 0.0 <= th <= 1.0 else 0.0
    if ptype == "uniform":
        a, b = p["a"], p["b"]
        inv_w = 1.0 / (b - a)
        return lambda th: inv_w if a <= th <= b else 0.0
    return lambda th: 0.0


def _prior_plot_range(ptype: str, p: dict[str, float]) -> tuple[float, float]:
    if ptype == "spike":
        x0 = p["point"]
        return (x0 - 0.5, x0 + 0.5)
    if ptype == "beta":
        return (0.0, 1.0)
    if ptype == "uniform":
        return (p["a"], p["b"])
    if ptype == "normal":
        lo, hi = p["mean"] - 3.5 * p["sd"], p["mean"] + 3.5 * p["sd"]
    elif ptype == "t":
        lo, hi = p["mean"] - 4.5 * p["sd"], p["mean"] + 4.5 * p["sd"]
    else:
        lo, hi = p["location"] - 6.0 * p["scale"], p["location"] + 6.0 * p["scale"]
    if math.isfinite(p["lo"]):
        lo = max(lo, p["lo"])
    if math.isfinite(p["hi"]):
        hi = min(hi, p["hi"])
    if hi <= lo:
        hi = lo + 1.0
    return (float(lo), float(hi))


def _likelihood_fn(lik_kind: str, lparams: dict[str, float]) -> Callable[[float], float]:
    if lik_kind == "normal":
        m, s = lparams["mean"], lparams["sd"]
        return lambda th: float(stats.norm.pdf(m, loc=th, scale=s))
    if lik_kind == "t":
        m, s, df = lparams["mean"], lparams["sd"], lparams["df"]
        return lambda th: float(stats.t.pdf(m, df=df, loc=th, scale=s))
    if lik_kind == "binomial":
        k, n = int(round(lparams["successes"])), int(round(lparams["trials"]))
        return lambda th: float(stats.binom.pmf(k, n, th)) if 0.0 <= th <= 1.0 else 0.0
    if lik_kind == "nonCentralT":
        t_obs, df = lparams["t"], lparams["df"]
        return lambda th: float(stats.nct.pdf(t_obs, df=df, nc=th))
    if lik_kind == "nonCentralD":
        d_obs, n = lparams["d"], lparams["n"]
        rt_n = math.sqrt(n)
        df = n - 1.0
        return lambda d: float(stats.nct.pdf(d_obs * rt_n, df=df, nc=d * rt_n) * rt_n)
    # nonCentralD2
    d_obs, n1, n2 = lparams["d"], lparams["n1"], lparams["n2"]
    n_eff = (n1 * n2) / (n1 + n2)
    rt_n = math.sqrt(n_eff)
    df = n1 + n2 - 2.0
    return lambda d: float(stats.nct.pdf(d_obs * rt_n, df=df, nc=d * rt_n) * rt_n)


def _likelihood_at_obs_fn(lik_kind: str, lparams: dict[str, float]) -> Callable[[float, float], float]:
    """Return `p(y_obs | theta)` for prior predictive plotting."""
    if lik_kind == "normal":
        s = lparams["sd"]
        return lambda y, th: float(stats.norm.pdf(y, loc=th, scale=s))
    if lik_kind == "t":
        s, df = lparams["sd"], lparams["df"]
        return lambda y, th: float(stats.t.pdf(y, df=df, loc=th, scale=s))
    if lik_kind == "binomial":
        n = int(round(lparams["trials"]))
        return lambda k, th: float(stats.binom.pmf(int(round(k)), n, th)) if 0.0 <= th <= 1.0 else 0.0
    if lik_kind == "nonCentralT":
        df = lparams["df"]
        return lambda t_v, th: float(stats.nct.pdf(t_v, df=df, nc=th))
    if lik_kind == "nonCentralD":
        n = lparams["n"]
        rt_n = math.sqrt(n)
        df = n - 1.0
        return lambda d_v, d: float(stats.nct.pdf(d_v * rt_n, df=df, nc=d * rt_n) * rt_n)
    n1, n2 = lparams["n1"], lparams["n2"]
    n_eff = (n1 * n2) / (n1 + n2)
    rt_n = math.sqrt(n_eff)
    df = n1 + n2 - 2.0
    return lambda d_v, d: float(stats.nct.pdf(d_v * rt_n, df=df, nc=d * rt_n) * rt_n)


def _integration_bounds(lik_kind: str, ptype: str, p: dict[str, float]) -> tuple[float, float]:
    lo, hi = float(p["lo"]), float(p["hi"])
    if lik_kind == "binomial":
        lo = max(0.0, lo)
        hi = min(1.0, hi)
    return lo, hi


def _likelihood_obs_and_range(lik_kind: str, lparams: dict[str, float]) -> tuple[float, tuple[float, float]]:
    if lik_kind == "normal":
        m, s = lparams["mean"], lparams["sd"]
        return m, (m - 4.0 * s, m + 4.0 * s)
    if lik_kind == "t":
        m, s = lparams["mean"], lparams["sd"]
        return m, (m - 5.0 * s, m + 5.0 * s)
    if lik_kind == "binomial":
        return float(lparams["successes"]), (0.0, 1.0)
    if lik_kind == "nonCentralT":
        t_obs = lparams["t"]
        return t_obs, (t_obs - 4.5, t_obs + 4.5)
    if lik_kind == "nonCentralD":
        d_obs, n = lparams["d"], lparams["n"]
        se = max(1.0 / math.sqrt(n), 0.25)
        return d_obs, (d_obs - 4.0 * se, d_obs + 4.0 * se)
    d_obs, n1, n2 = lparams["d"], lparams["n1"], lparams["n2"]
    n_eff = (n1 * n2) / (n1 + n2)
    se = max(1.0 / math.sqrt(n_eff), 0.25)
    return d_obs, (d_obs - 4.0 * se, d_obs + 4.0 * se)


@jasp.step(cache="auto")
def _gbt_marginal_step(
    lik_kind: str,
    lparams: dict[str, float],
    ptype: str,
    pparams: dict[str, float],
) -> float:
    """Granular cached 1D marginal likelihood `m(y) = ∫ p(y | θ) π(θ) dθ` for a single `(likelihood, prior)`."""
    lik_fn = _likelihood_fn(lik_kind, lparams)
    if ptype == "spike":
        val = float(lik_fn(pparams["point"]))
        return val
    lo, hi = _integration_bounds(lik_kind, ptype, pparams)
    if hi <= lo:
        return 0.0
    pr_fn = _prior_pdf_fn(ptype, pparams)
    val, _ = integrate.quad(
        lambda th: lik_fn(th) * pr_fn(th),
        lo,
        hi,
        epsabs=1e-12,
        epsrel=1e-9,
        limit=200,
    )
    return float(max(val, 0.0))


@jasp.step(cache="auto")
def _gbt_posterior_curve_step(
    lik_kind: str,
    lparams: dict[str, float],
    ptype: str,
    pparams: dict[str, float],
    marginal: float,
    n_points: int = 201,
) -> dict[str, Any]:
    if ptype == "spike":
        return {"spike_x": float(pparams["point"])}
    lo_r, hi_r = _prior_plot_range(ptype, pparams)
    if lik_kind == "binomial":
        lo_r, hi_r = 0.0, 1.0
    grid = np.linspace(lo_r, hi_r, int(n_points))
    # Nudge endpoints slightly inside (0,1) for beta with shape < 1
    eval_g = np.clip(grid, 1e-6, 1.0 - 1e-6) if ptype == "beta" else grid
    pr_fn = _prior_pdf_fn(ptype, pparams)
    lik_fn = _likelihood_fn(lik_kind, lparams)
    pr_y = np.array([pr_fn(float(th)) for th in eval_g], dtype=np.float64)
    if marginal > 0.0 and math.isfinite(marginal):
        po_y = np.array([lik_fn(float(th)) * float(py) / marginal for th, py in zip(eval_g, pr_y)], dtype=np.float64)
    else:
        po_y = np.zeros_like(pr_y)
    return {"x": grid.tolist(), "prior_y": pr_y.tolist(), "posterior_y": po_y.tolist()}


@jasp.step(cache="auto")
def _gbt_prediction_curve_step(
    lik_kind: str,
    lparams: dict[str, float],
    ptype: str,
    pparams: dict[str, float],
) -> dict[str, Any]:
    obs, lik_range = _likelihood_obs_and_range(lik_kind, lparams)
    pred_fn = _likelihood_at_obs_fn(lik_kind, lparams)

    def marginal_at_y(y_val: float) -> float:
        if ptype == "spike":
            return pred_fn(y_val, pparams["point"])
        lo, hi = _integration_bounds(lik_kind, ptype, pparams)
        if hi <= lo:
            return 0.0
        pr_fn = _prior_pdf_fn(ptype, pparams)
        val, _ = integrate.quad(
            lambda th: pred_fn(y_val, th) * pr_fn(th),
            lo,
            hi,
            epsabs=1e-9,
            epsrel=1e-6,
            limit=120,
        )
        return float(max(val, 0.0))

    if lik_kind == "binomial":
        n_tr = int(round(lparams["trials"]))
        xs = [float(k) for k in range(n_tr + 1)]
        ys = [marginal_at_y(k) for k in xs]
        return {"x": xs, "y": ys, "obs_x": float(obs), "obs_y": marginal_at_y(obs), "discrete": True}

    pr_lo, pr_hi = _prior_plot_range(ptype, pparams)
    span = max(pr_hi - pr_lo, lik_range[1] - lik_range[0], 2.0)
    lo = min(pr_lo, lik_range[0]) - 0.1 * span
    hi = max(pr_hi, lik_range[1]) + 0.1 * span
    grid = np.linspace(lo, hi, 81)
    ys = [marginal_at_y(float(yv)) for yv in grid]
    return {"x": grid.tolist(), "y": ys, "obs_x": float(obs), "obs_y": marginal_at_y(obs), "discrete": False}


@jasp.analysis(
    "SummaryStatsGeneralBayesianTests",
    options_model=SummaryStatsGeneralBayesianTestsOptions,
)
def summary_stats_general_bayesian_tests(
    opts: SummaryStatsGeneralBayesianTestsOptions,
) -> jasp.Report:
    """General Bayesian Tests comparing arbitrary priors across 6 likelihood families."""
    report = jasp.Report()

    try:
        lk = opts.likelihood
        if lk == "normal":
            lparams = {
                "mean": parse_formula_allow_inf(opts.data_mean, 0.0, "dataMean"),
                "sd": parse_formula_allow_inf(opts.data_sd, 1.0, "dataSd"),
            }
            if lparams["sd"] <= 0.0:
                raise ValueError("Normal likelihood SE must be positive.")
        elif lk == "t":
            lparams = {
                "mean": parse_formula_allow_inf(opts.data_mean, 0.0, "dataMean"),
                "sd": parse_formula_allow_inf(opts.data_sd, 1.0, "dataSd"),
                "df": float(opts.data_df),
            }
            if lparams["sd"] <= 0.0:
                raise ValueError("Student-t likelihood SE must be positive.")
        elif lk == "binomial":
            if opts.data_successes > opts.data_observations:
                raise ValueError("Successes cannot exceed observations.")
            lparams = {
                "successes": float(opts.data_successes),
                "trials": float(opts.data_observations),
            }
        elif lk == "nonCentralT":
            lparams = {
                "t": parse_formula_allow_inf(opts.data_t, 0.0, "dataT"),
                "df": float(opts.data_df),
            }
        elif lk == "nonCentralD":
            lparams = {
                "d": parse_formula_allow_inf(opts.data_d, 0.0, "dataD"),
                "n": float(opts.data_observations),
            }
            if lparams["n"] < 2.0:
                raise ValueError("Observations (n) must be at least 2 for non-central d.")
        else:
            lparams = {
                "d": parse_formula_allow_inf(opts.data_d, 0.0, "dataD"),
                "n1": float(opts.data_observations_group1),
                "n2": float(opts.data_observations_group2),
            }
            if lparams["n1"] < 1.0 or lparams["n2"] < 1.0 or (lparams["n1"] + lparams["n2"]) < 3.0:
                raise ValueError("Group sample sizes must sum to at least 3 for non-central d2.")

        null_raw = {
            "type": opts.null_type,
            "parMean": opts.null_par_mean,
            "parLocation": opts.null_par_location,
            "parScale": opts.null_par_scale,
            "parScale2": opts.null_par_scale2,
            "parDf": opts.null_par_df,
            "parAlpha": opts.null_par_alpha,
            "parBeta": opts.null_par_beta,
            "parA": opts.null_par_a,
            "parB": opts.null_par_b,
            "truncationLower": opts.null_truncation_lower,
            "truncationUpper": opts.null_truncation_upper,
        }
        null_type, null_params = _resolve_prior(null_raw)
        alt_specs: list[tuple[str, dict[str, float]]] = [
            _resolve_prior(a.model_dump(by_alias=True)) for a in opts.priors_alt
        ]
    except Exception as exc:
        report.callout("invalidSpec", f"Invalid specification: {exc}", level="warning")
        return report

    null_label = _prior_label(null_type, null_params)
    m0 = _gbt_marginal_step(lk, lparams, null_type, null_params)

    bf_title = bf_header(opts.bayes_factor_type, alternative="twoSided")
    rows: list[dict[str, Any]] = []
    alt_marginals: list[float] = []
    for a_type, a_params in alt_specs:
        # Loop outside @jasp.step so editing one alternative never invalidates siblings or null
        m1 = _gbt_marginal_step(lk, lparams, a_type, a_params)
        alt_marginals.append(m1)
        if m0 > 0.0 and math.isfinite(m0) and math.isfinite(m1):
            bf10 = m1 / m0
            log_bf10 = math.log(bf10) if bf10 > 0.0 else float("-inf")
        else:
            bf10 = float("nan")
            log_bf10 = float("nan")
        rows.append(
            {
                "prior": _prior_label(a_type, a_params),
                "bf": recode_bf(bf10, opts.bayes_factor_type, log_bf10=log_bf10),
            }
        )

    notes_raw: list[str | None] = [f"Compared to {null_label}."]
    if lk == "normal":
        notes_raw.append("The variance parameter of the normal distribution is assumed to be known.")
    notes_raw.append(CITATIONS["Dienes2014"])

    report.table(
        "summaryTable",
        "Model Summary",
        columns=[
            jasp.TableColumn(key="prior", label="Prior", type="string"),
            jasp.TableColumn(key="bf", label=bf_title, type="number"),
        ],
        rows=rows,
        footnotes=make_footnotes(notes_raw),
    )

    if opts.prior_plot:
        if null_type == "spike":
            chart_n = plot_single_curve_or_spike(
                None, None, spike_x=null_params["point"], x_label="θ", y_label="P(θ)",
                x_domain=(0.0, 1.0) if lk == "binomial" else None,
            )
        else:
            lo_r, hi_r = _prior_plot_range(null_type, null_params)
            if lk == "binomial":
                lo_r, hi_r = 0.0, 1.0
            gx = np.linspace(lo_r, hi_r, 201)
            ex = np.clip(gx, 1e-6, 1.0 - 1e-6) if null_type == "beta" else gx
            pfn = _prior_pdf_fn(null_type, null_params)
            chart_n = plot_single_curve_or_spike(
                gx, [pfn(float(v)) for v in ex], x_label="θ", y_label="P(θ)",
                x_domain=(0.0, 1.0) if lk == "binomial" else (lo_r, hi_r),
            )
        report.plot("priorsPlot/priorNullPlot", f"Prior: Null hypothesis ({null_label})", chart_n)

        for idx, (a_type, a_params) in enumerate(alt_specs, start=1):
            a_lbl = _prior_label(a_type, a_params)
            if a_type == "spike":
                chart_a = plot_single_curve_or_spike(
                    None, None, spike_x=a_params["point"], x_label="θ", y_label="P(θ)",
                    x_domain=(0.0, 1.0) if lk == "binomial" else None,
                )
            else:
                lo_r, hi_r = _prior_plot_range(a_type, a_params)
                if lk == "binomial":
                    lo_r, hi_r = 0.0, 1.0
                gx = np.linspace(lo_r, hi_r, 201)
                ex = np.clip(gx, 1e-6, 1.0 - 1e-6) if a_type == "beta" else gx
                pfn = _prior_pdf_fn(a_type, a_params)
                chart_a = plot_single_curve_or_spike(
                    gx, [pfn(float(v)) for v in ex], x_label="θ", y_label="P(θ)",
                    x_domain=(0.0, 1.0) if lk == "binomial" else (lo_r, hi_r),
                )
            report.plot(f"priorsPlot/priorAltPlot{idx}", f"Prior: {a_lbl}", chart_a)

    if opts.prediction_plot:
        pred_n = _gbt_prediction_curve_step(lk, lparams, null_type, null_params)
        report.plot(
            "predictionsPlot/predictionsNullPlot",
            f"Prior Prediction: Null hypothesis ({null_label})",
            plot_single_curve_or_spike(
                pred_n["x"],
                pred_n["y"],
                x_label="Outcome",
                y_label="Marginal probability",
                discrete_points=bool(pred_n["discrete"]),
                highlight_xy=(pred_n["obs_x"], pred_n["obs_y"]),
            ),
        )
        for idx, (a_type, a_params) in enumerate(alt_specs, start=1):
            a_lbl = _prior_label(a_type, a_params)
            pred_a = _gbt_prediction_curve_step(lk, lparams, a_type, a_params)
            report.plot(
                f"predictionsPlot/predictionsAltPlot{idx}",
                f"Prior Prediction: {a_lbl}",
                plot_single_curve_or_spike(
                    pred_a["x"],
                    pred_a["y"],
                    x_label="Outcome",
                    y_label="Marginal probability",
                    discrete_points=bool(pred_a["discrete"]),
                    highlight_xy=(pred_a["obs_x"], pred_a["obs_y"]),
                ),
            )

    if opts.likelihood_plot:
        _, lik_range = _likelihood_obs_and_range(lk, lparams)
        gx = np.linspace(lik_range[0], lik_range[1], 201)
        lfn = _likelihood_fn(lk, lparams)
        report.plot(
            "likelihoodPlot",
            "Likelihood",
            plot_single_curve_or_spike(
                gx,
                [lfn(float(v)) for v in gx],
                x_label="θ",
                y_label="P(Outcome)",
                x_domain=lik_range,
            ),
        )

    if opts.posterior_plot:
        po_n = _gbt_posterior_curve_step(lk, lparams, null_type, null_params, m0)
        if "spike_x" in po_n:
            ch_n = plot_single_curve_or_spike(
                None, None, spike_x=po_n["spike_x"], x_label="θ", y_label="Probability",
                x_domain=(0.0, 1.0) if lk == "binomial" else None,
            )
        else:
            ch_n = plot_single_curve_or_spike(
                po_n["x"],
                po_n["posterior_y"],
                prior_x=po_n["x"] if opts.posterior_plot_prior else None,
                prior_y=po_n["prior_y"] if opts.posterior_plot_prior else None,
                x_label="θ",
                y_label="P(θ | Data)",
            )
        report.plot(
            "posteriorsPlot/posteriorNullPlot",
            f"Posterior: Null hypothesis ({null_label})",
            ch_n,
        )

        for idx, ((a_type, a_params), m1) in enumerate(zip(alt_specs, alt_marginals), start=1):
            a_lbl = _prior_label(a_type, a_params)
            po_a = _gbt_posterior_curve_step(lk, lparams, a_type, a_params, m1)
            if "spike_x" in po_a:
                ch_a = plot_single_curve_or_spike(
                    None, None, spike_x=po_a["spike_x"], x_label="θ", y_label="Probability",
                    x_domain=(0.0, 1.0) if lk == "binomial" else None,
                )
            else:
                ch_a = plot_single_curve_or_spike(
                    po_a["x"],
                    po_a["posterior_y"],
                    prior_x=po_a["x"] if opts.posterior_plot_prior else None,
                    prior_y=po_a["prior_y"] if opts.posterior_plot_prior else None,
                    x_label="θ",
                    y_label="P(θ | Data)",
                )
            report.plot(
                f"posteriorsPlot/posteriorAltPlot{idx}",
                f"Posterior: {a_lbl}",
                ch_a,
            )

    return report
