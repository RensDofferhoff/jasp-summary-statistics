"""Shared QML coercion, formula parsing, BF helpers, p-values, and plot helpers."""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence

import altair as alt
import numpy as np
import polars as pl
from scipy import stats

import jasp
import jasp_bayes as jbayes
import jasp_graphs as jg

AlternativeQML = Literal["twoSided", "greater", "less"]

CITATIONS: dict[str, str] = {
    "GronauEtAl2017": (
        "Gronau, Q. F., Ly, A., & Wagenmakers, E.-J. (2017). "
        "Informed Bayesian T-Tests. The American Statistician."
    ),
    "Haldane1932": (
        "Haldane, J. B. S. (1932). A note on inverse probability. "
        "Mathematical Proceedings of the Cambridge Philosophical Society, 28, 55-61."
    ),
    "Jeffreys1961": (
        "Jeffreys, H. (1961). Theory of Probability. Oxford, Oxford University Press."
    ),
    "LiangEtAl2008": (
        "Liang, F., Paulo, R., Molina, G., Clyde, M. A., & Berger, J. O. (2008). "
        "Mixtures of g-priors for Bayesian Variable Selection. "
        "Journal of the American Statistical Association, 103, 410-423."
    ),
    "LyEtAl2016": (
        "Ly, A., Verhagen, A. J., & Wagenmakers, E.-J. (2016). "
        "Harold Jeffreys's Default Bayes Factor Hypothesis Tests: Explanation, Extension, "
        "and Application in Psychology. Journal of Mathematical Psychology, 72, 19-32."
    ),
    "LyEtAl2018": (
        "Ly, A., Marsman, M., & Wagenmakers, E.-J. (2018). "
        "Analytic Posteriors for Pearson's Correlation Coefficient. "
        "Statistica Neerlandica, 72(1), 4-13."
    ),
    "MoreyRouder2015": (
        "Morey, R. D., & Rouder, J. N. (2015). "
        "BayesFactor (Version 0.9.11-3) [Computer software]."
    ),
    "OHaganForster2004": (
        "O'Hagan, A., & Forster, J. (2004). "
        "Kendall's advanced theory of statistics vol. 2B: Bayesian inference (2nd ed.). "
        "London: Arnold."
    ),
    "RouderEtAl2009": (
        "Rouder, J. N., Speckman, P. L., Sun, D., Morey, R. D., & Iverson, G. (2009). "
        "Bayesian t tests for accepting and rejecting the null hypothesis. "
        "Psychonomic Bulletin & Review, 16, 225-237."
    ),
    "RouderMorey2012": (
        "Rouder, J. N., & Morey, R. D. (2012). "
        "Default Bayes factors for model selection in regression. "
        "Multivariate Behavioral Research, 47, 877-903."
    ),
    "vanDoornEtAl2018": (
        "van Doorn, J. B., Ly, A., Marsman, M., & Wagenmakers, E.-J. (2018). "
        "Bayesian Inference for Kendall's Rank Correlation Coefficient. "
        "The American Statistician, 72(4), 303-308."
    ),
    "Dienes2014": (
        "Dienes, Z. (2014). Using Bayes to get the most out of non-significant results. "
        "Frontiers in Psychology, 5, 781."
    ),
    "BartosEtAl2022": (
        "Bartoš, F., Pawel, S., & Wagenmakers, E.-J. (2022). "
        "When Evidence and Significance Collide. arXiv Preprint."
    ),
    "SpiegelhalterEtAl2004": (
        "Spiegelhalter, D. J., Abrams, K. R., & Myles, J. P. (2004). "
        "Bayesian approaches to clinical trials and health-care evaluation. John Wiley & Sons."
    ),
}


def import_jaspbayes(context: str = "Summary Statistics") -> Any:
    return jbayes.import_jaspbayes(context)


def unwrap_qml(val: Any) -> Any:
    if isinstance(val, dict):
        if "$jaspFloat" in val and len(val) == 1:
            tag = str(val["$jaspFloat"]).strip().lower()
            if tag in ("inf", "+inf", "infinity", "+infinity"):
                return float("inf")
            if tag in ("-inf", "-infinity"):
                return float("-inf")
            if tag == "nan":
                return float("nan")
        if "value" in val and ("types" in val or "optionKey" in val):
            return val["value"]
    return val


def coerce_str(val: Any, default: str = "") -> str:
    v = unwrap_qml(val)
    if v is None:
        return default
    if isinstance(v, list):
        return str(unwrap_qml(v[0])) if v else default
    return str(v)


def normalize_ci_level(val: Any, default: float = 0.95) -> float:
    v = unwrap_qml(val)
    if isinstance(v, (int, float)):
        fv = float(v)
        if 1.0 < fv <= 100.0:
            return fv / 100.0
        if 0.0 < fv < 1.0:
            return fv
    return default


def parse_formula(val: Any, default: float, name: str = "value") -> float:
    """Safely evaluate a QML `FormulaField` expression via `jasp.parse_formula_num`."""
    v = unwrap_qml(val)
    if isinstance(v, bool):
        raise ValueError(f"Option '{name}' must be numeric, got boolean.")
    if isinstance(v, (int, float)):
        return float(v)
    return float(jasp.parse_formula_num(v, default, name))


def parse_formula_allow_inf(val: Any, default: float, name: str = "value") -> float:
    """Evaluate a QML `FormulaField` allowing `-Inf`, `Inf`, `±∞`, `pi`, R math expressions."""
    v = unwrap_qml(val)
    if isinstance(v, list):
        v = unwrap_qml(v[0]) if v else None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    if v is None:
        return float(default)
    s = str(v).strip().replace("\u2212", "-")
    if not s:
        return float(default)
    sl = s.lower()
    if sl in ("inf", "+inf", "infinity", "+infinity", "∞", "+∞"):
        return float("inf")
    if sl in ("-inf", "-infinity", "-∞"):
        return float("-inf")
    try:
        vals = jasp.eval_formula(s)
    except ValueError as exc:
        raise ValueError(f"Invalid expression for '{name}': {s!r} ({exc})") from exc
    if len(vals) != 1:
        raise ValueError(f"Option '{name}' must evaluate to a single number, got {s!r}.")
    return float(vals[0])


def raw_formula_str(val: Any, parsed: float) -> str:
    return str(jasp.raw_formula_str(unwrap_qml(val), parsed))


def parse_formula_list(expr: str) -> list[float]:
    """Parse a comma-separated list of scalar R-style expressions (e.g. `'1/100, 1/3, 1, 3'`)."""
    parts = [p.strip() for p in str(expr).split(",")]
    if not parts or any(not p for p in parts):
        raise ValueError("Bayes factor contours breaks could not be parsed into numbers.")
    out: list[float] = []
    for p in parts:
        vals = jasp.eval_formula(p)
        if len(vals) != 1 or not math.isfinite(vals[0]):
            raise ValueError(
                f"Bayes factor contours breaks could not be parsed into numbers: {p!r}."
            )
        out.append(float(vals[0]))
    return out


def safe_exp(x: float) -> float:
    return jbayes.safe_exp(x)


def bf_header(bf_type: jg.BFType | str, alternative: str = "twoSided") -> str:
    return jbayes.bf_header(bf_type, alternative=alternative)


def recode_bf(
    bf10: float,
    bf_type: jg.BFType | str,
    *,
    log_bf10: float | None = None,
) -> float:
    return jbayes.recode_bf(bf10, bf_type, log_bf10=log_bf10)


def bf_plot_mode(bf_type: jg.BFType | str) -> jg.BFType:
    """Plots never display LogBF10 (matches Classic JASP pie-chart rule)."""
    return "BF01" if bf_type == "BF01" else "BF10"


def norm_alt(alternative: str) -> jg.Hypothesis:
    return jbayes.normalize_hypothesis(alternative)


def clean_num(x: float | None) -> float | None:
    if x is None:
        return None
    fv = float(x)
    if math.isnan(fv):
        return float("nan")
    return fv


def p_value_from_t(t_stat: float, df: float) -> dict[str, float]:
    if not math.isfinite(df) or df <= 0.0:
        return {"twoSided": float("nan"), "greater": float("nan"), "less": float("nan")}
    if math.isnan(t_stat):
        return {"twoSided": float("nan"), "greater": float("nan"), "less": float("nan")}
    return {
        "twoSided": float(2.0 * stats.t.sf(abs(t_stat), df=df)),
        "greater": float(stats.t.sf(t_stat, df=df)),
        "less": float(stats.t.cdf(t_stat, df=df)),
    }


def _kendall_exact_pmf(n: int) -> np.ndarray:
    """Exact null PMF of the number of inversions `I` in a random permutation of size `n`."""
    # Convolve uniform {0, ..., k-1} for k = 2..n
    pmf = np.array([1.0], dtype=np.float64)
    for k in range(2, n + 1):
        new_pmf = np.zeros(len(pmf) + k - 1, dtype=np.float64)
        # Prefix sum sliding window for O(M) convolution per step
        cs = np.concatenate([[0.0], np.cumsum(pmf)])
        for idx in range(len(new_pmf)):
            lo = max(0, idx - k + 1)
            hi = min(len(pmf), idx + 1)
            new_pmf[idx] = (cs[hi] - cs[lo]) / float(k)
        pmf = new_pmf
    return pmf


def p_value_from_cor(stat_obs: float, n: int, method: str) -> dict[str, float | None]:
    """Compute exact/asymptotic p-values matching Classic `bstats::pValueFromCor`."""
    if n <= 2 or not math.isfinite(stat_obs):
        return {"twoSided": None, "greater": None, "less": None}

    if method == "pearson":
        if stat_obs >= 1.0:
            return {"twoSided": 0.0, "greater": 0.0, "less": 1.0}
        if stat_obs <= -1.0:
            return {"twoSided": 0.0, "greater": 1.0, "less": 0.0}
        df = n - 2
        t_val = stat_obs * math.sqrt(df / (1.0 - stat_obs * stat_obs))
        return p_value_from_t(t_val, df)

    if method == "kendall":
        if n < 50:
            max_pairs = n * (n - 1) // 2
            # tau = 1 - 2*I / max_pairs  =>  I <= floor(max_pairs * (1 - tau) / 2)
            # Note: lower tail P(T <= tau) = P(I >= ceil(max_pairs * (1 - tau) / 2))
            pmf = _kendall_exact_pmf(n)
            # Exact CDF of score S = max_pairs - 2*I indexed by c = max_pairs - I
            # Wait: S <= tau * max_pairs <=> max_pairs - 2*I <= tau * max_pairs
            # <=> I >= max_pairs * (1 - tau) / 2
            i_ge_tau = max(0, min(max_pairs + 1, int(math.ceil(max_pairs * (1.0 - stat_obs) / 2.0 - 1e-12))))
            i_le_tau = max(-1, min(max_pairs, int(math.floor(max_pairs * (1.0 - stat_obs) / 2.0 + 1e-12))))
            p_less = float(np.sum(pmf[i_ge_tau:])) if i_ge_tau <= max_pairs else 0.0
            p_greater = float(np.sum(pmf[: i_le_tau + 1])) if i_le_tau >= 0 else 0.0
            abs_tau = abs(stat_obs)
            i_ge_abs = max(0, min(max_pairs + 1, int(math.ceil(max_pairs * (1.0 - abs_tau) / 2.0 - 1e-12))))
            # P(|T| >= abs_tau) = 2 * P(T <= -abs_tau), capped at 1.0
            p_tail_abs = float(np.sum(pmf[max(0, min(max_pairs + 1, int(math.ceil(max_pairs * (1.0 + abs_tau) / 2.0 - 1e-12)))):]))
            p_two = min(1.0, 2.0 * p_tail_abs) if i_ge_abs <= max_pairs else 1.0
            return {"twoSided": p_two, "greater": p_greater, "less": p_less}
        sd = math.sqrt(2.0 * (2.0 * n + 5.0) / (9.0 * n * (n - 1.0)))
        z = stat_obs / sd
        return {
            "twoSided": float(2.0 * stats.norm.cdf(-abs(z))),
            "greater": float(stats.norm.sf(z)),
            "less": float(stats.norm.cdf(z)),
        }

    # Spearman asymptotic t-approximation for summary statistics
    if stat_obs >= 1.0:
        return {"twoSided": 0.0, "greater": 0.0, "less": 1.0}
    if stat_obs <= -1.0:
        return {"twoSided": 0.0, "greater": 1.0, "less": 0.0}
    df = n - 2
    t_val = stat_obs * math.sqrt(df / (1.0 - stat_obs * stat_obs))
    return p_value_from_t(t_val, df)


def make_footnotes(items: Sequence[str | jasp.Footnote | None]) -> list[jasp.Footnote]:
    out: list[jasp.Footnote] = []
    for idx, item in enumerate(items, start=1):
        if item is None:
            continue
        if isinstance(item, jasp.Footnote):
            out.append(item)
        elif str(item).strip():
            out.append(jasp.Footnote(id=f"fn_{idx}", text=str(item)))
    return out


def plot_prior_posterior_curve(
    x: Sequence[float] | np.ndarray,
    prior_density: Sequence[float] | np.ndarray | None,
    posterior_density: Sequence[float] | np.ndarray,
    *,
    bf10: float | None = None,
    log_bf10: float | None = None,
    null_x: float = 0.0,
    prior_at_null: float | None = None,
    posterior_at_null: float | None = None,
    median: float | None = None,
    ci_lower: float | None = None,
    ci_upper: float | None = None,
    ci_level: float = 0.95,
    parameter_label: str = "Effect size δ",
    hypothesis: jg.Hypothesis = "two-sided",
    bf_type: jg.BFType = "BF10",
    show_info: bool = True,
    show_estimation_info: bool | None = None,
    show_testing_info: bool | None = None,
    width: int = 480,
    height: int = 300,
) -> alt.LayerChart | alt.VConcatChart:
    """Theme-free Vega-Lite v6 prior/posterior plot reusing `jasp_graphs.prior_and_posterior`."""
    do_est = show_info if show_estimation_info is None else bool(show_estimation_info)
    do_test = show_info if show_testing_info is None else bool(show_testing_info)

    x_arr = np.asarray(x, dtype=np.float64)
    post_arr = np.asarray(posterior_density, dtype=np.float64)
    if prior_density is None:
        df = pl.DataFrame({"x": x_arr.tolist(), "density": post_arr.tolist()})
        return (
            alt.Chart(df)
            .mark_line(strokeWidth=2.0, clip=True)
            .encode(
                x=alt.X("x:Q", title=parameter_label, scale=alt.Scale(zero=False)),
                y=alt.Y("density:Q", title="Density", scale=alt.Scale(zero=True)),
                tooltip=[
                    alt.Tooltip("x:Q", format=".3f", title=parameter_label),
                    alt.Tooltip("density:Q", format=".4f", title="Density"),
                ],
            )
            .properties(width=int(width), height=int(height))
        )

    prior_arr = np.asarray(prior_density, dtype=np.float64)
    bf_val = float(bf10) if (bf10 is not None and math.isfinite(bf10)) else float("nan")
    return jg.prior_and_posterior(
        x_arr,
        prior_arr,
        post_arr,
        bf10=bf_val,
        log_bf10=log_bf10,
        median=median if do_est else None,
        ci_lower=ci_lower if do_est else None,
        ci_upper=ci_upper if do_est else None,
        ci_level=ci_level,
        prior_at_zero=prior_at_null if do_test else None,
        posterior_at_zero=posterior_at_null if do_test else None,
        null_x=null_x,
        parameter_label=parameter_label,
        hypothesis=hypothesis,
        bf_type=bf_plot_mode(bf_type),
        show_pizza=bool(do_test and math.isfinite(bf_val) and bf_val >= 0.0),
        show_savage_dickey=bool(do_test),
        show_cri=bool(do_est),
        width=int(width),
        height=int(height),
    )


def plot_single_curve_or_spike(
    x: Sequence[float] | np.ndarray | None,
    y: Sequence[float] | np.ndarray | None,
    *,
    spike_x: float | None = None,
    x_label: str = "θ",
    y_label: str = "Density",
    prior_x: Sequence[float] | np.ndarray | None = None,
    prior_y: Sequence[float] | np.ndarray | None = None,
    discrete_points: bool = False,
    highlight_xy: tuple[float, float] | None = None,
    x_domain: tuple[float, float] | None = None,
    width: int = 440,
    height: int = 280,
) -> alt.Chart | alt.LayerChart:
    """Theme-free Vega-Lite v6 curve/spike/discrete predictive plot (all marks clipped)."""
    x_scale = alt.Scale(domain=list(x_domain)) if x_domain is not None else alt.Scale(zero=False)

    if spike_x is not None:
        sx = float(spike_x)
        dom = list(x_domain) if x_domain is not None else [sx - 0.5, sx + 0.5]
        if dom[0] == dom[1]:
            dom = [sx - 0.5, sx + 0.5]
        x_scale = alt.Scale(domain=dom)
        y_scale = alt.Scale(domain=[0.0, 1.1])
        df_s = pl.DataFrame([{"x": sx, "y0": 0.0, "y": 1.0}])
        stem = (
            alt.Chart(df_s)
            .mark_rule(strokeWidth=2.5, clip=True)
            .encode(
                x=alt.X("x:Q", title=x_label, scale=x_scale),
                y=alt.Y("y0:Q", title="Probability", scale=y_scale),
                y2="y:Q",
            )
        )
        dot = (
            alt.Chart(df_s)
            .mark_point(filled=True, size=110, clip=True)
            .encode(
                x=alt.X("x:Q", title=x_label, scale=x_scale),
                y=alt.Y("y:Q", title="Probability", scale=y_scale),
                tooltip=[
                    alt.Tooltip("x:Q", format=".3f", title=x_label),
                    alt.Tooltip("y:Q", format=".2f", title="Probability"),
                ],
            )
        )
        return alt.layer(stem, dot).properties(width=int(width), height=int(height))

    assert x is not None and y is not None
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    y_max = float(np.nanmax(y_arr)) if y_arr.size and np.any(np.isfinite(y_arr)) else 1.0
    if prior_y is not None and len(prior_y) > 0:
        py_arr = np.asarray(prior_y, dtype=np.float64)
        if np.any(np.isfinite(py_arr)):
            y_max = max(y_max, float(np.nanmax(py_arr)))
    y_top = max(y_max * 1.12, 1e-9)
    y_scale = alt.Scale(domain=[0.0, y_top])

    if prior_x is not None and prior_y is not None:
        px_arr = np.asarray(prior_x, dtype=np.float64)
        py_arr = np.asarray(prior_y, dtype=np.float64)
        df = pl.DataFrame(
            {
                "x": np.concatenate([x_arr, px_arr]).tolist(),
                "y": np.concatenate([y_arr, py_arr]).tolist(),
                "curve": ["Posterior"] * len(x_arr) + ["Prior"] * len(px_arr),
            }
        )
        return (
            alt.Chart(df)
            .mark_line(strokeWidth=2.0, clip=True)
            .encode(
                x=alt.X("x:Q", title=x_label, scale=x_scale),
                y=alt.Y("y:Q", title=y_label, scale=y_scale),
                color=alt.Color(
                    "curve:N",
                    title=None,
                    sort=["Posterior", "Prior"],
                    legend=alt.Legend(title=None),
                ),
                strokeDash=alt.StrokeDash(
                    "curve:N",
                    title=None,
                    sort=["Posterior", "Prior"],
                    scale=alt.Scale(domain=["Posterior", "Prior"], range=[[1, 0], [6, 4]]),
                ),
                tooltip=[
                    alt.Tooltip("curve:N", title="Distribution"),
                    alt.Tooltip("x:Q", format=".3f", title=x_label),
                    alt.Tooltip("y:Q", format=".4f", title=y_label),
                ],
            )
            .properties(width=int(width), height=int(height))
        )

    df = pl.DataFrame({"x": x_arr.tolist(), "y": y_arr.tolist()})
    line = (
        alt.Chart(df)
        .mark_line(strokeWidth=2.0, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_label, scale=x_scale),
            y=alt.Y("y:Q", title=y_label, scale=y_scale),
            tooltip=[
                alt.Tooltip("x:Q", format=".3f", title=x_label),
                alt.Tooltip("y:Q", format=".4f", title=y_label),
            ],
        )
    )
    layers: list[alt.Chart] = [line]
    if discrete_points:
        layers.append(
            alt.Chart(df)
            .mark_point(filled=True, size=60, clip=True)
            .encode(
                x=alt.X("x:Q", title=x_label, scale=x_scale),
                y=alt.Y("y:Q", title=y_label, scale=y_scale),
                tooltip=[
                    alt.Tooltip("x:Q", format=".0f", title=x_label),
                    alt.Tooltip("y:Q", format=".4f", title=y_label),
                ],
            )
        )
    if highlight_xy is not None and math.isfinite(highlight_xy[0]) and math.isfinite(highlight_xy[1]):
        hx, hy = float(highlight_xy[0]), float(highlight_xy[1])
        obs_df = pl.DataFrame([{"x": hx, "y": hy, "label": "Observed"}])
        layers.append(
            alt.Chart(obs_df)
            .mark_point(filled=True, size=120, strokeWidth=1.5, clip=True)
            .encode(
                x=alt.X("x:Q", title=x_label, scale=x_scale),
                y=alt.Y("y:Q", title=y_label, scale=y_scale),
                tooltip=[
                    alt.Tooltip("label:N", title="Point"),
                    alt.Tooltip("x:Q", format=".3f", title=x_label),
                    alt.Tooltip("y:Q", format=".4f", title=y_label),
                ],
            )
        )
    if len(layers) == 1:
        return layers[0].properties(width=int(width), height=int(height))
    return alt.layer(*layers).properties(width=int(width), height=int(height))
