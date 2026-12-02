"""Pure-stdlib statistical rigor library for Strata-AGX evaluation gates.

Implements paired & cluster BCa/percentile bootstrap CIs, exact McNemar's test,
Benjamini-Hochberg FDR step-up control, Pearson chi-square goodness-of-fit + TVD
with log-space regularized incomplete gamma Q(a, x), Wilson binomial CIs, and
interleaved A1/B/A2 drift & directional verdict gating.
"""
from __future__ import annotations

import math
import random
from typing import Callable, Mapping, Sequence


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Acklam's rational approximation for standard normal quantile (max abs err < 1.15e-9)."""
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf
    if p == 0.5:
        return 0.0

    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low

    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
        )
    if p <= p_high:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r) + 1.0
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
    )


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("Cannot compute quantile of empty sequence")
    if q <= 0.0:
        return float(sorted_vals[0])
    if q >= 1.0:
        return float(sorted_vals[-1])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def mean_diff(a: Sequence[float], b: Sequence[float]) -> float:
    n = len(a)
    if n == 0 or n != len(b):
        raise ValueError("mean_diff requires non-empty equal-length sequences")
    return math.fsum(float(x) - float(y) for x, y in zip(a, b)) / n


def paired_bootstrap_ci(
    a: Sequence[float],
    b: Sequence[float],
    stat_fn: Callable[[Sequence[float], Sequence[float]], float] | None = None,
    n_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
    method: str = "bca",
) -> dict:
    """Paired index-resampling bootstrap CI with BCa (automatic percentile fallback on zero SE)."""
    if len(a) != len(b) or len(a) == 0:
        raise ValueError(f"paired_bootstrap_ci requires equal non-zero lengths, got {len(a)} vs {len(b)}")
    if n_resamples < 100:
        raise ValueError("n_resamples must be >= 100")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    if method not in ("bca", "percentile"):
        raise ValueError(f"Unsupported bootstrap method: {method}")

    fn = mean_diff if stat_fn is None else stat_fn
    a_list = [float(x) for x in a]
    b_list = [float(y) for y in b]
    n = len(a_list)
    est = float(fn(a_list, b_list))

    rng = random.Random(seed)
    replicates: list[float] = []
    if fn is mean_diff:
        diffs = [x - y for x, y in zip(a_list, b_list)]
        inv_n = 1.0 / n
        for _ in range(n_resamples):
            replicates.append(math.fsum(rng.choices(diffs, k=n)) * inv_n)
    else:
        indices = list(range(n))
        for _ in range(n_resamples):
            picks = rng.choices(indices, k=n)
            sa = [a_list[i] for i in picks]
            sb = [b_list[i] for i in picks]
            replicates.append(float(fn(sa, sb)))

    replicates.sort()
    mean_rep = math.fsum(replicates) / n_resamples
    se = math.sqrt(math.fsum((r - mean_rep) ** 2 for r in replicates) / max(1, n_resamples - 1))

    # Two-sided bootstrap p-value around null 0.0
    le_zero = sum(1 for r in replicates if r <= 0.0)
    ge_zero = sum(1 for r in replicates if r >= 0.0)
    if le_zero == n_resamples and ge_zero == n_resamples:
        p_two_sided = 1.0
    else:
        p_two_sided = min(1.0, 2.0 * min((le_zero + 1) / (n_resamples + 1), (ge_zero + 1) / (n_resamples + 1)))

    used_method = method
    if method == "bca" and n >= 2 and se > 0.0:
        less_cnt = sum(1 for r in replicates if r < est)
        equal_cnt = sum(1 for r in replicates if r == est)
        prop = (less_cnt + 0.5 * equal_cnt) / n_resamples
        if 0.0 < prop < 1.0:
            z0 = _norm_ppf(prop)
            if fn is mean_diff:
                diffs = [x - y for x, y in zip(a_list, b_list)]
                total_d = math.fsum(diffs)
                jack = [(total_d - d) / (n - 1) for d in diffs]
            else:
                jack = [
                    float(fn(a_list[:i] + a_list[i + 1 :], b_list[:i] + b_list[i + 1 :]))
                    for i in range(n)
                ]
            j_mean = math.fsum(jack) / n
            num = math.fsum((j_mean - j) ** 3 for j in jack)
            den = math.fsum((j_mean - j) ** 2 for j in jack)
            if den > 0.0:
                acc = num / (6.0 * (den ** 1.5))
                z_lo = _norm_ppf(alpha / 2.0)
                z_hi = _norm_ppf(1.0 - alpha / 2.0)
                denom_lo = 1.0 - acc * (z0 + z_lo)
                denom_hi = 1.0 - acc * (z0 + z_hi)
                if denom_lo != 0.0 and denom_hi != 0.0:
                    q_lo = _norm_cdf(z0 + (z0 + z_lo) / denom_lo)
                    q_hi = _norm_cdf(z0 + (z0 + z_hi) / denom_hi)
                    return {
                        "estimate": est,
                        "ci_low": _quantile(replicates, q_lo),
                        "ci_high": _quantile(replicates, q_hi),
                        "se": se,
                        "p_two_sided": p_two_sided,
                        "n_pairs": n,
                        "n_resamples": n_resamples,
                        "seed": seed,
                        "method": "bca",
                    }
        used_method = "percentile"
    else:
        used_method = "percentile"

    return {
        "estimate": est,
        "ci_low": _quantile(replicates, alpha / 2.0),
        "ci_high": _quantile(replicates, 1.0 - alpha / 2.0),
        "se": se,
        "p_two_sided": p_two_sided,
        "n_pairs": n,
        "n_resamples": n_resamples,
        "seed": seed,
        "method": used_method,
    }


def cluster_bootstrap_ci(
    clusters_a: Sequence[Sequence[float]],
    clusters_b: Sequence[Sequence[float]],
    stat_fn: Callable[[Sequence[float], Sequence[float]], float] | None = None,
    n_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
    method: str = "bca",
) -> dict:
    """Cluster-level paired bootstrap resampling whole sessions/documents to preserve intra-cluster correlation."""
    if len(clusters_a) != len(clusters_b) or len(clusters_a) == 0:
        raise ValueError("cluster_bootstrap_ci requires equal non-zero cluster counts")
    for idx, (ca, cb) in enumerate(zip(clusters_a, clusters_b)):
        if len(ca) != len(cb) or len(ca) == 0:
            raise ValueError(f"Cluster {idx} must have equal non-zero item counts")

    if stat_fn is None:
        # Observation-weighted mean difference across resampled clusters
        c_sums = [math.fsum(float(x) - float(y) for x, y in zip(ca, cb)) for ca, cb in zip(clusters_a, clusters_b)]
        c_lens = [float(len(ca)) for ca in clusters_a]

        def _cluster_weighted_diff(sums_sub: Sequence[float], lens_sub: Sequence[float]) -> float:
            denom = math.fsum(lens_sub)
            return math.fsum(sums_sub) / denom if denom > 0.0 else 0.0

        res = paired_bootstrap_ci(
            c_sums, c_lens, stat_fn=_cluster_weighted_diff, n_resamples=n_resamples, alpha=alpha, seed=seed, method=method
        )
        res["n_clusters"] = len(clusters_a)
        res["n_items"] = int(sum(c_lens))
        return res

    # Custom stat_fn over flattened items from resampled clusters
    flat_a_all = [float(x) for ca in clusters_a for x in ca]
    flat_b_all = [float(y) for cb in clusters_b for y in cb]
    est = float(stat_fn(flat_a_all, flat_b_all))
    k_clusters = len(clusters_a)
    rng = random.Random(seed)
    indices = list(range(k_clusters))
    replicates: list[float] = []
    for _ in range(n_resamples):
        picks = rng.choices(indices, k=k_clusters)
        fa = [float(x) for i in picks for x in clusters_a[i]]
        fb = [float(y) for i in picks for y in clusters_b[i]]
        replicates.append(float(stat_fn(fa, fb)))
    replicates.sort()
    mean_rep = math.fsum(replicates) / n_resamples
    se = math.sqrt(math.fsum((r - mean_rep) ** 2 for r in replicates) / max(1, n_resamples - 1))
    le_zero = sum(1 for r in replicates if r <= 0.0)
    ge_zero = sum(1 for r in replicates if r >= 0.0)
    p_two_sided = 1.0 if (le_zero == n_resamples and ge_zero == n_resamples) else min(
        1.0, 2.0 * min((le_zero + 1) / (n_resamples + 1), (ge_zero + 1) / (n_resamples + 1))
    )
    return {
        "estimate": est,
        "ci_low": _quantile(replicates, alpha / 2.0),
        "ci_high": _quantile(replicates, 1.0 - alpha / 2.0),
        "se": se,
        "p_two_sided": p_two_sided,
        "n_pairs": k_clusters,
        "n_clusters": k_clusters,
        "n_items": len(flat_a_all),
        "n_resamples": n_resamples,
        "seed": seed,
        "method": "percentile",
    }


def mcnemar_exact(
    n10: int,
    n01: int,
    n11: int = 0,
    n00: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Exact two-sided binomial McNemar test on discordant pairs (n10: A pass & B fail, n01: A fail & B pass)."""
    if any(x < 0 for x in (n10, n01, n11, n00)):
        raise ValueError("McNemar cell counts must be non-negative")
    n_d = int(n10) + int(n01)
    n_total = n_d + int(n11) + int(n00)

    if n_d == 0:
        p_two = 1.0
    else:
        k = min(int(n10), int(n01))
        # Compute sum_{i=0..k} C(n_d, i) * 2^{-n_d} in log-space so large n_d never overflows
        ln2_nd = n_d * math.log(2.0)
        lg_nd = math.lgamma(n_d + 1.0)
        log_terms = [
            lg_nd - math.lgamma(i + 1.0) - math.lgamma(n_d - i + 1.0) - ln2_nd
            for i in range(k + 1)
        ]
        m_max = max(log_terms)
        cdf_tail = math.exp(m_max) * math.fsum(math.exp(t - m_max) for t in log_terms)
        p_two = min(1.0, 2.0 * cdf_tail)

    denom = n_total if n_total > 0 else max(1, n_d)
    delta = (int(n10) - int(n01)) / denom
    z = _norm_ppf(1.0 - alpha / 2.0)
    # Bonett-Price / Wald-continuity SE for paired proportion difference
    se_diff = math.sqrt(max(0.0, (n_d - ((n10 - n01) ** 2) / denom))) / denom if denom > 0 else 0.0
    return {
        "n10": int(n10),
        "n01": int(n01),
        "n_discordant": n_d,
        "n_total": n_total,
        "delta": delta,
        "ci_low": max(-1.0, delta - z * se_diff),
        "ci_high": min(1.0, delta + z * se_diff),
        "p_two_sided": p_two,
    }


def benjamini_hochberg(p_values: Mapping[str, float], q: float = 0.05) -> dict[str, dict]:
    """Monotone Benjamini-Hochberg step-up FDR control returning adjusted q_bh per key."""
    if not (0.0 < q < 1.0):
        raise ValueError("FDR q must be in (0, 1)")
    m = len(p_values)
    if m == 0:
        return {}
    ranked = sorted(p_values.items(), key=lambda kv: (float(kv[1]), kv[0]))
    for key, p in ranked:
        if not (0.0 <= float(p) <= 1.0) or math.isnan(float(p)):
            raise ValueError(f"Invalid p-value for {key}: {p}")

    q_vals = [0.0] * m
    running_min = 1.0
    for idx in range(m - 1, -1, -1):
        rank = idx + 1
        raw_p = float(ranked[idx][1])
        running_min = min(running_min, (m / rank) * raw_p)
        q_vals[idx] = min(1.0, running_min)

    out: dict[str, dict] = {}
    for idx, (key, raw_p) in enumerate(ranked):
        out[key] = {
            "p_raw": float(raw_p),
            "q_bh": q_vals[idx],
            "significant": q_vals[idx] <= q,
            "rank": idx + 1,
            "m": m,
        }
    return out


def _regularized_gamma_q(a: float, x: float) -> float:
    """Upper regularized incomplete gamma Q(a, x) = 1 - P(a, x), accurate to < 1e-12."""
    if a <= 0.0:
        raise ValueError("Shape parameter a must be > 0")
    if x <= 0.0:
        return 1.0
    eps = 1e-14
    tiny = 1e-300
    log_pref = a * math.log(x) - x - math.lgamma(a)

    if x < a + 1.0:
        # Series representation for P(a, x), then Q = 1 - P
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(1000):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * eps:
                break
        p_val = total * math.exp(log_pref)
        return max(0.0, min(1.0, 1.0 - p_val))

    # Modified Lentz continued fraction for Q(a, x) directly
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / max(b, tiny)
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return max(0.0, min(1.0, h * math.exp(log_pref)))


def chi2_gof_and_tvd(observed: Sequence[int | float], expected: Sequence[float]) -> dict:
    """Compute exact Total Variation Distance (TVD), Pearson chi-square, df, and upper-tail p-value."""
    if len(observed) != len(expected) or len(observed) < 2:
        raise ValueError("chi2_gof_and_tvd requires >= 2 matching bins")
    obs = [float(x) for x in observed]
    exp = [float(e) for e in expected]
    if any(x < 0.0 for x in obs) or any(e <= 0.0 for e in exp):
        raise ValueError("Observed counts must be >= 0 and expected counts/probs > 0")

    n_obs = math.fsum(obs)
    if n_obs <= 0.0:
        raise ValueError("Total observed count must be > 0")
    sum_exp = math.fsum(exp)
    exp_probs = [e / sum_exp for e in exp]
    obs_probs = [x / n_obs for x in obs]
    exp_counts = [p * n_obs for p in exp_probs]

    tvd = 0.5 * math.fsum(abs(po - pe) for po, pe in zip(obs_probs, exp_probs))
    chi2 = math.fsum(((o - ec) ** 2) / ec for o, ec in zip(obs, exp_counts))
    df = len(obs) - 1
    min_exp = min(exp_counts)
    p_value = _regularized_gamma_q(0.5 * df, 0.5 * chi2)
    return {
        "tvd": tvd,
        "chi2": chi2,
        "df": df,
        "p_value": p_value,
        "n_total": n_obs,
        "min_expected": min_exp,
        "asymptotics_valid": min_exp >= 5.0,
    }


def wilson_score_ci(successes: int, total: int, alpha: float = 0.05) -> dict:
    """Wilson score interval for binomial proportion."""
    if total <= 0 or not (0 <= successes <= total):
        raise ValueError(f"Invalid binomial counts: {successes}/{total}")
    z = _norm_ppf(1.0 - alpha / 2.0)
    z2 = z * z
    phat = successes / total
    denom = 1.0 + z2 / total
    center = (phat + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((phat * (1.0 - phat) + z2 / (4.0 * total)) / total)) / denom
    return {
        "proportion": phat,
        "ci_low": max(0.0, center - half),
        "ci_high": min(1.0, center + half),
        "half_width": half,
        "n": total,
    }


def aba_verdict(
    a1: float,
    b: float,
    a2: float,
    higher_is_better: bool = True,
    noise_floor_pct: float = 3.0,
) -> dict:
    """Evaluate interleaved A1/B/A2 runs for temporal drift (L291) and directional sign agreement."""
    a_mean = 0.5 * (float(a1) + float(a2))
    if a_mean == 0.0:
        raise ValueError("Baseline mean (A1 + A2)/2 must be non-zero")
    delta_pct = ((float(b) - a_mean) / abs(a_mean)) * 100.0
    drift_pct = (abs(float(a2) - float(a1)) / abs(a_mean)) * 100.0

    if drift_pct > max(float(noise_floor_pct), abs(delta_pct)):
        verdict = "CONFOUNDED_DRIFT"
        sign_agree = False
    else:
        if higher_is_better:
            beats_both = float(b) > float(a1) and float(b) > float(a2)
            worse_both = float(b) < float(a1) and float(b) < float(a2)
            sign_agree = beats_both or worse_both
            if beats_both and delta_pct > noise_floor_pct:
                verdict = "WIN"
            elif worse_both and delta_pct < -noise_floor_pct:
                verdict = "REGRESSION"
            else:
                verdict = "NEUTRAL_WITHIN_NOISE"
        else:
            beats_both = float(b) < float(a1) and float(b) < float(a2)
            worse_both = float(b) > float(a1) and float(b) > float(a2)
            sign_agree = beats_both or worse_both
            if beats_both and delta_pct < -noise_floor_pct:
                verdict = "WIN"
            elif worse_both and delta_pct > noise_floor_pct:
                verdict = "REGRESSION"
            else:
                verdict = "NEUTRAL_WITHIN_NOISE"

    return {
        "a1": float(a1),
        "b": float(b),
        "a2": float(a2),
        "a_mean": a_mean,
        "delta_pct": delta_pct,
        "drift_pct": drift_pct,
        "sign_agreement": sign_agree,
        "noise_floor_pct": float(noise_floor_pct),
        "verdict": verdict,
    }
