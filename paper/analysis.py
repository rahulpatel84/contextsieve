"""Derived statistics for the paper, computed only from benchmarks/results/latest.json and
benchmarks/results_raw/details.json (no numbers are typed by hand). Pure standard library."""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "benchmarks" / "results" / "latest.json").read_text())
DET = json.loads((ROOT / "benchmarks" / "results_raw" / "details.json").read_text())


# ---- interval estimates and exact tests -------------------------------------------------------

def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def _cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p)."""
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(0, k + 1))


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact (Clopper-Pearson) two-sided interval, found by bisection on the binomial CDF."""
    def solve(f, target):  # f is decreasing in p
        lo, hi = 0.0, 1.0
        for _ in range(80):
            mid = (lo + hi) / 2
            if f(mid) > target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2
    lower = 0.0 if k == 0 else solve(lambda p: 1 - _cdf(k - 1, n, p) if False else _cdf(k - 1, n, p), 1 - alpha / 2)
    # P(X >= k | p) = alpha/2  <=>  P(X <= k-1 | p) = 1 - alpha/2 ; P(X <= k-1) decreases in p
    upper = 1.0 if k == n else solve(lambda p: _cdf(k, n, p), alpha / 2)
    return lower, upper


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * _cdf(min(b, c), n, 0.5))


# ---- Track B paired comparison ----------------------------------------------------------------

def paired(ref: str, other: str, key: str = "evidence") -> dict:
    a, b_ = DET[ref], DET[other]
    only_ref = sum(1 for q in a if a[q][key] and not b_[q][key])
    only_other = sum(1 for q in a if b_[q][key] and not a[q][key])
    return {"only_ref": only_ref, "only_other": only_other, "p": mcnemar_exact(only_ref, only_other)}


def track_b_uncertainty() -> list[dict]:
    rows = []
    n = len(DET["cs_full"])
    labels = {m["method"]: m["label"] for m in R["track_b"]["methods"] + R["ablations"]}
    for m in ["full_file", "bm25_section", "hachi_top1", "hachi_top3", "pageindex_structural", "cs_full", "cs_section",
              "abl_bm25_only", "abl_vector_only"]:
        k = sum(1 for q in DET[m].values() if q["evidence"])
        lo, hi = wilson(k, n)
        row = {"method": m, "label": labels[m], "k": k, "n": n, "acc": k / n, "lo": lo, "hi": hi}
        if m != "cs_full":
            row.update(paired("cs_full", m))
        rows.append(row)
    return rows


# ---- multi-turn token bound and break-even law --------------------------------------------------

PU = R["pricing"]["uncached_usd_per_1m"] / 1e6
PC = R["pricing"]["cached_usd_per_1m"] / 1e6
RATIO = PC / PU  # r = p_c / p_u


def cost_full_cached(tau: float, K: int) -> float:
    return PU * tau + (K - 1) * PC * tau


def cost_full_uncached(tau: float, K: int) -> float:
    return K * PU * tau


def occupancy(deliveries: list[float]) -> list[float]:
    out, run = [], 0.0
    for d in deliveries:
        run += d
        out.append(run)
    return out


def cost_sieve_cached(deliveries: list[float]) -> float:
    occ = occupancy(deliveries)
    return PU * occ[-1] + PC * sum(occ[:-1])


def cost_sieve_uncached(deliveries: list[float]) -> float:
    return PU * sum(occupancy(deliveries))


def crossover(occ: list[float], K: int) -> float:
    """tau*(K) = (O_K + r * sum_{t<K} O_t) / (1 + (K-1) r), using the first K entries of occ."""
    o = occ[:K]
    return (o[-1] + RATIO * sum(o[:-1])) / (1 + (K - 1) * RATIO)


def mean_profile() -> dict:
    mt = {m["method"]: m for m in R["multi_turn"]["methods"]}
    out = {}
    for name in ("cs_dedup", "cs_nodedup"):
        cum = mt[name]["cumulative_tokens_by_turn"]
        occ = [cum[0]] + [cum[i] - cum[i - 1] for i in range(1, len(cum))]
        out[name] = {"occ": occ, "delta": [occ[0]] + [occ[i] - occ[i - 1] for i in range(1, len(occ))]}
    out["tau_mean"] = mt["full_file"]["cumulative_tokens_by_turn"][0]
    out["tau_star"] = {K: crossover(out["cs_dedup"]["occ"], K) for K in range(1, 6)}
    out["check_full_cached"] = cost_full_cached(out["tau_mean"], 5)
    out["check_sieve_cached"] = cost_sieve_cached(out["cs_dedup"]["delta"])
    out["check_full_uncached"] = cost_full_uncached(out["tau_mean"], 5)
    return out


def session_table() -> list[dict]:
    rows = []
    for s in R["multi_turn"]["per_session"]:
        tau = s["doc_tokens"]
        dd = s["deliveries"]["cs_dedup"]
        nd = s["deliveries"]["cs_nodedup"]
        K = len(dd)
        occ_d = occupancy(dd)
        row = {
            "id": s["id"], "doc": s["doc_id"], "tau": tau, "dedup_total": sum(dd), "nodedup_total": sum(nd),
            "ratio_dedup": sum(dd) / tau, "ratio_nodedup": sum(nd) / tau,
            "billed_dedup": sum(occ_d), "billed_full": K * tau,
            "full_cached": cost_full_cached(tau, K), "sieve_cached": cost_sieve_cached(dd),
            "full_uncached": cost_full_uncached(tau, K), "sieve_uncached": cost_sieve_uncached(dd),
            "tau_star": crossover(occ_d, K),
        }
        row["sieve_cheaper_cached"] = row["sieve_cached"] < row["full_cached"]
        row["sieve_cheaper_uncached"] = row["sieve_uncached"] < row["full_uncached"]
        rows.append(row)
    return rows


def stateless_breakeven() -> float:
    """Regime B: cached full file (p_c * tau per turn) vs uncached fresh retrieval (p_u * m per turn)."""
    m = next(x for x in R["track_b"]["methods"] if x["method"] == "cs_full")["mean_tokens"]
    return m * PU / PC


if __name__ == "__main__":
    for r in track_b_uncertainty():
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "label"})
    mp = mean_profile()
    print("profile", {k: v for k, v in mp.items()})
    print("tau*(K)", {K: round(v, 1) for K, v in mp["tau_star"].items()})
    print("check", mp["check_full_cached"], mp["check_sieve_cached"], mp["check_full_uncached"])
    print("mean model costs vs reported:", [(m["method"], m["session_cost_cached_usd"], m["session_cost_uncached_usd"]) for m in R["multi_turn"]["methods"]])
    for s in session_table():
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})
    print("stateless", stateless_breakeven())
    sec = R["security"]
    for name, k, n in [("assertions executed", sec["assertions_marked_executed"], sec["assertion_payloads"]),
                       ("keyword blocked", sec["keyword_injections_neutralised"], sec["keyword_injections"]),
                       ("benign false pos", sec["benign_false_positives"], sec["benign_strings"])]:
        print(name, k, n, [round(x, 4) for x in clopper_pearson(k, n)])
    print("cp check 0/22 upper", 1 - 0.025 ** (1 / 22))
