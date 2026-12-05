"""Promotion rules for the model registry.

A new model becomes the `champion` only if it is at least as good as the current
champion on every metric (within a small tolerance), not just on one. This is the
fix for the Lab 4 feedback, where a gate that looked at two metrics promoted a
model whose log loss was worse.
"""

DEFAULT_TOLERANCES = {
    "rmse_rel": 0.02,   # RMSE may be at most 2% higher than the champion's
    "mae_rel": 0.02,    # MAE may be at most 2% higher
    "r2_abs": 0.01,     # R2 may be at most 0.01 lower
    "min_r2": 0.25,     # and R2 must clear this floor no matter what
}


def decide_promotion(candidate, champion, tolerances=None):
    """candidate/champion: dicts with rmse, mae, r2 measured on the same test set."""
    tol = {**DEFAULT_TOLERANCES, **(tolerances or {})}
    checks = []

    checks.append((
        candidate["r2"] >= tol["min_r2"],
        f"R2 {candidate['r2']:.4f} vs floor {tol['min_r2']:.2f}",
    ))

    if champion is not None:
        rmse_limit = champion["rmse"] * (1 + tol["rmse_rel"])
        mae_limit = champion["mae"] * (1 + tol["mae_rel"])
        r2_limit = champion["r2"] - tol["r2_abs"]
        checks += [
            (candidate["rmse"] <= rmse_limit,
             f"RMSE {candidate['rmse']:.4f} vs champion {champion['rmse']:.4f} (limit {rmse_limit:.4f})"),
            (candidate["mae"] <= mae_limit,
             f"MAE {candidate['mae']:.4f} vs champion {champion['mae']:.4f} (limit {mae_limit:.4f})"),
            (candidate["r2"] >= r2_limit,
             f"R2 {candidate['r2']:.4f} vs champion {champion['r2']:.4f} (limit {r2_limit:.4f})"),
        ]

    reasons = [f"{'PASS' if ok else 'FAIL'}: {text}" for ok, text in checks]
    if champion is None:
        reasons.append("no champion yet, so only the floor applies")
    return {"promote": all(ok for ok, _ in checks), "reasons": reasons}
