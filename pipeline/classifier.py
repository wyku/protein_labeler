"""
Tier Classification - Data quality tier assignment (Gold/Silver/Bronze/Reject)

Logic:
- Use resolution-binned thresholds for CC_mask and Q-score
- Apply fallback (downgrade) instead of direct reject
- Keep hard reject only for clearly unusable entries
"""

import os
import json


def _get_thresholds_for_resolution(resolution, tier_bands):
    """
    Given resolution and a list of bands, return the first matching band.
    Each band is a dict with:
      - min_resolution (inclusive)
      - max_resolution (inclusive)
      - mean_cc_mask
      - median_qscore
    """
    for band in tier_bands:
        rmin = band.get("min_resolution", float("-inf"))
        rmax = band.get("max_resolution", float("inf"))
        if rmin <= resolution <= rmax:
            return band
    return None


def classify_tier(entry_dir, tier_cfg=None):
    """
    Classify entry into Gold/Silver/Bronze/Reject based on:
      - resolution
      - cc_mask
      - q_score_median

    Strategy:
    1) Hard reject only for clearly unusable entries
    2) Try Gold thresholds for the entry's resolution band
    3) If not satisfied, fall back to Silver
    4) If not satisfied, fall back to Bronze
    5) Else reject

    Args:
        entry_dir: Path to entry directory containing qc_metrics.json
        tier_cfg: Optional config dict

    Returns:
        str: 'gold', 'silver', 'bronze', or 'reject'
    """
    if tier_cfg is None:
        tier_cfg = {}

    qc_path = os.path.join(entry_dir, "qc_metrics.json")
    if not os.path.exists(qc_path):
        return "reject"

    with open(qc_path) as f:
        qc = json.load(f)

    resolution = qc.get("resolution", 99.0)
    cc_mask = qc.get("cc_mask", 0.0)
    q_score_median = qc.get("q_score_median", 0.0)

    reject_cfg = tier_cfg.get("reject", {})
    gold_bands = tier_cfg.get("gold", {}).get("bands", [])
    silver_bands = tier_cfg.get("silver", {}).get("bands", [])
    bronze_bands = tier_cfg.get("bronze", {}).get("bands", [])

    # Hard reject: clearly unusable
    max_resolution = reject_cfg.get("max_resolution", 6.0)
    min_cc_mask = reject_cfg.get("min_cc_mask", 0.40)
    min_qscore = reject_cfg.get("min_qscore", 0.15)

    if resolution > max_resolution:
        return "reject"
    if cc_mask < min_cc_mask:
        return "reject"
    if q_score_median < min_qscore:
        return "reject"

    # Gold
    gold_band = _get_thresholds_for_resolution(resolution, gold_bands)
    if gold_band is not None:
        if (
            cc_mask >= gold_band["mean_cc_mask"]
            and q_score_median >= gold_band["median_qscore"]
        ):
            return "gold"

    # Silver
    silver_band = _get_thresholds_for_resolution(resolution, silver_bands)
    if silver_band is not None:
        if (
            cc_mask >= silver_band["mean_cc_mask"]
            and q_score_median >= silver_band["median_qscore"]
        ):
            return "silver"

    # Bronze
    bronze_band = _get_thresholds_for_resolution(resolution, bronze_bands)
    if bronze_band is not None:
        if (
            cc_mask >= bronze_band["mean_cc_mask"]
            and q_score_median >= bronze_band["median_qscore"]
        ):
            return "bronze"

    return "reject"