import numpy as np
import pandas as pd

# Constants defining operational time windows (aligned with notebook's IST-corrected hours)
PEAK_HOURS  = [7, 8, 9, 17, 18, 19, 20]
NIGHT_HOURS = [22, 23, 0, 1, 2, 3, 4, 5]

def compute_cpi(df: pd.DataFrame) -> pd.DataFrame:
    """
    Step 2: SCORER
    Calculates the ChokePoint Index (CPI) for a set of junction predictions.

    Improvements vs. original (from notebook final pipeline):
    - choke_violation_ratio now drives the spatial penalty (was optional / zero by default)
    - heavy_vehicle_count boosts the base impact when the vehicle mix skews heavy
    - Night-hour suppression added (night gets 0.8x instead of 1.0x)
    - Scores are p95-clipped before rescaling to prevent one extreme outlier from
      compressing every other junction to near-zero
    - dominant_vehicle_type now has a third tier for mixed fleets
    """
    scored_df = df.copy()

    if 'predicted_violations' not in scored_df.columns:
        return scored_df

    # ------------------------------------------------------------------
    # 1. BASE IMPACT
    #    Volume × avg physical footprint + a bonus for heavy-vehicle count
    # ------------------------------------------------------------------
    base_impact = scored_df['predicted_violations'] * scored_df['avg_vehicle_weight']

    # If heavy_vehicle_count is available (from the new feature lookup), add its signal
    if 'heavy_vehicle_count' in scored_df.columns:
        base_impact = base_impact + scored_df['heavy_vehicle_count'] * 0.5

    # ------------------------------------------------------------------
    # 2. SPATIAL PENALTY
    #    Real junction  → +0.8 multiplier
    #    Choke ratio    → proportional to historical crossing/main-road violations
    # ------------------------------------------------------------------
    is_junction = scored_df.get('is_real_junction', pd.Series(0, index=scored_df.index))
    choke_ratio = scored_df.get('choke_violation_ratio', pd.Series(0, index=scored_df.index))
    spatial_penalty = 1.0 + (is_junction * 0.8) + choke_ratio

    # ------------------------------------------------------------------
    # 3. TEMPORAL PENALTY
    #    Peak hours   → 1.5 ×
    #    Night hours  → 0.8 × (suppressed — lower civilian risk)
    #    Other hours  → 1.0 ×
    # ------------------------------------------------------------------
    hour_series   = scored_df['hour']
    is_peak       = hour_series.isin(PEAK_HOURS).astype(float)
    is_night      = hour_series.isin(NIGHT_HOURS).astype(float)
    temporal_penalty = 1.0 + (is_peak * 0.5) - (is_night * 0.2)

    # ------------------------------------------------------------------
    # 4. RAW CPI
    # ------------------------------------------------------------------
    raw_cpi = base_impact * spatial_penalty * temporal_penalty

    # ------------------------------------------------------------------
    # 5. RESCALING — clip at 95th percentile so one mega-outlier can't
    #    flatten the rest of the board to near-zero.
    # ------------------------------------------------------------------
    clip_val = raw_cpi.quantile(0.95) if len(raw_cpi) >= 20 else raw_cpi.max()
    raw_cpi_clipped = raw_cpi.clip(upper=clip_val)
    max_cpi = raw_cpi_clipped.max()

    if max_cpi > 0:
        scored_df['cpi_score'] = (raw_cpi_clipped / max_cpi) * 100
    else:
        scored_df['cpi_score'] = 0.0

    # ------------------------------------------------------------------
    # 6. THREAT TIERS
    # ------------------------------------------------------------------
    conditions = [
        scored_df['cpi_score'] >= 67,
        scored_df['cpi_score'] >= 33,
        scored_df['cpi_score'] <  33,
    ]
    scored_df['threat_tier'] = np.select(conditions, ["Critical", "Elevated", "Low"], default="Low")

    # ------------------------------------------------------------------
    # 7. DOMINANT VEHICLE TYPE — three tiers now
    # ------------------------------------------------------------------
    avg_w = scored_df['avg_vehicle_weight']
    scored_df['dominant_vehicle_type'] = np.select(
        [avg_w >= 3.5, avg_w >= 2.0],
        ["Heavy (Buses/Tankers)", "Mixed (Cars/Autos)"],
        default="Light (Bikes/Scooters)"
    )

    return scored_df