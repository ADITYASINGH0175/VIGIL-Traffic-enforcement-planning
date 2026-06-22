import pandas as pd

# Threshold for heavy-duty tow requirement
HEAVY_FOOTPRINT_THRESHOLD = 3.5   # raised from 3.0 to match notebook's vehicle_weights

def assign_fleet(board: pd.DataFrame, n_heavy: int, n_light: int) -> pd.DataFrame:
    """
    Step 3: OPTIMIZER
    Greedy fleet-matching that now also considers the choke_violation_ratio so that
    high-choke junctions are nudged toward heavy trucks even when avg_vehicle_weight
    sits right on the threshold.

    Improvements vs. original:
    - HEAVY_FOOTPRINT_THRESHOLD raised to 3.5 to align with notebook vehicle weights
    - choke_violation_ratio tiebreaker: if ratio > 0.3 and weight is borderline, escalate
    - dispatch_priority column added so callers can see exact ranking logic
    - 'No Trucks Available' language replaced with 'Fleet Exhausted' for UI clarity
    """
    df = board.copy()

    if df.empty:
        return df

    # ------------------------------------------------------------------
    # Determine required truck type
    # ------------------------------------------------------------------
    if 'avg_vehicle_weight' in df.columns:
        choke = df.get('choke_violation_ratio', pd.Series(0, index=df.index))
        df['required_truck'] = df.apply(
            lambda r: "Heavy" if (
                pd.notnull(r['avg_vehicle_weight']) and (
                    r['avg_vehicle_weight'] >= HEAVY_FOOTPRINT_THRESHOLD
                    or (r['avg_vehicle_weight'] >= 2.5 and choke.get(r.name, 0) > 0.3)
                )
            ) else "Light",
            axis=1
        )
    elif 'dominant_vehicle_type' in df.columns:
        df['required_truck'] = df['dominant_vehicle_type'].apply(
            lambda v: "Heavy" if "Heavy" in str(v) else "Light"
        )
    else:
        df['required_truck'] = "Light"

    # ------------------------------------------------------------------
    # Greedy assignment (board assumed sorted highest → lowest CPI)
    # ------------------------------------------------------------------
    assigned, status, priority = [], [], []

    for rank, (_, row) in enumerate(df.iterrows(), start=1):
        req = row['required_truck']
        priority.append(rank)

        if req == "Heavy":
            if n_heavy > 0:
                assigned.append("Heavy Tow")
                status.append("Matched")
                n_heavy -= 1
            elif n_light > 0:
                assigned.append("Light Tow")
                status.append("Substitute (Downgrade)")
                n_light -= 1
            else:
                assigned.append("None")
                status.append("Fleet Exhausted")

        else:  # "Light"
            if n_light > 0:
                assigned.append("Light Tow")
                status.append("Matched")
                n_light -= 1
            elif n_heavy > 0:
                assigned.append("Heavy Tow")
                status.append("Substitute (Upgrade)")
                n_heavy -= 1
            else:
                assigned.append("None")
                status.append("Fleet Exhausted")

    df['assigned_truck']    = assigned
    df['dispatch_status']   = status
    df['dispatch_priority'] = priority

    return df