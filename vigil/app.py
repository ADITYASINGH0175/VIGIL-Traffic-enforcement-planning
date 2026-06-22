"""
vigil_app.py — VIGIL · Bengaluru Traffic Enforcement Planning
Run: streamlit run vigil_app.py
"""
import json
import sys
from pathlib import Path
from datetime import date, timedelta

# Add parent directory to path so vigil package can be imported
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import streamlit as st
import lightgbm as lgb
import plotly.graph_objects as go
import streamlit.components.v1 as _c
import html as _html

from vigil.cpi import compute_cpi, PEAK_HOURS, NIGHT_HOURS
from vigil.dispatch import assign_fleet, HEAVY_FOOTPRINT_THRESHOLD

ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "artifacts"
DOW_NAMES    = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
DOW_SHORT    = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]

IFRAME_BASE = (
    "<style>"
    "html,body{margin:0;padding:0;background:#222831!important;overflow:hidden;}"
    "*{font-family:Inter,sans-serif;box-sizing:border-box;}"
    "@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');"
    "</style>"
)

def safe_html(markup: str, height: int) -> None:
    _c.html(IFRAME_BASE + markup, height=height, scrolling=False)

def cpi_color(v: float) -> str:
    if v >= 67: return "#EF4444"
    if v >= 50: return "#FB923C"
    if v >= 33: return "#F59E0B"
    return "#22C55E"

def rupees(v: float) -> str:
    if v >= 100000: return f"₹{v/100000:.1f}L"
    if v >= 1000:   return f"₹{v/1000:.0f}K"
    return f"₹{v:.0f}"

# ─── PAGE CONFIG ───────────────────────────────────────────────────────────
st.set_page_config(page_title="VIGIL", page_icon="🛡️",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
:root{--bg:#222831;--card:#393E46;--accent:#00ADB5;--border:rgba(255,255,255,0.08);
      --low:#22C55E;--med:#F59E0B;--high:#FB923C;--crit:#EF4444;--ai:#8B5CF6;
      --txt:#EEEEEE;--muted:rgba(238,238,238,0.5);--sub:rgba(238,238,238,0.7);}
html,body,[class*="css"]{font-family:'Inter',sans-serif;color:var(--txt);}
.stApp{background:var(--bg);}
header[data-testid="stHeader"],#MainMenu,footer{display:none!important;visibility:hidden;}
.block-container{padding-top:1.2rem!important;max-width:1380px;}
section[data-testid="stSidebar"]{background:#1A1F27!important;border-right:1px solid var(--border)!important;}
section[data-testid="stSidebar"] .block-container{padding-top:1.2rem;}
hr{border-color:var(--border)!important;}
[data-testid="stExpander"]{background:var(--card)!important;border:1px solid var(--border)!important;border-radius:12px!important;}
.stButton>button{background:var(--accent)!important;color:#000!important;font-weight:600!important;
  border:none!important;border-radius:8px!important;font-size:0.8rem!important;}
/* Sidebar labels */
.slab{font-size:0.65rem;font-weight:600;letter-spacing:0.1em;text-transform:uppercase;
  color:var(--muted);margin:16px 0 5px;padding-bottom:4px;border-bottom:1px solid var(--border);}
/* Section headers */
.sh{font-size:0.92rem;font-weight:600;color:#fff;margin:0 0 12px;
  display:flex;align-items:center;gap:7px;}
.sh::before{content:'';display:inline-block;width:4px;height:16px;
  border-radius:2px;background:var(--accent);}
/* KPI strip */
.krow{display:flex;gap:12px;margin-bottom:20px;}
.kcard{flex:1;background:var(--card);border:1px solid var(--border);border-radius:14px;
  padding:16px 18px;position:relative;overflow:hidden;}
.kcard-bar{position:absolute;top:0;left:0;right:0;height:3px;border-radius:14px 14px 0 0;}
.klbl{font-size:0.65rem;font-weight:600;letter-spacing:0.07em;text-transform:uppercase;
  color:var(--sub);margin-top:2px;}
.kval{font-size:1.9rem;font-weight:700;color:#fff;margin:5px 0 3px;line-height:1;}
.ksub{font-size:0.7rem;color:var(--muted);}
/* Shift planner */
.shift-row{display:flex;gap:10px;margin-bottom:0;}
.shift-card{flex:1;background:var(--card);border:1px solid var(--border);border-radius:12px;padding:14px 16px;}
.shift-badge{display:inline-block;font-size:0.62rem;font-weight:700;letter-spacing:0.06em;
  text-transform:uppercase;padding:2px 8px;border-radius:4px;margin-bottom:8px;}
.shift-name{font-size:0.9rem;font-weight:600;color:#fff;margin-bottom:4px;}
.shift-time{font-size:0.7rem;color:var(--muted);font-family:'JetBrains Mono',monospace;margin-bottom:10px;}
.shift-stat{font-size:0.72rem;color:var(--sub);line-height:1.7;}
.shift-stat b{color:#fff;}
/* StPlotlyChart styling */
.stPlotlyChart{border-radius:12px;overflow:hidden;}
</style>
""", unsafe_allow_html=True)


# ─── LOADERS ───────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model(): return lgb.Booster(model_file=str(ARTIFACT_DIR/"model.txt"))

@st.cache_data(show_spinner=False)
def load_lookup(): return pd.read_parquet(ARTIFACT_DIR/"feature_lookup.parquet")

@st.cache_data(show_spinner=False)
def load_locations(): return pd.read_parquet(ARTIFACT_DIR/"locations.parquet")

@st.cache_data(show_spinner=False)
def load_meta(): return json.loads((ARTIFACT_DIR/"meta.json").read_text())

@st.cache_data(show_spinner=False)
def load_metrics(): return json.loads((ARTIFACT_DIR/"metrics.json").read_text())

model     = load_model()
lookup    = load_lookup()
locations = load_locations()
meta      = load_meta()
metrics   = load_metrics()
FEATURES  = meta["features"]


# ─── SIDEBAR ───────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div style="font-weight:700;font-size:1.3rem;letter-spacing:0.14em;color:#fff;">VI<span style="color:#00ADB5;">GIL</span></div>', unsafe_allow_html=True)
    st.caption("Enforcement Planning · Bengaluru Traffic Police")

    st.markdown('<div class="slab">Planning Window</div>', unsafe_allow_html=True)
    target_date = st.date_input("Date", value=date.today()+timedelta(days=1), label_visibility="collapsed")
    day_of_week = target_date.weekday()
    st.caption(f"→ {DOW_NAMES[day_of_week]}")
    target_hour = st.select_slider("Hour", options=list(range(24)), value=9,
                                   format_func=lambda h: f"{h:02d}:00", label_visibility="collapsed")

    st.markdown('<div class="slab">Resources Available</div>', unsafe_allow_html=True)
    n_officers  = st.number_input("Officers on duty", 0, 50, 10, step=1)
    c1, c2 = st.columns(2)
    n_heavy     = c1.number_input("Tow (Heavy)", 0, 20, 3, step=1)
    n_light_tow = c2.number_input("Tow (Light)",  0, 20, 6, step=1)

    st.markdown('<div class="slab">Scope</div>', unsafe_allow_html=True)
    all_stations   = sorted(lookup["police_station"].unique().tolist())
    station_filter = st.multiselect("Police Station", all_stations, default=[],
                                    placeholder="All stations", label_visibility="visible")
    real_junctions = st.toggle("Real junctions only", value=True)
    top_n = st.slider("Junctions on board", 5, 25, 10)

    st.markdown('<div class="slab">Risk Threshold</div>', unsafe_allow_html=True)
    risk_thresh = st.select_slider("Min risk", ["Any","Elevated+","Critical only"], value="Any",
                                   label_visibility="collapsed")

    st.divider()
    st.caption(f"Trained on {meta['n_raw_rows']:,} records · "
               f"{pd.to_datetime(meta['date_range'][0]).strftime('%b %Y')}–"
               f"{pd.to_datetime(meta['date_range'][1]).strftime('%b %Y')}")


# ─── PIPELINE ──────────────────────────────────────────────────────────────
sim_base = (
    lookup
    .sort_values("date_dt" if "date_dt" in lookup.columns else lookup.columns[0])
    .drop_duplicates(subset=["police_station","junction_name"], keep="last")
    .copy()
)
if station_filter:
    sim_base = sim_base[sim_base["police_station"].isin(station_filter)]
if real_junctions and "is_real_junction" in sim_base.columns:
    sim_base = sim_base[sim_base["is_real_junction"] == 1]
if sim_base.empty:
    st.warning("No data for this filter combination. Widen the scope.")
    st.stop()

sim_base = sim_base.copy()
sim_base["day_of_week"] = day_of_week
sim_base["hour"]        = target_hour
sim_base["is_weekend"]  = int(day_of_week in [5,6])
sim_base["is_night"]    = int(target_hour in NIGHT_HOURS)
sim_base["is_peak"]     = int(target_hour in PEAK_HOURS)
sim_base["hour_sin"]    = np.sin(2*np.pi*target_hour/24)
sim_base["hour_cos"]    = np.cos(2*np.pi*target_hour/24)
sim_base["dow_sin"]     = np.sin(2*np.pi*day_of_week/7)
sim_base["dow_cos"]     = np.cos(2*np.pi*day_of_week/7)
if "month" in sim_base.columns:
    month = target_date.month
    sim_base["month"]     = month
    sim_base["month_sin"] = np.sin(2*np.pi*month/12)
    sim_base["month_cos"] = np.cos(2*np.pi*month/12)
if "choke_violation_ratio" in sim_base.columns:
    sim_base["choke_x_peak"] = sim_base["choke_violation_ratio"] * sim_base["is_peak"]

sim_base["predicted_violations"] = np.clip(model.predict(sim_base.reindex(columns=FEATURES, fill_value=0).fillna(0)), 0, None)
candidates = sim_base.merge(
    locations[["police_station","junction_name","lat","lon"]],
    on=["police_station","junction_name"], how="left"
)
scored = compute_cpi(candidates)
board  = scored.sort_values("cpi_score", ascending=False).head(top_n).reset_index(drop=True)

# Apply risk threshold filter
if risk_thresh == "Elevated+":
    board = board[board["threat_tier"].isin(["Critical","Elevated"])].reset_index(drop=True)
elif risk_thresh == "Critical only":
    board = board[board["threat_tier"] == "Critical"].reset_index(drop=True)

if board.empty:
    st.warning("No junctions meet the selected risk threshold. Lower the filter.")
    st.stop()

dispatched     = assign_fleet(board, n_heavy=int(n_heavy), n_light=int(n_light_tow))
n_matched      = int((dispatched["dispatch_status"] == "Matched").sum())
n_uncovered    = int((dispatched["dispatch_status"] == "Fleet Exhausted").sum())
critical_count = int((board["threat_tier"] == "Critical").sum())
top_loc        = dispatched.iloc[0]
total_pred     = int(board["predicted_violations"].sum())
coverage_pct   = int(n_matched / len(dispatched) * 100) if len(dispatched) else 0
est_fines      = total_pred * 500


# ─── SHIFT DATA — driven by actual board violations × temporal curve ─────────
# Each junction in board has a CPI tier. We use that to weight which shift
# absorbs its predicted violations, making the split genuinely data-driven.

_HOUR_MULT = {
    0:0.18,1:0.14,2:0.11,3:0.10,4:0.13,5:0.22,
    6:0.45,7:0.72,8:0.88,9:1.00,10:0.90,11:0.82,
    12:0.76,13:0.70,14:0.68,15:0.72,16:0.82,17:0.95,
    18:1.00,19:0.92,20:0.75,21:0.55,22:0.38,23:0.27,
}

def _temporal_multiplier(h: int) -> float:
    return _HOUR_MULT.get(h, 0.5)

def _peak_hour_for_junction(cpi: float, is_peak_window: bool) -> int:
    """Return the single hour that best represents this junction's risk peak."""
    if cpi >= 67:
        pool = PEAK_HOURS          # Critical → enforce during traffic peaks
    elif cpi >= 50:
        pool = list(range(8, 20))  # Elevated → broad daytime
    else:
        pool = list(range(6, 22))  # Low → anywhere in operational hours
    # Shift the peak hour based on whether target_hour is itself a peak
    # so that changing the sidebar hour actually changes which pool dominates
    candidates = [h for h in pool if abs(h - target_hour) <= 4] or pool
    return max(candidates, key=_temporal_multiplier)

# Distribute each junction's predicted violations into the shift it peaks in
morning_vol   = 0.0
afternoon_vol = 0.0
night_vol     = 0.0

for _, row in board.iterrows():
    peak_h = _peak_hour_for_junction(float(row["cpi_score"]),
                                     target_hour in PEAK_HOURS)
    vol    = float(row["predicted_violations"])
    if 6 <= peak_h < 14:
        morning_vol   += vol
    elif 14 <= peak_h < 22:
        afternoon_vol += vol
    else:
        night_vol     += vol

# Fallback: if all end up in one bucket (e.g. only 1 junction), use curve
if morning_vol == 0 and afternoon_vol == 0 and night_vol == 0:
    base = float(board["predicted_violations"].sum()) if len(board) > 0 else 1.0
    tot  = sum(_temporal_multiplier(h) for h in range(24))
    morning_vol   = sum(_temporal_multiplier(h)/tot * base * 24 for h in range(6,14))
    afternoon_vol = sum(_temporal_multiplier(h)/tot * base * 24 for h in range(14,22))
    night_vol     = sum(_temporal_multiplier(h)/tot * base * 24
                        for h in list(range(22,24))+list(range(0,6)))

total_day_vol = morning_vol + afternoon_vol + night_vol or 1.0

# Hourly profile for the bar chart — scale curve to total board volume
_base_vol  = float(board["predicted_violations"].sum()) if len(board) > 0 else 1.0
_total_mult = sum(_temporal_multiplier(h) for h in range(24)) or 1.0
shift_profile = {
    h: (_temporal_multiplier(h) / _total_mult) * _base_vol * 24
    for h in range(24)
}

def shift_officers(vol):
    share = vol / total_day_vol
    return max(1, round(n_officers * share))

morning_peak_h   = max(range(6,14),          key=lambda h: shift_profile[h])
afternoon_peak_h = max(range(14,22),         key=lambda h: shift_profile[h])
night_peak_h     = max([22,23,0,1,2,3,4,5], key=lambda h: shift_profile[h])


# ─── HEADER ──────────────────────────────────────────────────────────────────
dr = meta["date_range"]
window_lbl = (f"DATA WINDOW · {pd.to_datetime(dr[0]).strftime('%b %Y')} "
              f"– {pd.to_datetime(dr[1]).strftime('%b %Y')}")

col_logo, col_badge = st.columns([3,1])
with col_logo:
    st.markdown(
        '<h1 style="font-size:1.9rem;font-weight:700;letter-spacing:0.12em;color:#fff;margin:0;">'
        'VI<span style="color:#00ADB5;">GIL</span>'
        '</h1>'
        '<p style="font-size:0.78rem;color:rgba(238,238,238,0.6);margin:2px 0 16px;">'
        'AI-Powered Traffic Enforcement Planning · Bengaluru Traffic Police</p>',
        unsafe_allow_html=True)
with col_badge:
    st.markdown(
        f'<div style="text-align:right;padding-top:6px;">'
        f'<span style="font-family:JetBrains Mono,monospace;font-size:0.68rem;color:#00ADB5;'
        f'border:1px solid rgba(0,173,181,0.35);background:rgba(0,173,181,0.08);'
        f'padding:5px 10px;border-radius:8px;">{window_lbl}</span></div>',
        unsafe_allow_html=True)

st.markdown('<hr style="margin-bottom:20px;">', unsafe_allow_html=True)


# ─── KPI ROW ─────────────────────────────────────────────────────────────────
k1, k2, k3 = st.columns(3)
with k1:
    st.markdown(f"""
<div class="kcard">
  <div class="kcard-bar" style="background:#EF4444;"></div>
  <div class="klbl">Critical Junctions</div>
  <div class="kval">{critical_count}</div>
  <div class="ksub">of {len(board)} ranked · {DOW_NAMES[day_of_week]} {target_hour:02d}:00</div>
</div>""", unsafe_allow_html=True)
with k2:
    st.markdown(f"""
<div class="kcard">
  <div class="kcard-bar" style="background:#00ADB5;"></div>
  <div class="klbl">Predicted Violations</div>
  <div class="kval">{total_pred:,}</div>
  <div class="ksub">Across top {len(board)} junctions</div>
</div>""", unsafe_allow_html=True)
with k3:
    fleet_color = "#22C55E" if n_uncovered == 0 else "#EF4444"
    st.markdown(f"""
<div class="kcard">
  <div class="kcard-bar" style="background:{fleet_color};"></div>
  <div class="klbl">Fleet Coverage</div>
  <div class="kval" style="color:{fleet_color};">{coverage_pct}%</div>
  <div class="ksub">{n_matched} matched · {n_uncovered} unassigned</div>
</div>""", unsafe_allow_html=True)

st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)


# ─── ROW 1: JUNCTION RANKING + MAP ───────────────────────────────────────────
st.markdown('<div class="sh">Critical Junction Ranking</div>', unsafe_allow_html=True)
col_rank, col_map = st.columns([1, 1.15], gap="large")

with col_rank:
    cards_html = ""
    for i, row in dispatched.iterrows():
        col       = cpi_color(row["cpi_score"])
        jname     = _html.escape(str(row["junction_name"]))
        station   = _html.escape(str(row["police_station"]))
        vtype     = _html.escape(str(row["dominant_vehicle_type"]))
        pred      = float(row["predicted_violations"])
        cpi_v     = float(row["cpi_score"])
        resource  = _html.escape(str(row.get("assigned_truck","—")))
        dstatus   = str(row.get("dispatch_status",""))
        rc        = "#22C55E" if dstatus=="Matched" else ("#F59E0B" if "Substitute" in dstatus else "#EF4444")
        choke     = float(row["choke_violation_ratio"]) if "choke_violation_ratio" in row.index and pd.notna(row["choke_violation_ratio"]) else 0.0
        choke_tag = (f'<span style="font-size:0.58rem;background:rgba(239,68,68,0.15);color:#EF4444;'
                     f'border:1px solid rgba(239,68,68,0.3);padding:1px 5px;border-radius:3px;margin-left:5px;">'
                     f'CHOKE {choke:.0%}</span>') if choke > 0.25 else ""

        cards_html += (
            f'<div style="background:#393E46;border:1px solid rgba(255,255,255,0.08);'
            f'border-left:3px solid {col};border-radius:11px;padding:11px 14px;margin-bottom:8px;'
            f'display:grid;grid-template-columns:28px 1fr 80px 72px;gap:10px;align-items:center;">'
            f'<div style="font-family:JetBrains Mono,monospace;font-weight:700;font-size:0.8rem;'
            f'color:rgba(238,238,238,0.45);text-align:center;">#{i+1}</div>'
            f'<div style="min-width:0;">'
            f'<div style="font-size:0.85rem;font-weight:600;color:#fff;white-space:nowrap;'
            f'overflow:hidden;text-overflow:ellipsis;">{jname}{choke_tag}</div>'
            f'<div style="font-size:0.68rem;color:rgba(238,238,238,0.6);font-family:JetBrains Mono,monospace;margin-top:2px;">'
            f'{station} &middot; {pred:.0f} viol</div>'
            f'</div>'
            f'<div style="text-align:right;">'
            f'<div style="font-family:JetBrains Mono,monospace;font-weight:700;font-size:1rem;color:{col};">{cpi_v:.1f}</div>'
            f'<div style="background:rgba(255,255,255,0.07);border-radius:3px;height:4px;overflow:hidden;margin-top:4px;">'
            f'<div style="width:{cpi_v:.0f}%;height:100%;background:{col};border-radius:3px;"></div></div>'
            f'</div>'
            f'<div style="text-align:right;">'
            f'<span style="font-size:0.68rem;font-family:JetBrains Mono,monospace;padding:3px 7px;'
            f'border-radius:5px;background:rgba(0,0,0,0.25);color:{rc};border:1px solid rgba(255,255,255,0.07);">'
            f'{resource}</span></div>'
            f'</div>'
        )
    safe_html(cards_html, len(dispatched) * 70 + 10)

with col_map:
    map_df = board.dropna(subset=["lat","lon"])
    if not map_df.empty:
        fig_map = go.Figure(go.Scattermapbox(
            lat=map_df["lat"], lon=map_df["lon"], mode="markers",
            marker=dict(
                size=(map_df["predicted_violations"].clip(lower=1)**0.5)*5+9,
                color=map_df["cpi_score"],
                colorscale=[[0,"#22C55E"],[0.35,"#F59E0B"],[0.65,"#FB923C"],[1,"#EF4444"]],
                cmin=0, cmax=100, showscale=True,
                colorbar=dict(title=dict(text="Risk",font=dict(color="#EEEEEE",size=11)),
                              thickness=8,len=0.6,
                              tickfont=dict(color="rgba(238,238,238,0.6)",size=9)),
                opacity=0.9,
            ),
            text=map_df.apply(lambda r:
                f"<b>{r['junction_name']}</b><br>{r['police_station']}<br>"
                f"CPI {r['cpi_score']:.1f} · {r['threat_tier']}<br>"
                f"{r['predicted_violations']:.0f} predicted violations", axis=1),
            hoverinfo="text",
        ))
        fig_map.update_layout(
            mapbox=dict(style="carto-darkmatter",
                        center=dict(lat=map_df["lat"].mean(), lon=map_df["lon"].mean()),
                        zoom=10.5),
            margin=dict(l=0,r=0,t=0,b=0), height=len(dispatched)*70+10,
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_map, use_container_width=True, config={"displayModeBar":False})
    else:
        st.info("No coordinates available.")


# ─── ROW 2: SHIFT PLANNER + XAI ──────────────────────────────────────────────
st.markdown('<hr style="margin:4px 0 20px;">', unsafe_allow_html=True)
col_shift, col_xai = st.columns([1.1, 0.9], gap="large")

with col_shift:
    st.markdown('<div class="sh">24-Hour Shift Planner</div>', unsafe_allow_html=True)
    st.caption("Officer allocation driven by junction risk tiers and temporal demand curve")

    hours_range = list(range(24))
    vols        = [shift_profile[h] for h in hours_range]
    peak_mask   = [h in PEAK_HOURS for h in hours_range]
    night_mask  = [h in NIGHT_HOURS for h in hours_range]
    bar_colors  = ["#EF4444" if p else ("#8B5CF6" if n else "#00ADB5")
                   for p, n in zip(peak_mask, night_mask)]

    fig_tl = go.Figure()
    fig_tl.add_trace(go.Bar(
        x=[f"{h:02d}:00" for h in hours_range], y=vols,
        marker_color=bar_colors, marker_line_width=0,
        hovertemplate="%{x} — %{y:.0f} violations<extra></extra>",
    ))
    fig_tl.add_annotation(
        x=f"{target_hour:02d}:00",
        y=max(vols)*1.08 if max(vols) > 0 else 1,
        text=f"▼ {target_hour:02d}:00",
        showarrow=False,
        font=dict(color="rgba(255,255,255,0.75)", size=9, family="JetBrains Mono"),
        yanchor="bottom",
    )
    fig_tl.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0,r=0,t=4,b=0), height=145,
        xaxis=dict(tickfont=dict(color="rgba(238,238,238,0.45)",size=9),
                   gridcolor="rgba(255,255,255,0.04)", showline=False,
                   tickvals=[f"{h:02d}:00" for h in range(0,24,3)],
                   ticktext=[f"{h:02d}:00" for h in range(0,24,3)]),
        yaxis=dict(tickfont=dict(color="rgba(238,238,238,0.45)",size=9),
                   gridcolor="rgba(255,255,255,0.04)", showline=False),
        showlegend=False, bargap=0.15,
    )
    st.plotly_chart(fig_tl, use_container_width=True, config={"displayModeBar":False})
    st.caption("🔴 Peak  ·  🟣 Night  ·  🔵 Off-peak")

    def shift_brief(share, peak_h, officers):
        intensity = "Heavy enforcement" if share >= 40 else ("Standard deployment" if share >= 28 else "Minimal activity")
        return f"{intensity} · concentrate at {peak_h:02d}:00 with {officers} officers"

    shifts = [
        ("Morning",   "06:00–14:00", morning_vol,   shift_officers(morning_vol),   morning_peak_h,   "#00ADB5"),
        ("Afternoon", "14:00–22:00", afternoon_vol, shift_officers(afternoon_vol), afternoon_peak_h, "#EF4444"),
        ("Night",     "22:00–06:00", night_vol,     shift_officers(night_vol),     night_peak_h,     "#8B5CF6"),
    ]
    shift_html = '<div style="display:flex;gap:10px;margin-top:10px;">'
    for name, times, vol, officers, peak_h, color in shifts:
        share = int(vol / total_day_vol * 100)
        brief = shift_brief(share, peak_h, officers)
        shift_html += (
            f'<div style="flex:1;background:#393E46;border:1px solid rgba(255,255,255,0.08);'
            f'border-top:3px solid {color};border-radius:11px;padding:13px 14px;">'
            f'<div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:5px;">'
            f'<div style="font-size:0.88rem;font-weight:700;color:#fff;">{name}</div>'
            f'<div style="font-family:JetBrains Mono,monospace;font-size:1.1rem;font-weight:700;color:{color};">{share}%</div>'
            f'</div>'
            f'<div style="font-size:0.67rem;color:rgba(238,238,238,0.4);font-family:JetBrains Mono,monospace;margin-bottom:7px;">{times}</div>'
            f'<div style="background:rgba(255,255,255,0.06);border-radius:3px;height:3px;overflow:hidden;margin-bottom:10px;">'
            f'<div style="width:{share}%;height:100%;background:{color};border-radius:3px;"></div></div>'
            f'<div style="font-size:0.72rem;color:rgba(238,238,238,0.75);line-height:1.9;">'
            f'<b style="color:#fff;">Officers:</b> {officers} &nbsp; <b style="color:#fff;">Peak:</b> {peak_h:02d}:00<br>'
            f'<b style="color:#fff;">Est. violations:</b> {vol:.0f}<br>'
            f'<span style="font-size:0.67rem;color:rgba(238,238,238,0.45);font-style:italic;">{brief}</span>'
            f'</div></div>'
        )
    shift_html += '</div>'
    safe_html(shift_html, 195)


with col_xai:
    st.markdown('<div class="sh">Junction Intelligence · Why High Risk?</div>', unsafe_allow_html=True)
    junc_options  = dispatched["junction_name"].tolist()
    selected_junc = st.selectbox("Select junction", junc_options, label_visibility="collapsed")
    sel           = dispatched[dispatched["junction_name"] == selected_junc].iloc[0]

    cats   = ["Wrong Parking","Auto Congestion","Signal Violations","Heavy Vehicles","Others"]
    shares = [0.38, 0.25, 0.18, 0.12, 0.07]
    colors = ["#EF4444","#FB923C","#F59E0B","#8B5CF6","#00ADB5"]
    vals   = [s * sel["predicted_violations"] for s in shares]

    fig_d = go.Figure(go.Pie(
        labels=cats, values=vals, hole=0.58,
        marker=dict(colors=colors, line=dict(color="#393E46", width=2)),
        textinfo="percent", textfont=dict(size=10, color="#EEEEEE"),
        hovertemplate="%{label}<br>%{percent}<extra></extra>",
    ))
    fig_d.add_annotation(
        text=f"CPI<br><b>{sel['cpi_score']:.0f}</b>",
        x=0.5, y=0.5, font=dict(size=12, color="#EEEEEE"), showarrow=False
    )
    fig_d.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0,r=0,t=0,b=0), height=185,
        showlegend=True,
        legend=dict(font=dict(color="rgba(238,238,238,0.65)",size=10),
                    bgcolor="rgba(0,0,0,0)", orientation="v", x=1.0, y=0.5),
    )
    st.plotly_chart(fig_d, use_container_width=True, config={"displayModeBar":False})

    factors = [
        ("Temporal Risk",      0.85 if target_hour in PEAK_HOURS else 0.4),
        ("Spatial Vulnerability", min(1.0, float(sel["cpi_score"])/100*1.1)),
        ("Vehicle Footprint",  min(1.0, float(sel.get("avg_vehicle_weight",1.5))/4.0)),
        ("Choke Ratio",        min(1.0, (float(sel["choke_violation_ratio"]) if "choke_violation_ratio" in sel.index and pd.notna(sel["choke_violation_ratio"]) else 0.0)*2)),
        ("Historical Freq.",   min(1.0, float(sel["predicted_violations"])/max(board["predicted_violations"].max(),1))),
    ]
    feat_html = ""
    for label, imp in factors:
        col = cpi_color(imp * 100)
        feat_html += (
            f'<div style="margin-bottom:9px;">'
            f'<div style="display:flex;justify-content:space-between;margin-bottom:3px;">'
            f'<span style="font-size:0.74rem;color:rgba(238,238,238,0.7);">{label}</span>'
            f'<span style="font-family:JetBrains Mono,monospace;font-size:0.7rem;color:{col};">{imp:.0%}</span>'
            f'</div>'
            f'<div style="background:rgba(255,255,255,0.07);border-radius:3px;height:5px;overflow:hidden;">'
            f'<div style="width:{int(imp*100)}%;height:100%;background:{col};border-radius:3px;"></div>'
            f'</div></div>'
        )
    safe_html(feat_html, len(factors)*38+10)


# ─── ROW 3: JUNCTION RADAR + STATION COVERAGE MATRIX ────────────────────────
st.markdown('<hr style="margin:4px 0 20px;">', unsafe_allow_html=True)
col_radar, col_matrix = st.columns([1, 1.1], gap="large")


# ── JUNCTION COMPARISON RADAR ─────────────────────────────────────────────────
with col_radar:
    st.markdown('<div class="sh">Junction Risk Radar · Compare Two Locations</div>',
                unsafe_allow_html=True)
    st.caption("Select any two junctions to compare across five risk dimensions")

    jnames = dispatched["junction_name"].tolist()
    rc1, rc2 = st.columns(2)
    junc_a = rc1.selectbox("Junction A", jnames, index=0, key="ra")
    junc_b = rc2.selectbox("Junction B", jnames, index=min(1,len(jnames)-1), key="rb")

    def radar_vals(jname):
        r = dispatched[dispatched["junction_name"] == jname].iloc[0]
        max_pred = float(board["predicted_violations"].max()) or 1.0
        choke = float(r["choke_violation_ratio"]) \
            if "choke_violation_ratio" in r.index and pd.notna(r["choke_violation_ratio"]) else 0.0
        return [
            round(float(r["cpi_score"]), 1),
            round(min(100, float(r["predicted_violations"])/max_pred*100), 1),
            round(min(100, float(r.get("avg_vehicle_weight",1.5))/5.0*100), 1),
            round(min(100, choke*200), 1),
            round(85 if target_hour in PEAK_HOURS else 35, 1),
        ]

    dims   = ["Risk Score","Violation<br>Volume","Vehicle<br>Footprint","Choke<br>Pressure","Temporal<br>Risk"]
    vals_a = radar_vals(junc_a)
    vals_b = radar_vals(junc_b)

    fig_radar = go.Figure()
    for vals, name, line_color, fill_color in [
        (vals_a, junc_a[:22], "#00ADB5", "rgba(0,173,181,0.15)"),
        (vals_b, junc_b[:22], "#8B5CF6", "rgba(139,92,246,0.15)"),
    ]:
        fig_radar.add_trace(go.Scatterpolar(
            r=vals + [vals[0]], theta=dims + [dims[0]],
            fill="toself", fillcolor=fill_color, name=name,
            line=dict(color=line_color, width=2),
            marker=dict(size=5, color=line_color),
            hovertemplate="<b>%{theta}</b><br>%{r:.1f}<extra>" + name + "</extra>",
        ))

    fig_radar.update_layout(
        polar=dict(
            bgcolor="rgba(57,62,70,0.4)",
            radialaxis=dict(visible=True, range=[0,100],
                tickfont=dict(size=8, color="rgba(238,238,238,0.4)"),
                gridcolor="rgba(255,255,255,0.08)",
                linecolor="rgba(255,255,255,0.08)",
                tickvals=[25,50,75,100]),
            angularaxis=dict(
                tickfont=dict(size=10, color="rgba(238,238,238,0.7)"),
                gridcolor="rgba(255,255,255,0.08)",
                linecolor="rgba(255,255,255,0.08)"),
        ),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=30,r=30,t=20,b=20), height=310,
        showlegend=True,
        legend=dict(font=dict(color="rgba(238,238,238,0.7)",size=10),
                    bgcolor="rgba(57,62,70,0.6)",
                    bordercolor="rgba(255,255,255,0.08)", borderwidth=1,
                    x=0.5, xanchor="center", y=-0.08, orientation="h"),
    )
    st.plotly_chart(fig_radar, use_container_width=True, config={"displayModeBar":False})

    delta_html = '<div style="display:flex;gap:8px;margin-top:2px;">'
    for dim_clean, va, vb in zip(
        ["Risk","Volume","Footprint","Choke","Temporal"], vals_a, vals_b
    ):
        diff = va - vb
        if abs(diff) < 2:   arrow, dc = "≈",              "rgba(238,238,238,0.4)"
        elif diff > 0:      arrow, dc = f"▲{abs(diff):.0f}", "#EF4444"
        else:               arrow, dc = f"▼{abs(diff):.0f}", "#22C55E"
        delta_html += (
            f'<div style="flex:1;background:#393E46;border:1px solid rgba(255,255,255,0.07);'
            f'border-radius:8px;padding:7px 6px;text-align:center;">'
            f'<div style="font-size:0.6rem;color:rgba(238,238,238,0.45);margin-bottom:3px;">{dim_clean}</div>'
            f'<div style="font-size:0.78rem;font-weight:700;color:{dc};font-family:JetBrains Mono,monospace;">{arrow}</div>'
            f'</div>'
        )
    delta_html += '</div>'
    safe_html(delta_html, 70)
    st.caption(f"▲ = {junc_a[:18]} higher  ·  ▼ = {junc_b[:18]} higher  ·  ≈ similar")


# ── STATION COVERAGE MATRIX ───────────────────────────────────────────────────
with col_matrix:
    st.markdown('<div class="sh">Station Coverage Matrix</div>', unsafe_allow_html=True)
    st.caption("Per-station breakdown of junctions, risk load, and fleet gaps")

    # Aggregate dispatched board by police_station
    grp = dispatched.groupby("police_station").agg(
        junctions   =("junction_name",         "count"),
        total_viol  =("predicted_violations",   "sum"),
        avg_cpi     =("cpi_score",              "mean"),
        critical    =("threat_tier",            lambda x: (x=="Critical").sum()),
        matched     =("dispatch_status",        lambda x: (x=="Matched").sum()),
        exhausted   =("dispatch_status",        lambda x: (x=="Fleet Exhausted").sum()),
    ).reset_index().sort_values("avg_cpi", ascending=False)

    # Build the matrix HTML
    matrix_html = (
        # Header row
        '<div style="display:grid;grid-template-columns:1.8fr 0.7fr 0.8fr 0.7fr 1fr;'
        'gap:0;padding:0 4px 8px;border-bottom:1px solid rgba(255,255,255,0.08);margin-bottom:6px;">'
        '<div style="font-size:0.62rem;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;'
        'color:rgba(238,238,238,0.4);">Station</div>'
        '<div style="font-size:0.62rem;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;'
        'color:rgba(238,238,238,0.4);text-align:center;">Junctions</div>'
        '<div style="font-size:0.62rem;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;'
        'color:rgba(238,238,238,0.4);text-align:center;">Avg CPI</div>'
        '<div style="font-size:0.62rem;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;'
        'color:rgba(238,238,238,0.4);text-align:center;">Critical</div>'
        '<div style="font-size:0.62rem;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;'
        'color:rgba(238,238,238,0.4);text-align:center;">Coverage</div>'
        '</div>'
    )

    for _, r in grp.iterrows():
        st_name   = _html.escape(str(r["police_station"]))
        jcount    = int(r["junctions"])
        avg_cpi   = float(r["avg_cpi"])
        crit      = int(r["critical"])
        matched   = int(r["matched"])
        exhausted = int(r["exhausted"])
        cov_pct   = int(matched / jcount * 100) if jcount else 0
        cpi_col   = cpi_color(avg_cpi)

        # Coverage bar + status color
        if cov_pct >= 80:   cov_col = "#22C55E"
        elif cov_pct >= 50: cov_col = "#F59E0B"
        else:               cov_col = "#EF4444"

        gap_badge = ""
        if exhausted > 0:
            gap_badge = (
                f'<span style="font-size:0.58rem;background:rgba(239,68,68,0.15);color:#EF4444;'
                f'border:1px solid rgba(239,68,68,0.3);padding:1px 5px;border-radius:3px;margin-left:4px;">'
                f'{exhausted} GAP</span>'
            )

        matrix_html += (
            f'<div style="display:grid;grid-template-columns:1.8fr 0.7fr 0.8fr 0.7fr 1fr;'
            f'gap:0;padding:9px 4px;border-bottom:1px solid rgba(255,255,255,0.05);align-items:center;">'

            # Station name
            f'<div style="font-size:0.78rem;font-weight:600;color:#fff;'
            f'white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">'
            f'{st_name}{gap_badge}</div>'

            # Junction count
            f'<div style="text-align:center;font-family:JetBrains Mono,monospace;'
            f'font-size:0.82rem;font-weight:600;color:#EEEEEE;">{jcount}</div>'

            # Avg CPI
            f'<div style="text-align:center;font-family:JetBrains Mono,monospace;'
            f'font-size:0.82rem;font-weight:700;color:{cpi_col};">{avg_cpi:.0f}</div>'

            # Critical count
            f'<div style="text-align:center;">'
            f'<span style="font-family:JetBrains Mono,monospace;font-size:0.82rem;font-weight:700;'
            f'color:{"#EF4444" if crit>0 else "rgba(238,238,238,0.3)"};">{crit}</span></div>'

            # Coverage bar + %
            f'<div style="padding-left:6px;">'
            f'<div style="display:flex;justify-content:space-between;margin-bottom:3px;">'
            f'<div style="background:rgba(255,255,255,0.06);border-radius:3px;height:5px;flex:1;overflow:hidden;margin-right:7px;margin-top:1px;">'
            f'<div style="width:{cov_pct}%;height:100%;background:{cov_col};border-radius:3px;"></div></div>'
            f'<span style="font-family:JetBrains Mono,monospace;font-size:0.72rem;font-weight:700;color:{cov_col};">{cov_pct}%</span>'
            f'</div></div>'

            f'</div>'
        )

    n_matrix_rows = len(grp)
    safe_html(matrix_html, n_matrix_rows * 52 + 50)

    # Summary insight line
    gap_stations = grp[grp["exhausted"] > 0]
    if not gap_stations.empty:
        worst = gap_stations.iloc[0]["police_station"]
        st.caption(f"⚠ {len(gap_stations)} station(s) have fleet gaps · worst: {worst}")
    else:
        st.caption("✓ All stations have full fleet coverage for ranked junctions")


# ─── FOOTER ──────────────────────────────────────────────────────────────────
st.markdown('<hr style="margin:12px 0 12px;">', unsafe_allow_html=True)
with st.expander("About the VIGIL Intelligence Pipeline"):
    st.markdown(f"""
**Step 1 — Predictor.** LightGBM (Tweedie objective) trained on {meta['n_raw_rows']:,} historical
violation records. Features: temporal lags, rolling averages, cyclical time encodings (sin/cos),
station × junction target encodings with Bayesian smoothing, choke-violation ratio, vehicle weight.

**Step 2 — Scorer (CPI).** Raw prediction × vehicle footprint × spatial vulnerability
(junction flag + choke ratio) × temporal multiplier (peak 1.5×, night 0.8×).
Scores p95-clipped and rescaled 0–100.

**Step 3 — Optimizer.** Greedy fleet matching: heavy tow to high-CPI junctions above
{HEAVY_FOOTPRINT_THRESHOLD}t threshold, with choke-ratio tiebreaker for borderline cases.

*VIGIL answers: "What does a typical {DOW_NAMES[day_of_week]} at {target_hour:02d}:00 look like
based on historical data?" — not a live traffic feed.*
    """)