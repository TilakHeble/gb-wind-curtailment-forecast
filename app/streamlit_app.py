"""GB wind curtailment forecast dashboard.

Reads precomputed forecasts and summaries from app/data and outputs/tables. The what-if tab runs the saved LightGBM
model live; the deep learning forecasts are precomputed, so the app needs no PyTorch.
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA, T, MOD = ROOT / "app" / "data", ROOT / "outputs" / "tables", ROOT / "outputs" / "models"
BLUE, DARK, ORANGE, GREEN, GREY = "#6baed6", "#08519c", "#e6550d", "#31a354", "#bdbdbd"
NAMES = {"persistence": "Persistence (2 days earlier)", "wind_curve": "Wind-forecast curve",
         "lgb_strict": "LightGBM", "lstm_strict": "LSTM", "transformer_strict": "Transformer",
         "lgb_weather": "LightGBM + weather", "lstm_weather": "LSTM + weather",
         "transformer_weather": "Transformer + weather"}

st.set_page_config(page_title="GB wind curtailment forecast", page_icon="🌬️", layout="wide")


@st.cache_data
def load():
    f = pd.read_parquet(DATA / "forecasts.parquet")
    f["local"] = f.start.dt.tz_convert("Europe/London")
    return {
        "f": f,
        "monthly": pd.read_csv(DATA / "monthly.csv"),
        "hour_month": pd.read_csv(DATA / "hour_month.csv", index_col=0),
        "bins": pd.read_csv(DATA / "wind_bins.csv"),
        "grid": pd.read_csv(DATA / "scot_eng_grid.csv"),
        "shape": pd.read_csv(DATA / "demand_shape.csv", index_col=0),
        "latest": pd.read_csv(DATA / "latest.csv", index_col=0).iloc[:, 0],
        "farms": pd.read_csv(T / "top_curtailed_farms_2025.csv"),
        "bench": pd.read_csv(T / "benchmark_summary.csv"),
        "intervals": pd.read_csv(T / "intervals.csv"),
        "imp": pd.read_csv(T / "importance_lgb_weather.csv", index_col=0)["gain"],
    }


@st.cache_resource
def lgb_model():
    return joblib.load(MOD / "lgb_strict.joblib")


tb = load()
f = tb["f"]
m = tb["monthly"]

st.title("GB wind curtailment forecast")
st.caption("How much wind will Great Britain pay to switch off tomorrow, half hour by half hour? Elexon market data "
           "and Open-Meteo weather, January 2022 to November 2026. "
           "[Code and method](https://github.com/TilakHeble/gb-wind-curtailment-forecast)")

k1, k2, k3, k4 = st.columns(4)
yr = m.assign(year=m.month.str[:4]).groupby("year").gwh.sum() / 1000
k1.metric("Curtailed in 2025", f"{yr.get('2025', np.nan):.1f} TWh", f"{yr['2025'] / yr['2022'] - 1:+.0%} vs 2022")
k2.metric("Curtailed Jan-Nov 2026", f"{yr.get('2026', np.nan):.1f} TWh")
k3.metric("Half hours with curtailment, 2026", f"{m[m.month.str.startswith('2026')].share.mean():.0%}")
best = tb["bench"].query("inputs == 'strict day-ahead'").sort_values("mae_mwh").iloc[0]
k4.metric("Best day-ahead model (test)", best["name"], f"MAE {best.mae_mwh:.0f} MWh per half hour", delta_color="off", delta_arrow="off")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Forecast explorer", "Trends and wind farms", "What drives it", "What if?",
                                        "Model performance"])

# ----------------------------------------------------------------------------- 1. explorer
with tab1:
    st.subheader("Forecast against what happened, any day from January 2025 to November 2026")
    days = sorted(f.day.dt.date.unique())
    daily = f.groupby(f.day.dt.date).curtail_mwh.sum() / 1000
    c1, c2, c3 = st.columns([2, 2, 3])
    pick = c1.radio("Jump to", ["Biggest day", "A typical windy day", "Choose a date"], horizontal=False)
    if pick == "Biggest day":
        day = daily.idxmax()
    elif pick == "A typical windy day":
        day = daily[daily > 0].sort_values().index[int(0.8 * (daily > 0).sum())]
    else:
        day = c1.date_input("Date (UTC day)", value=days[-1], min_value=days[0], max_value=days[-1])
    inputs = c2.radio("Inputs", ["Strict day-ahead", "With area weather (upper bound)"])
    s = "strict" if inputs.startswith("Strict") else "weather"
    models = c3.multiselect("Models", [f"lgb_{s}", f"lstm_{s}", f"transformer_{s}", "wind_curve", "persistence"],
                            default=[f"lgb_{s}", f"transformer_{s}"], format_func=lambda x: NAMES[x])
    q = f[f.day.dt.date == pd.Timestamp(day).date()]
    if q.empty:
        st.info("No data for that day.")
    else:
        x = q.start.dt.tz_convert("Europe/London")
        fig = go.Figure()
        fig.add_bar(x=x, y=q.curtail_mwh, name="actual", marker_color=GREY)
        fig.add_scatter(x=x, y=q[f"hi_{s}"], line=dict(width=0), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=x, y=q[f"lo_{s}"], fill="tonexty", fillcolor="rgba(107,174,214,0.25)", line=dict(width=0),
                        name="LightGBM 80% range (calibrated)")
        for mm, col in zip(models, [BLUE, ORANGE, GREEN, DARK, "#756bb1"]):
            fig.add_scatter(x=x, y=q[mm], name=NAMES[mm], line=dict(width=2.5, color=col))
        fig.update_layout(height=420, yaxis_title="MWh curtailed per half hour", legend=dict(orientation="h", y=1.12),
                          margin=dict(t=40), hovermode="x unified")
        st.plotly_chart(fig, width="stretch")
        cols = st.columns(len(models) + 1)
        cols[0].metric("Actual that day", f"{q.curtail_mwh.sum() / 1000:,.1f} GWh")
        for c, mm in zip(cols[1:], models):
            c.metric(NAMES[mm], f"{q[mm].sum() / 1000:,.1f} GWh",
                     f"MAE {np.mean(np.abs(q[mm] - q.curtail_mwh)):,.0f} MWh", delta_color="off", delta_arrow="off")
        st.caption(f"GB wind forecast that day: {q.wind_fc_mw.mean() / 1000:.1f} GW on average "
                   f"(published about two days ahead). Times in UK local time.")

# ----------------------------------------------------------------------------- 2. trends
with tab2:
    st.subheader("Curtailment has nearly tripled since 2022")
    fig = px.bar(m, x="month", y="gwh", labels={"gwh": "GWh curtailed", "month": ""}, color_discrete_sequence=[DARK])
    fig.update_layout(height=360, margin=dict(t=10))
    st.plotly_chart(fig, width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Most curtailed wind farms, 2025**")
        fr = tb["farms"].rename(columns={"farm": "BM unit", "name": "Wind farm"}).copy()
        fr["Wind farm"] = fr["Wind farm"].fillna(fr["BM unit"])
        fig = px.bar(fr.iloc[::-1], x="TWh in 2025", y="Wind farm", orientation="h", color_discrete_sequence=[BLUE])
        fig.update_layout(height=460, margin=dict(t=10), yaxis_title=None)
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.markdown("**When it happens (2025-2026): mean MWh per half hour**")
        hm = tb["hour_month"]
        hm.columns = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][:len(hm.columns)]
        fig = px.imshow(hm, aspect="auto", color_continuous_scale="Blues", labels=dict(x="", y="hour (UK)", color="MWh"))
        fig.update_layout(height=460, margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
    st.caption("Wind farm names from Elexon's BM unit register; the top farms are all in Scotland.")

# ----------------------------------------------------------------------------- 3. drivers
with tab3:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**More wind, more curtailment (2025-2026)**")
        b = tb["bins"]
        fig = go.Figure()
        fig.add_bar(x=b.wind_gw, y=b.mean_mwh, name="mean MWh per half hour", marker_color=DARK)
        fig.add_scatter(x=b.wind_gw, y=b.share, name="share of half hours curtailed", yaxis="y2",
                        line=dict(color=ORANGE, width=3))
        fig.update_layout(height=420, xaxis_title="GB wind forecast (GW, ~54 h ahead)",
                          yaxis=dict(title="MWh per half hour"),
                          yaxis2=dict(overlaying="y", side="right", tickformat=".0%", range=[0, 1], dtick=0.25, showgrid=False),
                          legend=dict(orientation="h", y=1.12), margin=dict(t=30))
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.markdown("**Where the wind blows matters**")
        g = tb["grid"].pivot(index="scot", columns="eng", values="mean")
        fig = px.imshow(g, origin="lower", color_continuous_scale="Blues", aspect="auto",
                        labels=dict(x="English wind (expected share of capacity)",
                                    y="Scottish wind (expected share of capacity)", color="MWh"))
        fig.update_layout(height=420, margin=dict(t=30))
        st.plotly_chart(fig, width="stretch")
    st.markdown("Curtailment rises steeply with **Scottish** wind at almost any level of English wind; English wind "
                "adds only a little on top. The bottleneck is the transmission network between Scotland and England. "
                "Wind speeds are turned into expected output with a generic turbine power curve.")

# ----------------------------------------------------------------------------- 4. what if
with tab4:
    st.subheader("What if tomorrow looks like this?")
    st.markdown("A live run of the day-ahead LightGBM model (strict inputs) for a hypothetical day. The recent level "
                f"of curtailment is taken from the end of the data ({tb['latest']['as_of']}).")
    c1, c2, c3 = st.columns(3)
    wind = c1.slider("GB wind forecast (GW, flat all day)", 0.0, 22.0, 14.0, 0.5)
    peak = c2.slider("Peak transmission demand (GW)", 20.0, 45.0, 32.0, 0.5)
    date = c3.date_input("Date", value=pd.Timestamp("2026-12-15"))
    sh = tb["shape"]
    lat = tb["latest"].drop("as_of").astype(float)
    tsd = sh.tsd_rel.values * peak * 1000
    ts = pd.date_range(pd.Timestamp(date), periods=48, freq="30min", tz="Europe/London")
    X = pd.DataFrame({"wind_fc_mw": wind * 1000, "tsd_fc_mw": tsd, "demand_fc_mw": tsd * sh.nd_ratio.values,
                      "hour": ts.hour + ts.minute / 60, "dow": ts.dayofweek, "weekend": (ts.dayofweek >= 5).astype(int),
                      "doy_sin": np.sin(2 * np.pi * ts.dayofyear / 365.25),
                      "doy_cos": np.cos(2 * np.pi * ts.dayofyear / 365.25),
                      "lag2d_curtail_mwh": lat.level_28d, "lag2d_daily_curtail_mwh": lat.lag2d_daily,
                      "level_28d": lat.level_28d, "level_ratio_wind": lat.ratio * wind * 1000})
    X["wind_share_fc"] = X.wind_fc_mw / X.tsd_fc_mw
    mdl = lgb_model()
    pred = np.clip(mdl["model"].predict(X[mdl["features"]]), 0, None)
    fig = go.Figure()
    fig.add_bar(x=ts, y=pred, marker_color=DARK, name="forecast curtailment")
    fig.add_scatter(x=ts, y=tsd / 1000, yaxis="y2", name="demand (GW)", line=dict(color=ORANGE))
    fig.update_layout(height=380, yaxis_title="MWh per half hour", yaxis2=dict(overlaying="y", side="right",
                      title="GW", showgrid=False), legend=dict(orientation="h", y=1.12), margin=dict(t=30))
    st.plotly_chart(fig, width="stretch")
    st.metric("Forecast for the day", f"{pred.sum() / 1000:,.1f} GWh",
              f"{(pred > 0).mean():.0%} of half hours with some curtailment", delta_color="off", delta_arrow="off")
    st.caption("Illustrative: real days have wind that changes through the day and differs between Scotland and "
               "England, which this simple scenario cannot show.")

# ----------------------------------------------------------------------------- 5. performance
with tab5:
    st.subheader("Test period: July 2025 to November 2026")
    bench = tb["bench"].rename(columns={"inputs": "Inputs", "name": "Model", "mae_mwh": "MAE (MWh)",
                                        "rmse_mwh": "RMSE (MWh)", "r2": "R²", "daily_wape": "Daily error",
                                        "heavy_auc": "Heavy curtailment AUC", "skill_vs_persistence": "Skill vs persistence",
                                        "bias_mwh": "Bias (MWh)"})
    st.dataframe(bench.style.format({"MAE (MWh)": "{:.0f}", "RMSE (MWh)": "{:.0f}", "R²": "{:.2f}",
                                     "Daily error": "{:.0%}", "Heavy curtailment AUC": "{:.3f}",
                                     "Skill vs persistence": "{:.0%}", "Bias (MWh)": "{:.0f}"}),
                 hide_index=True, width="stretch")
    st.markdown("""
* **Deep sequence models win:** the Transformer, which sees all 48 half hours of the day together, beats gradient-boosted
  trees by 8% with strict day-ahead inputs and 15% with area weather.
* **Regional wind matters most:** area weather forecasts roughly halve the error. They are short-range forecasts in the
  archive, so treat this as an upper bound.
* **Forecasts aim for the median,** so they run below the mean (negative bias) on this skewed quantity.
""")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Prediction ranges: raw against calibrated**")
        iv = tb["intervals"].rename(columns={"inputs": "Inputs", "period": "Period"})
        st.dataframe(iv.style.format({c: "{:.0%}" for c in iv.columns if "coverage" in c} |
                                     {c: "{:.0f}" for c in iv.columns if "MWh" in c}), hide_index=True)
        st.caption("Target 80%. Conformal calibration widens the LightGBM 10-90% band by the amount needed on H1 2025.")
    with c2:
        st.markdown("**What the tree model relies on (with weather)**")
        imp = (tb["imp"] / tb["imp"].sum()).head(10)[::-1]
        fig = px.bar(x=imp.values, y=imp.index, orientation="h", labels={"x": "share of gain", "y": ""},
                     color_discrete_sequence=[DARK])
        fig.update_layout(height=360, margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("pc_scot: expected Scottish wind output from the power curve.")
