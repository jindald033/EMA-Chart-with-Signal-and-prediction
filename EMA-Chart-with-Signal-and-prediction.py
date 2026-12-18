# Run locally:  streamlit run live_ema_chart.py
import io, wave, threading, importlib.util
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from streamlit_autorefresh import st_autorefresh
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Live EMA Crossover + Forecast", layout="wide")

HAS_TF = importlib.util.find_spec("tensorflow") is not None
LOOKBACK = 30
UP, DOWN = "#26a69a", "#ef5350"          # TradingView candle colours
C_FAST, C_SLOW = "#2962ff", "#e91e63"    # EMA colours (blue / pink-red)


# ============================ helpers ============================
def show_chart(fig):
    try:
        st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})


def show_df(d):
    try:
        st.dataframe(d, width="stretch")
    except TypeError:
        st.dataframe(d, use_container_width=True)


def make_beep(freqs, dur=0.25, sr=44100):
    audio = []
    for f in freqs:
        t = np.linspace(0, dur, int(sr * dur), False)
        tone = 0.5 * np.sin(2 * np.pi * f * t)
        fade = np.minimum(1, np.minimum(t, dur - t) / 0.02)
        audio.append(tone * fade)
    data = (np.concatenate(audio) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(data.tobytes())
    return buf.getvalue()


BULL_SOUND = make_beep([660, 880, 1100])
BEAR_SOUND = make_beep([880, 660, 440])


# ============================ data ============================
@st.cache_data(ttl=15, show_spinner=False)
def load_data(tkr, start, interval):
    df = yf.download(tkr, start=str(start), interval=interval,
                     auto_adjust=False, progress=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


# ============================ forecast models ============================
def make_features(close: pd.Series) -> pd.DataFrame:
    r = np.log(close).diff()
    f = pd.DataFrame(index=close.index)
    for l in range(1, 6):
        f[f"lag{l}"] = r.shift(l - 1)
    e7 = close.ewm(span=7, adjust=False).mean()
    e21 = close.ewm(span=21, adjust=False).mean()
    f["ema_ratio"] = e7 / e21 - 1
    f["dist_ema21"] = close / e21 - 1
    f["mom10"] = close.pct_change(10)
    f["vol20"] = r.rolling(20).std()
    delta = close.diff()
    up = delta.clip(lower=0).rolling(14).mean()
    dn = (-delta.clip(upper=0)).rolling(14).mean()
    f["rsi"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    return f


def _metrics(close, pred_ret, actual_ret):
    prev = close.reindex(actual_ret.index)
    a_next = prev * np.exp(actual_ret)
    p_next = prev * np.exp(pred_ret)
    sigma = float((actual_ret - pred_ret).std())
    return sigma, {
        "MAE model": float((a_next - p_next).abs().mean()),
        "MAE naive": float((a_next - prev).abs().mean()),
        "Direction accuracy %": float((np.sign(pred_ret) == np.sign(actual_ret)).mean() * 100),
        "Test days": int(len(actual_ret)),
    }


def _build_output(close, preds, sigma, horizon):
    dates = pd.bdate_range(close.index[-1] + pd.Timedelta(days=1), periods=horizon)
    h = np.arange(1, horizon + 1)
    p = np.array(preds)
    out = pd.DataFrame({
        "Pred_Close": p,
        "Lower_95": p * np.exp(-1.96 * sigma * np.sqrt(h)),
        "Upper_95": p * np.exp(1.96 * sigma * np.sqrt(h)),
    }, index=dates)
    out.index.name = "Date"
    return out


def forecast_gbr(close: pd.Series, horizon=7):
    feats = make_features(close)
    target = np.log(close).diff().shift(-1)
    data = feats.join(target.rename("y")).dropna()
    if len(data) < 120:
        raise ValueError("Not enough history (need ~120+ trading days). Use an earlier start date.")
    X, y = data.drop(columns="y"), data["y"]

    def new_model():
        return GradientBoostingRegressor(n_estimators=150, max_depth=3,
                                         learning_rate=0.05, subsample=0.8,
                                         random_state=42)

    split = int(len(data) * 0.8)
    m = new_model().fit(X.iloc[:split], y.iloc[:split])
    pred_ret = pd.Series(m.predict(X.iloc[split:]), index=X.index[split:])
    sigma, metrics = _metrics(close, pred_ret, y.iloc[split:])

    final = new_model().fit(X, y)
    ext = close.copy()
    dates = pd.bdate_range(close.index[-1] + pd.Timedelta(days=1), periods=horizon)
    preds = []
    for d in dates:
        r_hat = float(final.predict(make_features(ext).iloc[[-1]])[0])
        ext.loc[d] = float(ext.iloc[-1] * np.exp(r_hat))
        preds.append(ext.iloc[-1])
    return _build_output(close, preds, sigma, horizon), metrics


def forecast_lstm(close: pd.Series, horizon=7):
    import tensorflow as tf
    from tensorflow.keras import layers, models, callbacks
    tf.keras.utils.set_random_seed(42)

    def build_sequences(Xs, y):
        Xq, yq = [], []
        for i in range(LOOKBACK - 1, len(Xs)):
            Xq.append(Xs[i - LOOKBACK + 1: i + 1]); yq.append(y[i])
        return np.array(Xq, dtype="float32"), np.array(yq, dtype="float32")

    def fit_lstm(Xq, y, y_scale):
        model = models.Sequential([
            layers.Input(shape=(LOOKBACK, Xq.shape[2])),
            layers.LSTM(32), layers.Dropout(0.2),
            layers.Dense(16, activation="relu"), layers.Dense(1)])
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="huber")
        es = callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                     restore_best_weights=True)
        model.fit(Xq, y / y_scale, epochs=40, batch_size=32,
                  validation_split=0.1, shuffle=False, callbacks=[es], verbose=0)
        return model

    feats = make_features(close)
    target = np.log(close).diff().shift(-1)
    data = feats.join(target.rename("y")).dropna()
    if len(data) < 250:
        raise ValueError("LSTM needs ~250+ trading days. Use an earlier start date (e.g. 2020).")
    X, y, idx = data.drop(columns="y").values, data["y"].values, data.index

    split = int(len(data) * 0.8)
    sc = StandardScaler().fit(X[:split])
    Xq, yq = build_sequences(sc.transform(X), y)
    seq_idx = idx[LOOKBACK - 1:]
    n_train = split - (LOOKBACK - 1)
    ys = float(yq[:n_train].std())
    model = fit_lstm(Xq[:n_train], yq[:n_train], ys)
    pred_ret = pd.Series(model.predict(Xq[n_train:], verbose=0).ravel() * ys,
                         index=seq_idx[n_train:])
    actual_ret = pd.Series(yq[n_train:], index=seq_idx[n_train:])
    sigma, metrics = _metrics(close, pred_ret, actual_ret)

    sc2 = StandardScaler().fit(X)
    Xa, ya = build_sequences(sc2.transform(X), y)
    ys2 = float(ya.std())
    final = fit_lstm(Xa, ya, ys2)

    ext = close.copy()
    dates = pd.bdate_range(close.index[-1] + pd.Timedelta(days=1), periods=horizon)
    preds = []
    for d in dates:
        w = make_features(ext).iloc[-LOOKBACK:].values
        x = sc2.transform(w)[None, :, :].astype("float32")
        r_hat = float(final.predict(x, verbose=0)[0, 0] * ys2)
        ext.loc[d] = float(ext.iloc[-1] * np.exp(r_hat))
        preds.append(ext.iloc[-1])
    return _build_output(close, preds, sigma, horizon), metrics


# ---------- background training (not interrupted by auto-refresh) ----------
@st.cache_resource
def job_store():
    return {}


def _worker(store, key, fn, close, horizon):
    try:
        res = fn(close, horizon)
        store[key] = {"status": "done", "result": res,
                      "time": pd.Timestamp.now(tz="Asia/Kolkata")}
    except Exception as e:
        store[key] = {"status": "error", "error": str(e)}


# ============================ sidebar ============================
st.sidebar.header("Settings")
raw_ticker = st.sidebar.text_input("Ticker (Yahoo Finance symbol)", value="M&M.NS")
auto_ns = st.sidebar.checkbox("Auto-add .NS for Indian stocks", value=True)
tf_choice = st.sidebar.radio("Candle timeframe", ["Daily", "Weekly"], horizontal=True)
interval = "1d" if tf_choice == "Daily" else "1wk"
tf_label = "1D" if tf_choice == "Daily" else "1W"
start_date = st.sidebar.date_input("Start date", value=pd.Timestamp("2021-01-01"))
bars_to_show = int(st.sidebar.slider("Candles shown", 30, 600,
                                     150 if tf_choice == "Daily" else 150, step=10))
fast = int(st.sidebar.number_input("Fast EMA", 2, 100, 7))
slow = int(st.sidebar.number_input("Slow EMA", 3, 300, 21))
refresh_s = int(st.sidebar.number_input("Page refresh (seconds)", 1, 300, 1))
sound_on = st.sidebar.checkbox("Enable sound alerts", value=True)
if st.sidebar.button("Test sounds"):
    st.sidebar.audio(BULL_SOUND, format="audio/wav", autoplay=True)
st.sidebar.caption("Click once anywhere on the page so the browser allows audio.")

st.sidebar.subheader("7-day forecast (Daily only)")
model_options = ["Gradient Boosting (fast)"] + (["LSTM (slower)"] if HAS_TF else [])
model_name = st.sidebar.selectbox("Model", model_options)
if not HAS_TF:
    st.sidebar.caption("LSTM hidden: add tensorflow-cpu to requirements.txt to enable it.")
train_clicked = st.sidebar.button("Train / refresh forecast",
                                  disabled=(tf_choice != "Daily"))

st_autorefresh(interval=refresh_s * 1000, key="auto_refresh")

# ============================ ticker + data ============================
ticker = raw_ticker.strip().upper()
if auto_ns and ticker and "." not in ticker and not ticker.startswith("^"):
    ticker += ".NS"
if not ticker:
    st.warning("Enter a ticker in the sidebar.")
    st.stop()
if fast >= slow:
    st.error("Fast EMA must be smaller than Slow EMA.")
    st.stop()

try:
    df = load_data(ticker, start_date, interval).copy()
except Exception as e:
    st.error(f"Data download failed: {e}")
    st.stop()

if df.empty or len(df) < slow + 2:
    st.error(f"No (or too little) data for '{ticker}'. Indian stocks need .NS or .BO. "
             f"Try an earlier start date.")
    st.stop()

df["EMA_F"] = df["Close"].ewm(span=fast, adjust=False).mean()
df["EMA_S"] = df["Close"].ewm(span=slow, adjust=False).mean()
pos = np.sign(df["EMA_F"] - df["EMA_S"])
cross = pos.ne(pos.shift()) & pos.shift().notna()
bull, bear = df[cross & (pos > 0)], df[cross & (pos < 0)]

# ============================ alerts ============================
alert_id = f"last_alert_{ticker}_{interval}_{fast}_{slow}"
if cross.any():
    last_date = df.index[cross][-1]
    last_dir = "Bullish" if pos[cross].iloc[-1] > 0 else "Bearish"
    key_now = (str(last_date), last_dir)
    if alert_id not in st.session_state:
        st.session_state[alert_id] = key_now
    elif key_now != st.session_state[alert_id]:
        st.session_state[alert_id] = key_now
        msg = f"{ticker} ({tf_label}): {last_dir} crossover on {last_date:%d-%b-%Y}"
        st.toast(("🟢 " if last_dir == "Bullish" else "🔴 ") + msg)
        if sound_on:
            st.audio(BULL_SOUND if last_dir == "Bullish" else BEAR_SOUND,
                     format="audio/wav", autoplay=True)

# ============================ forecast job ============================
store = job_store()
job_key = (ticker, str(start_date), model_name)
if train_clicked and tf_choice == "Daily":
    cur = store.get(job_key)
    if not cur or cur["status"] != "running":
        fn = forecast_lstm if model_name.startswith("LSTM") else forecast_gbr
        store[job_key] = {"status": "running"}
        threading.Thread(target=_worker,
                         args=(store, job_key, fn, df["Close"].copy(), 7),
                         daemon=True).start()
job = store.get(job_key) if tf_choice == "Daily" else None
fc, fc_metrics = (job["result"] if job and job["status"] == "done" else (None, None))

# ============================ TradingView-style chart ============================
last = df.iloc[-1]
prev_close = df["Close"].iloc[-2] if len(df) > 1 else last["Close"]
chg = last["Close"] - prev_close
chg_pct = chg / prev_close * 100
cndl_col = UP if chg >= 0 else DOWN

fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                    row_heights=[0.80, 0.20], vertical_spacing=0.02)

fig.add_trace(go.Candlestick(
    x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
    name=ticker, showlegend=False,
    increasing=dict(line=dict(color=UP, width=1), fillcolor=UP),
    decreasing=dict(line=dict(color=DOWN, width=1), fillcolor=DOWN)), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=df["EMA_F"], name=f"EMA {fast}", showlegend=False,
              line=dict(color=C_FAST, width=2), hovertemplate="%{y:,.2f}"), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=df["EMA_S"], name=f"EMA {slow}", showlegend=False,
              line=dict(color=C_SLOW, width=2), hovertemplate="%{y:,.2f}"), row=1, col=1)
fig.add_trace(go.Scatter(x=bull.index, y=bull["Low"] * 0.985, mode="markers",
              name="Bullish cross", showlegend=False,
              marker=dict(symbol="triangle-up", size=11, color="#00c853",
                          line=dict(color="white", width=1)),
              hovertemplate="Bullish cross<extra></extra>"), row=1, col=1)
fig.add_trace(go.Scatter(x=bear.index, y=bear["High"] * 1.015, mode="markers",
              name="Bearish cross", showlegend=False,
              marker=dict(symbol="triangle-down", size=11, color="#d50000",
                          line=dict(color="white", width=1)),
              hovertemplate="Bearish cross<extra></extra>"), row=1, col=1)

if fc is not None:
    fig.add_trace(go.Scatter(x=fc.index, y=fc["Upper_95"], mode="lines",
                  line=dict(width=0), showlegend=False, hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=fc.index, y=fc["Lower_95"], mode="lines",
                  line=dict(width=0), fill="tonexty", fillcolor="rgba(255,152,0,0.18)",
                  showlegend=False, hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=[df.index[-1]] + list(fc.index),
        y=[df["Close"].iloc[-1]] + list(fc["Pred_Close"]),
        mode="lines+markers", name="Forecast", showlegend=False,
        line=dict(color="#ff9800", dash="dash", width=2),
        hovertemplate="Forecast %{y:,.2f}<extra></extra>"), row=1, col=1)

vol_colors = np.where(df["Close"] >= df["Open"], "rgba(38,166,154,0.55)", "rgba(239,83,80,0.55)")
fig.add_trace(go.Bar(x=df.index, y=df["Volume"], marker_color=vol_colors,
              name="Volume", showlegend=False, hovertemplate="Vol %{y:,.0f}<extra></extra>"),
              row=2, col=1)

# last-price dotted line + coloured price tags on the right axis
fig.add_hline(y=last["Close"], line=dict(color=cndl_col, width=1, dash="dot"), row=1, col=1)
for val, col in [(last["Close"], cndl_col), (last["EMA_F"], C_FAST), (last["EMA_S"], C_SLOW)]:
    fig.add_annotation(xref="paper", yref="y", x=1.0, y=float(val), text=f"<b>{val:,.2f}</b>",
                       showarrow=False, xanchor="left", font=dict(color="white", size=12),
                       bgcolor=col, borderpad=3)

# header text like TradingView
hdr = (f"<b>{ticker}</b> · {tf_label} · NSE &nbsp; "
       f"O <span style='color:{cndl_col}'>{last['Open']:,.2f}</span> "
       f"H <span style='color:{cndl_col}'>{last['High']:,.2f}</span> "
       f"L <span style='color:{cndl_col}'>{last['Low']:,.2f}</span> "
       f"C <span style='color:{cndl_col}'>{last['Close']:,.2f}</span> "
       f"<span style='color:{cndl_col}'>{chg:+,.2f} ({chg_pct:+.2f}%)</span><br>"
       f"Vol <span style='color:{cndl_col}'>{last['Volume']/1e6:.2f} M</span><br>"
       f"<span style='color:{C_FAST}'>EMA ({fast}, close) {last['EMA_F']:,.2f}</span><br>"
       f"<span style='color:{C_SLOW}'>EMA ({slow}, close) {last['EMA_S']:,.2f}</span>")
fig.add_annotation(xref="paper", yref="paper", x=0.005, y=0.995, text=hdr,
                   showarrow=False, xanchor="left", yanchor="top", align="left",
                   font=dict(size=12, color="#131722"), bgcolor="rgba(255,255,255,0.75)")

# visible window (x and y ranges)
view = df.iloc[-bars_to_show:]
x0 = view.index[0]
if fc is not None:
    x1 = fc.index[-1] + pd.Timedelta(days=2)
    hi = max(view["High"].max(), fc["Upper_95"].max())
    lo = min(view["Low"].min(), fc["Lower_95"].min())
else:
    x1 = df.index[-1] + pd.Timedelta(days=5 if interval == "1d" else 28)
    hi, lo = view["High"].max(), view["Low"].min()
pad = (hi - lo) * 0.06
fig.update_yaxes(range=[lo - pad, hi + pad], row=1, col=1)
fig.update_yaxes(range=[0, float(view["Volume"].max()) * 1.15], row=2, col=1)

# axes styling
grid = dict(showgrid=True, gridcolor="#e9ecef", griddash="dot", gridwidth=1, zeroline=False)
fig.update_xaxes(range=[x0, x1], showspikes=True, spikemode="across", spikesnap="cursor",
                 spikedash="dot", spikecolor="#787b86", spikethickness=1,
                 showline=True, linecolor="#d1d4dc", **grid)
if interval == "1d":
    holidays = pd.bdate_range(df.index.min(), df.index.max()).difference(df.index)
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"]),
                                  dict(values=holidays.strftime("%Y-%m-%d").tolist())])
fig.update_yaxes(side="right", showspikes=True, spikemode="across", spikedash="dot",
                 spikecolor="#787b86", spikethickness=1,
                 showline=True, linecolor="#d1d4dc", **grid)
fig.update_yaxes(tickformat=",.0f", row=1, col=1)
fig.update_yaxes(tickformat=".2s", row=2, col=1)

fig.update_layout(
    template="plotly_white", height=760, hovermode="x",
    xaxis_rangeslider_visible=False, dragmode="pan",
    plot_bgcolor="white", paper_bgcolor="white",
    margin=dict(l=10, r=95, t=10, b=10),
    uirevision=f"{ticker}_{interval}_{fast}_{slow}_{bars_to_show}",
    font=dict(family="Trebuchet MS, Arial, sans-serif", size=12, color="#131722"))

# ============================ page ============================
state = "Bullish" if last["EMA_F"] > last["EMA_S"] else "Bearish"
st.caption(f"Latest {tf_label} candle: {df.index[-1]:%a %d-%b-%Y}")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Last close", f"{last['Close']:.2f}", f"{chg:+.2f} ({chg_pct:+.2f}%)")
c2.metric(f"EMA {fast}", f"{last['EMA_F']:.2f}")
c3.metric(f"EMA {slow}", f"{last['EMA_S']:.2f}")
c4.metric("Trend", state)

d1, d2, d3, d4, d5 = st.columns(5)
d1.metric("Open", f"{last['Open']:.2f}")
d2.metric("High", f"{last['High']:.2f}")
d3.metric("Low", f"{last['Low']:.2f}")
d4.metric("Prev close", f"{prev_close:.2f}")
d5.metric("Volume", f"{last['Volume']/1e6:.2f} M")

rng = last["High"] - last["Low"]
if rng > 0:
    st.progress(float(min(max((last["Close"] - last["Low"]) / rng, 0), 1)),
                text=f"Position in candle range: Low {last['Low']:.2f} → High {last['High']:.2f}")

show_chart(fig)
st.caption("Scroll to zoom, drag to pan, double-click to reset. "
           "▲ green = bullish EMA cross, ▼ red = bearish EMA cross.")

st.subheader("Crossover dates")
tbl = df.loc[cross, ["Close", "EMA_F", "EMA_S"]].copy()
tbl.columns = ["Close", f"EMA{fast}", f"EMA{slow}"]
tbl["Direction"] = np.where(pos[cross] > 0, "Bullish", "Bearish")
show_df(tbl.sort_index(ascending=False).round(2))

st.subheader("7-day closing price forecast")
if tf_choice != "Daily":
    st.info("Forecast is available on the Daily timeframe only. Switch to Daily in the sidebar.")
elif job is None:
    st.info("Pick a model in the sidebar and click 'Train / refresh forecast'.")
elif job["status"] == "running":
    st.info(f"Training {model_name} for {ticker}... this page will update automatically.")
elif job["status"] == "error":
    st.error(f"Forecast failed: {job['error']}")
else:
    show = fc.round(2).copy()
    show["Change vs last close %"] = ((show["Pred_Close"] / last["Close"] - 1) * 100).round(2)
    show.index = show.index.strftime("%a %d-%b-%Y")
    show_df(show)
    m1, m2, m3 = st.columns(3)
    m1.metric("Model MAE (1-day)", f"{fc_metrics['MAE model']:.2f}")
    m2.metric("Naive MAE (1-day)", f"{fc_metrics['MAE naive']:.2f}")
    m3.metric("Direction accuracy", f"{fc_metrics['Direction accuracy %']:.1f}%")
    beat = fc_metrics["MAE model"] < fc_metrics["MAE naive"]
    st.caption(f"{model_name} trained {job['time']:%d-%b-%Y %H:%M:%S} IST. Hold-out test on the last "
               f"{fc_metrics['Test days']} trading days: "
               + ("beat the naive baseline." if beat else "did NOT beat the naive baseline; treat with caution.")
               + " Forecasts skip weekends but not NSE holidays. Educational use only, not financial advice.")

st.caption(f"Page refreshed: {pd.Timestamp.now(tz='Asia/Kolkata'):%d-%b-%Y %H:%M:%S} IST "
           f"| Yahoo Finance data may be delayed ~15 min.")
