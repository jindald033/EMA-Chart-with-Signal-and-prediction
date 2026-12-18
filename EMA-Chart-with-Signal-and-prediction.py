# Run locally:  streamlit run live_ema_chart.py
import io, wave, time, threading, importlib.util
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


# ============================ helpers ============================
def show_chart(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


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
def load_data(tkr, start):
    df = yf.download(tkr, start=str(start), interval="1d",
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
start_date = st.sidebar.date_input("Start date", value=pd.Timestamp("2021-01-01"))
fast = int(st.sidebar.number_input("Fast EMA", 2, 100, 7))
slow = int(st.sidebar.number_input("Slow EMA", 3, 300, 21))
refresh_s = int(st.sidebar.number_input("Page refresh (seconds)", 1, 300, 1))
sound_on = st.sidebar.checkbox("Enable sound alerts", value=True)
if st.sidebar.button("Test sounds"):
    st.sidebar.audio(BULL_SOUND, format="audio/wav", autoplay=True)
st.sidebar.caption("Click once anywhere on the page so the browser allows audio.")

st.sidebar.subheader("7-day forecast")
model_options = ["Gradient Boosting (fast)"] + (["LSTM (slower)"] if HAS_TF else [])
model_name = st.sidebar.selectbox("Model", model_options)
if not HAS_TF:
    st.sidebar.caption("LSTM hidden: add tensorflow-cpu to requirements.txt to enable it.")
train_clicked = st.sidebar.button("Train / refresh forecast")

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
    df = load_data(ticker, start_date).copy()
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
alert_id = f"last_alert_{ticker}_{fast}_{slow}"
if cross.any():
    last_date = df.index[cross][-1]
    last_dir = "Bullish" if pos[cross].iloc[-1] > 0 else "Bearish"
    key_now = (str(last_date), last_dir)
    if alert_id not in st.session_state:
        st.session_state[alert_id] = key_now
    elif key_now != st.session_state[alert_id]:
        st.session_state[alert_id] = key_now
        msg = f"{ticker}: {last_dir} crossover on {last_date:%d-%b-%Y}"
        st.toast(("🟢 " if last_dir == "Bullish" else "🔴 ") + msg)
        if sound_on:
            st.audio(BULL_SOUND if last_dir == "Bullish" else BEAR_SOUND,
                     format="audio/wav", autoplay=True)

# ============================ forecast job ============================
store = job_store()
job_key = (ticker, str(start_date), model_name)
if train_clicked:
    cur = store.get(job_key)
    if not cur or cur["status"] != "running":
        fn = forecast_lstm if model_name.startswith("LSTM") else forecast_gbr
        store[job_key] = {"status": "running"}
        threading.Thread(target=_worker,
                         args=(store, job_key, fn, df["Close"].copy(), 7),
                         daemon=True).start()
job = store.get(job_key)
fc, fc_metrics = (job["result"] if job and job["status"] == "done" else (None, None))

# ============================ chart ============================
fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                    row_heights=[0.75, 0.25], vertical_spacing=0.03)
fig.add_trace(go.Candlestick(x=df.index, open=df["Open"], high=df["High"],
              low=df["Low"], close=df["Close"], name=ticker,
              increasing_line_color="#26a69a", decreasing_line_color="#ef5350"), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=df["EMA_F"], name=f"EMA {fast}",
              line=dict(color="royalblue", width=1.5)), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=df["EMA_S"], name=f"EMA {slow}",
              line=dict(color="crimson", width=1.5)), row=1, col=1)
fig.add_trace(go.Scatter(x=bull.index, y=bull["EMA_F"], mode="markers", name="Bullish cross",
              marker=dict(symbol="triangle-up", size=11, color="green")), row=1, col=1)
fig.add_trace(go.Scatter(x=bear.index, y=bear["EMA_F"], mode="markers", name="Bearish cross",
              marker=dict(symbol="triangle-down", size=11, color="red")), row=1, col=1)

if fc is not None:
    fig.add_trace(go.Scatter(x=fc.index, y=fc["Upper_95"], mode="lines",
                  line=dict(width=0), showlegend=False, hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=fc.index, y=fc["Lower_95"], mode="lines",
                  line=dict(width=0), fill="tonexty",
                  fillcolor="rgba(255,165,0,0.2)", name="95% band"), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=[df.index[-1]] + list(fc.index),
        y=[df["Close"].iloc[-1]] + list(fc["Pred_Close"]),
        mode="lines+markers", name="7-day forecast",
        line=dict(color="orange", dash="dash", width=2)), row=1, col=1)

vol_colors = np.where(df["Close"] >= df["Open"], "#26a69a", "#ef5350")
fig.add_trace(go.Bar(x=df.index, y=df["Volume"], marker_color=vol_colors,
              name="Volume"), row=2, col=1)

holidays = pd.bdate_range(df.index.min(), df.index.max()).difference(df.index)
fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"]),
                              dict(values=holidays.strftime("%Y-%m-%d").tolist())])
fig.update_layout(title=f"{ticker} - Daily, EMA {fast}/{slow}",
                  template="plotly_white", height=700,
                  xaxis_rangeslider_visible=False,
                  uirevision=f"{ticker}_{fast}_{slow}",
                  legend=dict(orientation="h", y=1.04))

# ============================ page ============================
last = df.iloc[-1]
state = "Bullish" if last["EMA_F"] > last["EMA_S"] else "Bearish"
c1, c2, c3, c4 = st.columns(4)
c1.metric("Last close", f"{last['Close']:.2f}")
c2.metric(f"EMA {fast}", f"{last['EMA_F']:.2f}")
c3.metric(f"EMA {slow}", f"{last['EMA_S']:.2f}")
c4.metric("Trend", state)

show_chart(fig)

st.subheader("Crossover dates")
tbl = df.loc[cross, ["Close", "EMA_F", "EMA_S"]].copy()
tbl.columns = ["Close", f"EMA{fast}", f"EMA{slow}"]
tbl["Direction"] = np.where(pos[cross] > 0, "Bullish", "Bearish")
show_df(tbl.sort_index(ascending=False).round(2))

st.subheader("7-day closing price forecast")
if job is None:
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
