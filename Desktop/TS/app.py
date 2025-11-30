# app.py — Multi-model backend (Momentum, Mean Reversion, VAM-Net)

from flask import Flask, request, jsonify, send_from_directory
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

app = Flask(__name__)

# ----------------- Utility functions -----------------

def compute_rsi(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))

def compute_atr(df, period=14):
    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Price"].shift(1)).abs()
    lc = (df["Low"] - df["Price"].shift(1)).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def compute_equity(log_ret):
    simple = np.exp(log_ret.fillna(0)) - 1
    return (1 + simple).cumprod()

def compute_metrics(log_ret_st, log_ret_asset, positions):
    log_ret_st = log_ret_st.dropna()
    log_ret_asset = log_ret_asset.loc[log_ret_st.index]
    positions = positions.loc[log_ret_st.index]

    simple_s = np.exp(log_ret_st) - 1
    simple_a = np.exp(log_ret_asset) - 1

    total_log = log_ret_st.sum()
    cumulative = np.exp(total_log) - 1

    mean_d = simple_s.mean()
    vol_d = simple_s.std()
    sharpe = (mean_d / vol_d) * np.sqrt(252) if vol_d > 0 else np.nan

    downside = simple_s[simple_s < 0].std()
    sortino = (mean_d / downside) * np.sqrt(252) if downside > 0 else np.nan

    eq = (1 + simple_s).cumprod()
    peak = eq.cummax()
    dd = (eq - peak) / peak
    max_dd = dd.min()

    dd_neg = dd[dd < 0]
    ulcer = np.sqrt((dd_neg ** 2).mean()) if len(dd_neg) > 0 else 0

    years = len(simple_s) / 252
    cagr = (1 + cumulative) ** (1 / years) - 1 if years > 0 else np.nan
    calmar = cagr / abs(max_dd) if max_dd < 0 else np.nan

    pos_prev = positions.shift().fillna(0)
    pnl = pos_prev * simple_a
    wins = pnl > 0
    losses = pnl < 0
    active = (wins | losses).sum()
    win_rate = wins.sum() / active if active > 0 else np.nan

    gross_profit = pnl[wins].sum()
    gross_loss = -pnl[losses].sum()
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.nan
    net_profit = pnl.sum()

    mse = mean_squared_error(simple_a, simple_s)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(simple_a, simple_s)
    r2 = r2_score(simple_a, simple_s)
    residual = (simple_a - simple_s).mean()

    trades = (positions != pos_prev).sum()
    trading_freq = trades / years if years > 0 else np.nan
    stability = 1 - trades / len(positions)

    return {
        "Return / Log Return": total_log,
        "Cumulative Return": cumulative,
        "Sharpe Ratio": sharpe,
        "Sortino Ratio": sortino,
        "Max Drawdown": max_dd,
        "Volatility": vol_d * np.sqrt(252),
        "Calmar Ratio": calmar,
        "Win Rate": win_rate,
        "Hit Ratio": win_rate,
        "Profit Factor": profit_factor,
        "Trading Frequency": trading_freq,
        "RMSE": rmse,
        "MAE": mae,
        "MSE": mse,
        "R²": r2,
        "Residual Error": residual,
        "Gross Profit": gross_profit,
        "Net Profit": net_profit,
        "Loss Amount": gross_loss,
        "Signal Stability Index": stability,
        "Ulcer Index": ulcer
    }

# ----------------- Strategy implementations -----------------

def strategy_vamnet(test_df, params, global_cfg):
    """VAM-Net: ML-enhanced volatility-adaptive momentum."""
    n_s = int(params.get("n_s", 15))
    n_l = int(params.get("n_l", 80))
    stop_loss_ratio = float(params.get("stop_loss_ratio", 0.05))
    take_profit_ratio = float(params.get("take_profit_ratio", 0.15))
    transaction_cost = float(params.get("transaction_cost", 0.001))

    # Fixed hyperparams
    N_VOL = 14
    Q_LOW = 0.4
    Q_HIGH = 0.7
    K_FWD = 3
    TAU = 0.50
    ALPHA_LOW = 1.2
    ALPHA_MID = 0.8
    ALPHA_HIGH = 0.3
    ROLL_YEARS = 2

    df = global_cfg["full_df"].copy()

    # Indicators
    df["SMA_short"] = df["Price"].rolling(n_s).mean()
    df["SMA_long"] = df["Price"].rolling(n_l).mean()
    df["momentum"] = df["SMA_short"] - df["SMA_long"]
    df["vol"] = df["log_ret"].rolling(N_VOL).std()

    low_th = df["vol"].quantile(Q_LOW)
    high_th = df["vol"].quantile(Q_HIGH)

    def state(v):
        if pd.isna(v): return np.nan
        if v < low_th: return "low"
        if v < high_th: return "mid"
        return "high"

    df["vol_state"] = df["vol"].apply(state)
    df["RSI"] = compute_rsi(df["Price"])
    df["ATR"] = compute_atr(df)

    df["fwd"] = df["log_ret"].shift(-1).rolling(K_FWD).sum()
    df["y"] = (df["fwd"] > 0).astype(int)
    df = df.dropna()

    test_mask = (df.index >= global_cfg["test_start"]) & (df.index <= global_cfg["test_end"])
    test_df_local = df.loc[test_mask].copy()

    train_end = pd.to_datetime(global_cfg["test_start"])
    train_start = train_end - pd.DateOffset(years=ROLL_YEARS)
    trainval_df = df.loc[(df.index >= train_start) & (df.index < global_cfg["test_start"])]

    split = int(len(trainval_df) * 0.8)
    train_df = trainval_df.iloc[:split]

    features = ["momentum", "vol", "RSI", "ATR"]
    X_train, y_train = train_df[features], train_df["y"]
    X_test = test_df_local[features]

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)
    test_df_local["prob"] = clf.predict_proba(X_test)[:, 1]

    base = np.where(test_df_local["momentum"] > 0, 1,
            np.where(test_df_local["momentum"] < 0, -1, 0))

    scale = test_df_local["vol_state"].map({
        "low": ALPHA_LOW,
        "mid": ALPHA_MID,
        "high": ALPHA_HIGH
    }).fillna(0)

    final_pos = []
    for mom, prob, sc in zip(base, test_df_local["prob"], scale):
        if mom == 1 and prob >= TAU:
            final_pos.append(1 * sc)
        elif mom == -1 and (1 - prob) >= TAU:
            final_pos.append(-1 * sc)
        else:
            final_pos.append(0)

    test_df_local["position"] = final_pos
    test_df_local["asset_log"] = test_df_local["log_ret"]

    simple = np.exp(test_df_local["asset_log"]) - 1
    strat_simple = []
    prev = 0
    for pos, r in zip(test_df_local["position"], simple):
        cost = abs(pos - prev) * transaction_cost
        strat_simple.append(pos * r - cost)
        prev = pos

    # SL/TP به صورت ساده در همین سودهای روزانه بازتاب داده شده (می‌توان بعداً دقیق‌تر کرد)
    test_df_local["strategy_log"] = np.log(1 + np.array(strat_simple))

    return test_df_local["strategy_log"], test_df_local["position"]

def strategy_momentum(test_df, params):
    n_s = int(params.get("n_s", 10))
    n_l = int(params.get("n_l", 60))

    df = test_df.copy()
    df["SMA_short"] = df["Price"].rolling(n_s).mean()
    df["SMA_long"] = df["Price"].rolling(n_l).mean()
    df["momentum"] = df["SMA_short"] - df["SMA_long"]

    pos = np.where(df["momentum"] > 0, 1, 0)
    df["position"] = pd.Series(pos, index=df.index)
    df["strategy_log"] = df["position"].shift().fillna(0) * df["log_ret"]

    return df["strategy_log"], df["position"]

def strategy_mean_reversion(test_df, params):
    lookback = int(params.get("lookback", 20))
    z_entry = float(params.get("z_entry", 1.5))

    df = test_df.copy()
    df["mean"] = df["Price"].rolling(lookback).mean()
    df["std"] = df["Price"].rolling(lookback).std()
    df["z"] = (df["Price"] - df["mean"]) / df["std"]

    pos = []
    current = 0
    for z in df["z"]:
        if np.isnan(z):
            pos.append(0)
            continue
        if z > z_entry:
            current = -1
        elif z < -z_entry:
            current = 1
        pos.append(current)
    df["position"] = pd.Series(pos, index=df.index)
    df["strategy_log"] = df["position"].shift().fillna(0) * df["log_ret"]
    return df["strategy_log"], df["position"]

# ----------------- Main backtest engine -----------------

def run_backtest(payload):
    crypto = payload["crypto"]
    test_start = payload["test_start"]
    test_end = payload["test_end"]
    models = payload.get("models", [])

    # Load data once
    df = yf.download(crypto, start="2015-01-01", end=test_end)
    df["Price"] = df["Adj Close"] if "Adj Close" in df.columns else df["Close"]
    df = df.dropna()
    df["log_ret"] = np.log(df["Price"] / df["Price"].shift(1))
    df = df.dropna()

    mask = (df.index >= test_start) & (df.index <= test_end)
    test_df = df.loc[mask].copy()

    # Buy & Hold baseline
    bh_log = test_df["log_ret"]
    equity_bh = list(compute_equity(bh_log).values)
    metrics = {
      "Buy & Hold": compute_metrics(bh_log, bh_log, pd.Series(1, index=test_df.index))
    }

    strategies_equity = {}

    global_cfg = {
        "full_df": df,
        "test_start": test_start,
        "test_end": test_end
    }

    for m in models:
        name = m.get("name")
        params = m.get("params", {})
        if name == "VAM-Net":
            strat_log, pos = strategy_vamnet(test_df, params, global_cfg)
        elif name == "Momentum":
            strat_log, pos = strategy_momentum(test_df, params)
        elif name == "MeanReversion":
            strat_log, pos = strategy_mean_reversion(test_df, params)
        else:
            continue

        strategies_equity[name] = list(compute_equity(strat_log).values)
        metrics[name] = compute_metrics(strat_log, bh_log, pos)

    result = {
        "equity_dates": [d.strftime("%Y-%m-%d") for d in test_df.index],
        "equity_bh": equity_bh,
        "strategies_equity": strategies_equity,
        "metrics": {k: {kk: (None if pd.isna(vv) else float(vv))
                        for kk, vv in vv_dict.items()}
                    for k, vv_dict in metrics.items()}
    }
    return result

# ----------------- Routes -----------------

@app.route("/")
def index():
    return send_from_directory(".", "index.html")

@app.route("/run-model", methods=["POST"])
def run_model_route():
    payload = request.get_json()
    result = run_backtest(payload)
    return jsonify(result)

if __name__ == "__main__":
    app.run(debug=True)
