"""Display historical price data and market direction model results."""

import streamlit as st

from src.data import download_history
from src.features import add_features
from src.model import train_and_evaluate


@st.cache_data(ttl=3600, max_entries=16, show_spinner=False)
def analyze(ticker: str, period: str):
    prices = download_history(ticker=ticker, period=period).sort_index()
    feature_data = add_features(prices)
    _, metrics, predictions = train_and_evaluate(feature_data)
    return prices, metrics, predictions


st.set_page_config(page_title="AI Market Direction Lab", layout="wide")
st.title("AI Market Direction Lab")
st.caption("用日線資料評估模型辨識未來五個交易日方向的表現。")

with st.sidebar.form("analysis_settings"):
    ticker_input = st.text_input("股票代碼", value="0050.TW")
    period = st.selectbox("歷史資料期間", ["1y", "2y", "5y", "10y"], index=2)
    st.form_submit_button("開始分析")

ticker = ticker_input.strip().upper()
if not ticker or len(ticker.split()) != 1 or "," in ticker:
    st.warning("請輸入單一股票代碼，例如 0050.TW。")
    st.stop()

try:
    with st.spinner(f"正在分析 {ticker} 的歷史資料…"):
        prices, metrics, predictions = analyze(ticker, period)
except Exception as error:
    st.error(f"無法完成 {ticker} 的分析。請確認代碼與網路，或選擇較長的資料期間。")
    with st.expander("查看錯誤訊息"):
        st.text(str(error))
    st.stop()

st.subheader(f"{ticker} 歷史走勢")
date_col, price_col = st.columns(2)
date_col.metric("最新資料日期", prices.index[-1].strftime("%Y-%m-%d"))
price_col.metric("調整後收盤價", f"{prices['Close'].iloc[-1]:,.2f}")
st.line_chart(prices["Close"], height=300)

st.subheader("歷史測試表現")
st.caption(
    f"測試期間 {predictions.index.min():%Y-%m-%d} 至 "
    f"{predictions.index.max():%Y-%m-%d}，共 {len(predictions):,} 筆。"
)
baseline_accuracy = predictions["actual_up"].eq(1).mean()
model_col, baseline_col, delta_col = st.columns(3)
model_col.metric("模型準確率", f"{metrics['accuracy']:.1%}")
baseline_col.metric("一律猜上漲的準確率", f"{baseline_accuracy:.1%}")
delta_col.metric("模型與基準差距", f"{(metrics['accuracy'] - baseline_accuracy) * 100:+.1f} 個百分點")
st.caption("兩者使用同一段測試資料。基準每天都猜五個交易日後會上漲。")

metric_names = {
    "balanced_accuracy": "平衡準確率",
    "precision": "精確率",
    "recall": "召回率",
    "roc_auc": "ROC-AUC",
}
with st.expander("其他評估指標"):
    available = {metric_names[key]: metrics[key] for key in metric_names if key in metrics}
    for column, (name, value) in zip(st.columns(len(available)), available.items()):
        column.metric(name, f"{value:.1%}")

st.subheader("模型在測試期間給出的上漲機率")
st.line_chart(predictions["probability_up"], height=260)
with st.expander("最近 10 筆測試結果"):
    detail = predictions.tail(10).copy()
    detail["probability_up"] = detail["probability_up"].map("{:.1%}".format)
    st.dataframe(detail.rename(columns={
        "actual_up": "實際上漲",
        "predicted_up": "模型預測上漲",
        "probability_up": "模型上漲機率",
    }))
