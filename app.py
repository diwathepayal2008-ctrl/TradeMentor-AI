import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from textblob import TextBlob
from datetime import date, timedelta

st.set_page_config(page_title="TradeMentor AI", page_icon="📈", layout="wide")

st.markdown("""
<style>
.stApp {background: linear-gradient(135deg,#071426 0%,#101b35 55%,#201642 100%); color:#f5f7ff;}
[data-testid="stSidebar"] {background:#0b1428;}
h1,h2,h3 {color:#f5f7ff !important;}
p, label, div {color:inherit;}
div[data-testid="stMetric"] {background:rgba(255,255,255,.07);padding:16px;border:1px solid rgba(255,255,255,.12);border-radius:15px;}
.stButton>button {border-radius:12px;border:0;background:linear-gradient(90deg,#16c7b7,#6c63ff);color:white;font-weight:700;}
.notice {padding:12px 16px;border-radius:12px;background:rgba(255,190,80,.12);border:1px solid rgba(255,190,80,.35);}
.hero {padding:24px;border-radius:20px;background:linear-gradient(110deg,rgba(20,199,183,.22),rgba(108,99,255,.25));border:1px solid rgba(255,255,255,.16);}
.small {color:#b9c5dd;font-size:13px;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>📈 TradeMentor AI</h1><h3>A Prediction-Based Paper-Trading Coach for Beginners</h3><p>Learn market behaviour. Understand AI predictions. Practise with virtual money.</p></div>', unsafe_allow_html=True)
st.markdown('<div class="notice">⚠️ <b>Learning-only simulator.</b> Uses virtual money. Predictions can be wrong. This is not financial advice. Never use this prototype to make real trades.</div>', unsafe_allow_html=True)

ASSETS = {
    "Reliance Industries (NSE)": "RELIANCE.NS",
    "TCS (NSE)": "TCS.NS",
    "Infosys (NSE)": "INFY.NS",
    "Nifty 50": "^NSEI",
    "Bitcoin (USD)": "BTC-USD",
}

@st.cache_data(ttl=900, show_spinner=False)
def load_prices(ticker, period):
    df = yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.title)
    needed = ["Open", "High", "Low", "Close", "Volume"]
    for col in needed:
        if col not in df.columns:
            if col == "Volume":
                df[col] = 0
            else:
                return pd.DataFrame()
    return df[needed].dropna(subset=["Close"]).copy()

def make_features(raw):
    d = raw.copy()
    d["Return"] = d["Close"].pct_change()
    d["MA5"] = d["Close"].rolling(5).mean()
    d["MA20"] = d["Close"].rolling(20).mean()
    delta = d["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    d["RSI"] = 100 - (100 / (1 + rs))
    d["Volatility"] = d["Return"].rolling(10).std() * np.sqrt(10)
    d["VolumeChange"] = d["Volume"].pct_change().replace([np.inf, -np.inf], np.nan)
    next_close = d["Close"].shift(-1)
    d["Target"] = (next_close > d["Close"]).astype(float)
    d.loc[next_close.isna(), "Target"] = np.nan
    return d.replace([np.inf, -np.inf], np.nan)

FEATURES = ["Return", "MA5", "MA20", "RSI", "Volatility", "VolumeChange"]

def train_models(featured):
    data = featured.dropna(subset=FEATURES + ["Target"]).copy()
    if len(data) < 100:
        raise ValueError("Not enough clean data. Select a longer history period.")
    # Time-based split: older observations train; newest observations test.
    split = int(len(data) * 0.8)
    train, test = data.iloc[:split], data.iloc[split:]
    if train["Target"].nunique() < 2:
        raise ValueError("Training data contains only one target class. Try another asset or period.")
    scaler = StandardScaler()
    x_train = scaler.fit_transform(train[FEATURES])
    x_test = scaler.transform(test[FEATURES])
    y_train, y_test = train["Target"], test["Target"]
    rf = RandomForestClassifier(n_estimators=180, max_depth=6, min_samples_leaf=3,
                                class_weight="balanced", random_state=42)
    lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    rf.fit(x_train, y_train)
    lr.fit(x_train, y_train)
    pred = rf.predict(x_test)
    metrics = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "Confusion": confusion_matrix(y_test, pred, labels=[0,1]),
        "Logistic accuracy": accuracy_score(y_test, lr.predict(x_test)),
        "Test rows": len(test),
    }
    latest_features = featured.dropna(subset=FEATURES).iloc[[-1]]
    latest_x = scaler.transform(latest_features[FEATURES])
    probability = rf.predict_proba(latest_x)[0]
    up_index = list(rf.classes_).index(1)
    down_index = list(rf.classes_).index(0)
    up_conf = float(probability[up_index])
    down_conf = float(probability[down_index])
    return rf, lr, scaler, metrics, data, up_conf, down_conf

def risk_group(featured):
    d = featured.dropna(subset=["Return", "Volatility"]).copy()
    if len(d) < 30:
        return "Not enough data"
    X = d[["Return", "Volatility"]].clip(-1, 1)
    km = KMeans(n_clusters=3, random_state=42, n_init=10)
    d["Cluster"] = km.fit_predict(X)
    order = d.groupby("Cluster")["Volatility"].mean().sort_values().index.tolist()
    latest_cluster = int(d["Cluster"].iloc[-1])
    rank = order.index(latest_cluster)
    return ["LOW", "MODERATE", "HIGH"][rank]

def explain_with_gemini(prompt):
    try:
        api_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        api_key = ""
    if not api_key:
        return None
    try:
        from google import genai
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=("You are a cautious financial-literacy teacher. Explain the supplied "
                      "educational model output in 3 short, beginner-friendly sentences. "
                      "Do not give investment advice, do not invent facts, and remind the user "
                      "that this is virtual practice only. Data: " + prompt)
        )
        return response.text
    except Exception as e:
        return "The optional explanation service is temporarily unavailable. Use the model indicators below and remember that predictions are uncertain."

# Sidebar controls
st.sidebar.title("⚙️ Project Controls")
asset_label = st.sidebar.selectbox("Choose an asset", list(ASSETS.keys()))
ticker = ASSETS[asset_label]
period_label = st.sidebar.selectbox("Historical data", ["2 years", "5 years", "10 years"], index=1)
period = {"2 years":"2y", "5 years":"5y", "10 years":"10y"}[period_label]
st.sidebar.caption("Data is fetched from Yahoo Finance when available.")
st.sidebar.markdown("---")
st.sidebar.caption("TradeMentor AI | Student prototype | Virtual money only")

with st.spinner("Fetching market data and training the models..."):
    raw = load_prices(ticker, period)
if raw.empty:
    st.error("Market data could not be loaded. Check your internet connection or try another asset.")
    st.stop()

featured = make_features(raw)
try:
    rf, lr, scaler, metrics, clean_data, up_conf, down_conf = train_models(featured)
except Exception as e:
    st.error(str(e))
    st.stop()

latest = featured.dropna(subset=FEATURES).iloc[-1]
risk = risk_group(featured)
if up_conf > 0.60:
    action, confidence = "BUY", up_conf
elif down_conf > 0.60:
    action, confidence = "SELL", down_conf
else:
    action, confidence = "HOLD", max(up_conf, down_conf)

price = float(raw["Close"].iloc[-1])
prev = float(raw["Close"].iloc[-2])
change = (price / prev - 1) * 100 if prev else 0

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["✨ AI Dashboard", "🧪 Model Lab", "💼 Paper Trading", "📘 About & Safety"])

with tab1:
    st.subheader(f"Market overview · {asset_label}")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Latest close", f"{price:,.2f}", f"{change:+.2f}%")
    c2.metric("AI direction", "UP" if up_conf >= down_conf else "DOWN")
    c3.metric("Confidence", f"{confidence*100:.1f}%")
    c4.metric("Risk group", risk)
    st.markdown("### 🤖 TradeMentor's decision")
    color = {"BUY":"🟢","SELL":"🔴","HOLD":"🟡"}[action]
    st.markdown(f"## {color} {action}")
    st.progress(float(confidence), text=f"Model confidence: {confidence*100:.1f}%")
    st.caption("Confidence is the model's estimated probability, not a guarantee of correctness.")
    st.markdown("### 📊 Price movement")
    chart = px.line(raw.reset_index(), x=raw.reset_index().columns[0], y="Close",
                    title="Historical closing price", template="plotly_dark")
    chart.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(chart, use_container_width=True)
    st.markdown("### 🔍 Indicators used by the model")
    a,b,c,d = st.columns(4)
    a.metric("RSI (14)", f"{float(latest['RSI']):.1f}")
    b.metric("5-day average", f"{float(latest['MA5']):,.2f}")
    c.metric("20-day average", f"{float(latest['MA20']):,.2f}")
    d.metric("10-day volatility", f"{float(latest['Volatility'])*100:.2f}%")
    st.markdown("### 📰 Optional news sentiment")
    headline = st.text_input("Paste one market-related headline (optional)", placeholder="Example: Company reports higher quarterly revenue")
    if headline.strip():
        sentiment = TextBlob(headline).sentiment.polarity
        sentiment_label = "Positive" if sentiment > 0.1 else "Negative" if sentiment < -0.1 else "Neutral"
        st.write(f"**Sentiment:** {sentiment_label} · score {sentiment:.2f}")
        st.caption("This simple text-polarity component is a classroom demonstration, not FinBERT.")
    st.markdown("### 💬 AI explanation")
    explanation_prompt = (f"Asset: {asset_label}. Direction probabilities: UP {up_conf:.2f}, DOWN {down_conf:.2f}. "
                          f"Decision: {action}. RSI: {latest['RSI']:.1f}. Risk group: {risk}. "
                          f"Volatility: {latest['Volatility']:.4f}.")
    if st.button("Generate beginner-friendly explanation"):
        generated = explain_with_gemini(explanation_prompt)
        if generated:
            st.success(generated)
        else:
            st.info(f"The model suggests {action} because its estimated UP probability is {up_conf:.1%} "
                    f"and DOWN probability is {down_conf:.1%}. RSI is {latest['RSI']:.1f} and the current "
                    f"risk group is {risk}. This is a rule-based fallback explanation; add a Gemini API key "
                    f"to enable the Generative AI explanation. This is virtual practice, not financial advice.")

with tab2:
    st.subheader("🧪 Model performance")
    st.write("The newest 20% of the time-ordered data is used for testing. The data is not randomly shuffled.")
    m1,m2,m3 = st.columns(3)
    m1.metric("Random Forest accuracy", f"{metrics['Accuracy']*100:.1f}%")
    m2.metric("Precision", f"{metrics['Precision']*100:.1f}%")
    m3.metric("Recall", f"{metrics['Recall']*100:.1f}%")
    st.metric("Logistic Regression baseline accuracy", f"{metrics['Logistic accuracy']*100:.1f}%")
    cm = pd.DataFrame(metrics["Confusion"], index=["Actual DOWN","Actual UP"], columns=["Predicted DOWN","Predicted UP"])
    st.write("**Confusion matrix (Random Forest)**")
    st.dataframe(cm, use_container_width=True)
    st.caption(f"Test observations: {metrics['Test rows']}. Historical results do not guarantee future performance.")
    st.markdown("### Feature importance")
    imp = pd.DataFrame({"Feature":FEATURES, "Importance":rf.feature_importances_}).sort_values("Importance", ascending=True)
    fig = px.bar(imp, x="Importance", y="Feature", orientation="h", template="plotly_dark")
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("### Daily return distribution")
    hist = px.histogram(clean_data, x="Return", nbins=40, template="plotly_dark", title="Daily percentage returns")
    hist.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(hist, use_container_width=True)

with tab3:
    st.subheader("💼 Virtual paper-trading account")
    if "cash" not in st.session_state:
        st.session_state.cash = 100000.0
        st.session_state.holdings = {}
        st.session_state.trades = []
    shares = st.session_state.holdings.get(ticker, 0)
    portfolio_value = st.session_state.cash + shares * price
    p1,p2,p3 = st.columns(3)
    p1.metric("Virtual cash", f"₹{st.session_state.cash:,.2f}")
    p2.metric("Units held", f"{shares:.4f}")
    p3.metric("Portfolio value", f"₹{portfolio_value:,.2f}")
    st.caption("Starting virtual balance: ₹1,00,000. This simulator stores data only during the current app session.")
    quantity = st.number_input("Quantity to trade", min_value=0.0, value=1.0, step=1.0)
    buy_col, sell_col = st.columns(2)
    with buy_col:
        if st.button("🟢 Buy with virtual cash"):
            cost = quantity * price
            if quantity <= 0:
                st.warning("Enter a quantity greater than zero.")
            elif cost > st.session_state.cash:
                st.error("Not enough virtual cash.")
            else:
                st.session_state.cash -= cost
                st.session_state.holdings[ticker] = shares + quantity
                st.session_state.trades.append({"Time":str(date.today()),"Asset":asset_label,"Action":"BUY","Quantity":quantity,"Price":price})
                st.success("Virtual purchase completed.")
                st.rerun()
    with sell_col:
        if st.button("🔴 Sell virtual units"):
            if quantity <= 0 or quantity > shares:
                st.error("You do not have enough units to sell.")
            else:
                st.session_state.cash += quantity * price
                st.session_state.holdings[ticker] = shares - quantity
                st.session_state.trades.append({"Time":str(date.today()),"Asset":asset_label,"Action":"SELL","Quantity":quantity,"Price":price})
                st.success("Virtual sale completed.")
                st.rerun()
    st.markdown("### Trade history")
    if st.session_state.trades:
        st.dataframe(pd.DataFrame(st.session_state.trades), use_container_width=True)
    else:
        st.info("No virtual trades yet. Try buying one unit.")
    if st.button("↩️ Reset virtual account"):
        st.session_state.cash = 100000.0
        st.session_state.holdings = {}
        st.session_state.trades = []
        st.rerun()

with tab4:
    st.subheader("📘 About this student project")
    st.write("TradeMentor AI is a prediction-based paper-trading coach for beginners. It demonstrates supervised machine learning, unsupervised clustering, a rule-based decision agent, market indicators, sentiment analysis and an optional Generative AI explanation.")
    st.markdown("**Responsible AI practices**")
    st.markdown("- Virtual money only; no broker connection or real orders.")
    st.markdown("- Displays model confidence and test metrics.")
    st.markdown("- Uses chronological train/test splitting to reduce data leakage.")
    st.markdown("- Explains that predictions are uncertain.")
    st.markdown("- No bank, demat or personal financial details are requested.")
    st.markdown("- Human user remains responsible for decisions.")
    st.markdown("**Limitations**")
    st.markdown("- Market data may be delayed, incomplete or unavailable.")
    st.markdown("- Historical patterns may not repeat.")
    st.markdown("- News sentiment entered by the user is a basic TextBlob demonstration, not FinBERT.")
    st.markdown("- K-Means risk grouping is a simplified volatility-based classroom demonstration.")
    st.markdown("- The optional Gemini explanation requires an API key and may be subject to free-tier quotas.")
    st.caption("Project disclaimer: This tool is for education only and is not financial advice.")
