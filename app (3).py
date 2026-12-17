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
from datetime import date

st.set_page_config(page_title="TradeMentor AI", page_icon="📈", layout="wide")

# IMPROVED DARK THEME: high-contrast text and controls
st.markdown("""
<style>
.stApp {background:linear-gradient(135deg,#071426,#101b35,#201642); color:#fff !important;}
.stApp p,.stApp label,.stApp .stMarkdown,.stApp .stMarkdown p,
.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stMetricLabel"],
.stApp [data-testid="stMetricValue"],.stApp [data-testid="stMetricDelta"],
.stApp h1,.stApp h2,.stApp h3,.stApp h4 {color:#fff !important;}
[data-testid="stSidebar"] {background:#0b1428;}
[data-testid="stSidebar"] * {color:#fff !important;}
.stTextInput input,.stNumberInput input,.stTextArea textarea {
 color:#fff !important;background:#182943 !important;
}
/* Sidebar dropdowns: force readable text in both closed and open states */
[data-testid="stSidebar"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] [data-baseweb="select"] > div > div,
[data-testid="stSidebar"] [data-baseweb="select"] input,
[data-testid="stSidebar"] [data-baseweb="select"] span,
[data-testid="stSidebar"] [data-baseweb="select"] div {
 background-color: #182943 !important;
 color: #FFFFFF !important;
}

/* Dropdown menu options after clicking the selector */
[data-baseweb="popover"],
[data-baseweb="popover"] *,
[role="listbox"],
[role="option"] {
 background-color: #182943 !important;
 color: #FFFFFF !important;
}

/* Keep dropdown arrows visible */
[data-testid="stSidebar"] [data-baseweb="select"] svg {
 fill: #FFFFFF !important;
 color: #FFFFFF !important;
}

/* Sidebar labels and helper text */
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] small,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
 color: #FFFFFF !important;
 opacity: 1 !important;
}
.stButton>button {
 background:linear-gradient(90deg,#16c7b7,#6c63ff);color:#fff !important;
 border:0;border-radius:12px;font-weight:700;
}
.stButton>button:hover {border:1px solid #fff;color:#fff !important;}
[data-testid="stMetric"] {
 background:rgba(255,255,255,.08);padding:16px;
 border:1px solid rgba(255,255,255,.15);border-radius:15px;
}
.notice {padding:12px 16px;border-radius:12px;background:rgba(255,190,80,.12);
 border:1px solid rgba(255,190,80,.35);color:#fff !important;}
.hero {padding:24px;border-radius:20px;
 background:linear-gradient(110deg,rgba(20,199,183,.22),rgba(108,99,255,.25));
 border:1px solid rgba(255,255,255,.16);}
.hero h1,.hero h3,.hero p {color:#fff !important;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
<h1>📈 TradeMentor AI</h1>
<h3>A Prediction-Based Paper-Trading Coach for Beginners</h3>
<p>Learn market behaviour. Understand AI predictions. Practise with virtual money.</p>
</div>
""", unsafe_allow_html=True)
st.markdown("""
<div class="notice">⚠️ <b>Learning-only simulator.</b> Uses virtual money. Predictions can be wrong.
This is not financial advice. Never use this prototype to make real trades.</div>
""", unsafe_allow_html=True)

ASSETS = {
    "Reliance Industries (NSE)": "RELIANCE.NS",
    "TCS (NSE)": "TCS.NS",
    "Infosys (NSE)": "INFY.NS",
    "Nifty 50": "^NSEI",
    "Bitcoin (USD)": "BTC-USD",
}
FEATURES = ["Return", "MA5", "MA20", "RSI", "Volatility", "VolumeChange"]

@st.cache_data(ttl=900, show_spinner=False)
def load_prices(ticker, period):
    df = yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.title)
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        if col not in df.columns:
            if col == "Volume":
                df[col] = 0
            else:
                return pd.DataFrame()
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])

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
    d["VolumeChange"] = d["Volume"].pct_change().replace([np.inf,-np.inf],np.nan)
    d["Target"] = (d["Close"].shift(-1) > d["Close"]).astype(int)
    return d.replace([np.inf,-np.inf],np.nan)

def train_models(featured):
    data = featured.dropna(subset=FEATURES+["Target"]).copy()
    if len(data) < 100:
        raise ValueError("Not enough clean data. Select a longer history period.")
    cut = int(len(data)*.8)
    train, test = data.iloc[:cut], data.iloc[cut:]
    if train["Target"].nunique() < 2:
        raise ValueError("Training data contains only one target class. Try another asset or period.")
    scaler = StandardScaler()
    x_train = scaler.fit_transform(train[FEATURES])
    x_test = scaler.transform(test[FEATURES])
    rf = RandomForestClassifier(n_estimators=180,max_depth=6,min_samples_leaf=3,
                                class_weight="balanced",random_state=42)
    lr = LogisticRegression(max_iter=1000,class_weight="balanced",random_state=42)
    rf.fit(x_train,train["Target"])
    lr.fit(x_train,train["Target"])
    pred = rf.predict(x_test)
    metrics = {
        "Accuracy":accuracy_score(test["Target"],pred),
        "Precision":precision_score(test["Target"],pred,zero_division=0),
        "Recall":recall_score(test["Target"],pred,zero_division=0),
        "Confusion":confusion_matrix(test["Target"],pred,labels=[0,1]),
        "Logistic accuracy":accuracy_score(test["Target"],lr.predict(x_test)),
        "Test rows":len(test)
    }
    probs = rf.predict_proba(scaler.transform(data[FEATURES].iloc[[-1]]))[0]
    up = float(probs[list(rf.classes_).index(1)])
    down = float(probs[list(rf.classes_).index(0)])
    return rf, metrics, data, up, down

def risk_group(featured):
    d = featured.dropna(subset=["Return","Volatility"]).copy()
    if len(d)<30:
        return "Not enough data"
    d["Cluster"] = KMeans(n_clusters=3,random_state=42,n_init=10).fit_predict(
        d[["Return","Volatility"]].clip(-1,1))
    order = d.groupby("Cluster")["Volatility"].mean().sort_values().index.tolist()
    return ["LOW","MODERATE","HIGH"][order.index(int(d["Cluster"].iloc[-1]))]

def gemini_explanation(prompt):
    try:
        key = st.secrets.get("GEMINI_API_KEY","")
    except Exception:
        key = ""
    if not key:
        return None
    try:
        from google import genai
        client = genai.Client(api_key=key)
        result = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=("Explain this educational model output in three simple sentences. "
                      "Do not give investment advice or invent facts. Remind the user "
                      "this is virtual practice only. Data: "+prompt))
        return result.text
    except Exception:
        return "The optional Gemini explanation is temporarily unavailable. Please use the model indicators and remember that predictions are uncertain."

# Sidebar
st.sidebar.title("⚙️ Project Controls")
asset_label = st.sidebar.selectbox("Choose an asset",list(ASSETS.keys()))
ticker = ASSETS[asset_label]
period_label = st.sidebar.selectbox("Historical data",["2 years","5 years","10 years"],index=1)
period = {"2 years":"2y","5 years":"5y","10 years":"10y"}[period_label]
st.sidebar.caption("Data is fetched from Yahoo Finance when available.")
st.sidebar.markdown("---")
st.sidebar.caption("TradeMentor AI | Student prototype | Virtual money only")

with st.spinner("Fetching market data and training the models..."):
    raw = load_prices(ticker,period)
if raw.empty:
    st.error("Market data could not be loaded. Check your internet connection or try another asset.")
    st.stop()

featured = make_features(raw)
try:
    rf,metrics,clean_data,up_conf,down_conf = train_models(featured)
except Exception as e:
    st.error(str(e))
    st.stop()

latest = featured.dropna(subset=FEATURES).iloc[-1]
risk = risk_group(featured)
if up_conf>.60:
    action,confidence="BUY",up_conf
elif down_conf>.60:
    action,confidence="SELL",down_conf
else:
    action,confidence="HOLD",max(up_conf,down_conf)
price = float(raw["Close"].iloc[-1])
previous = float(raw["Close"].iloc[-2])
change = (price/previous-1)*100 if previous else 0

tab1,tab2,tab3,tab4 = st.tabs(["✨ AI Dashboard","🧪 Model Lab","💼 Paper Trading","📘 About & Safety"])

with tab1:
    st.subheader(f"Market overview · {asset_label}")
    a,b,c,d = st.columns(4)
    a.metric("Latest close",f"{price:,.2f}",f"{change:+.2f}%")
    b.metric("AI direction","UP" if up_conf>=down_conf else "DOWN")
    c.metric("Confidence",f"{confidence*100:.1f}%")
    d.metric("Risk group",risk)
    st.markdown("### 🤖 TradeMentor's decision")
    st.markdown(f"## { {'BUY':'🟢','SELL':'🔴','HOLD':'🟡'}[action] } {action}")
    st.progress(float(confidence),text=f"Model confidence: {confidence*100:.1f}%")
    st.caption("Confidence is the model's estimated probability, not a guarantee of correctness.")
    st.markdown("### 📊 Price movement")
    chart_data = raw.reset_index()
    chart = px.line(chart_data,x=chart_data.columns[0],y="Close",
                    title="Historical closing price",template="plotly_dark")
    chart.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1730",
        plot_bgcolor="#0b1730",
        font=dict(color="#FFFFFF", size=14, family="Arial"),
        title=dict(font=dict(color="#FFFFFF", size=20)),
        xaxis=dict(
            title=dict(text="Date", font=dict(color="#FFFFFF", size=14)),
            tickfont=dict(color="#FFFFFF", size=12),
            showgrid=True,
            gridcolor="rgba(255,255,255,0.12)",
            zerolinecolor="rgba(255,255,255,0.25)"
        ),
        yaxis=dict(
            title=dict(text="Closing Price", font=dict(color="#FFFFFF", size=14)),
            tickfont=dict(color="#FFFFFF", size=12),
            showgrid=True,
            gridcolor="rgba(255,255,255,0.12)",
            zerolinecolor="rgba(255,255,255,0.25)"
        ),
        legend=dict(font=dict(color="#FFFFFF"))
    )
    st.plotly_chart(chart,use_container_width=True)
    st.markdown("### 🔍 Indicators used by the model")
    x1,x2,x3,x4 = st.columns(4)
    x1.metric("RSI (14)",f"{float(latest['RSI']):.1f}")
    x2.metric("5-day average",f"{float(latest['MA5']):,.2f}")
    x3.metric("20-day average",f"{float(latest['MA20']):,.2f}")
    x4.metric("10-day volatility",f"{float(latest['Volatility'])*100:.2f}%")
    st.markdown("### 📰 Optional news sentiment")
    headline = st.text_input("Paste one market-related headline (optional)",
                             placeholder="Example: Company reports higher quarterly revenue")
    if headline.strip():
        score = TextBlob(headline).sentiment.polarity
        label = "Positive" if score>.1 else "Negative" if score<-.1 else "Neutral"
        st.write(f"**Sentiment:** {label} · score {score:.2f}")
        st.caption("This simple text-polarity component is a classroom demonstration, not FinBERT.")
    st.markdown("### 💬 AI explanation")
    prompt = (f"Asset: {asset_label}. UP probability: {up_conf:.2f}. DOWN probability: "
              f"{down_conf:.2f}. Decision: {action}. RSI: {latest['RSI']:.1f}. "
              f"Risk group: {risk}. Volatility: {latest['Volatility']:.4f}.")
    if st.button("Generate beginner-friendly explanation"):
        answer = gemini_explanation(prompt)
        if answer:
            st.success(answer)
        else:
            st.info(f"The model suggests {action}. Its estimated UP probability is {up_conf:.1%} "
                    f"and DOWN probability is {down_conf:.1%}. RSI is {latest['RSI']:.1f}; "
                    f"the risk group is {risk}. This is a rule-based fallback explanation. "
                    "Add a Gemini API key for the optional Generative AI explanation. "
                    "This is virtual practice, not financial advice.")

with tab2:
    st.subheader("🧪 Model performance")
    st.write("The newest 20% of time-ordered data is used for testing; data is not randomly shuffled.")
    m1,m2,m3 = st.columns(3)
    m1.metric("Random Forest accuracy",f"{metrics['Accuracy']*100:.1f}%")
    m2.metric("Precision",f"{metrics['Precision']*100:.1f}%")
    m3.metric("Recall",f"{metrics['Recall']*100:.1f}%")
    st.metric("Logistic Regression baseline accuracy",f"{metrics['Logistic accuracy']*100:.1f}%")
    matrix = pd.DataFrame(metrics["Confusion"],index=["Actual DOWN","Actual UP"],
                          columns=["Predicted DOWN","Predicted UP"])
    st.write("**Confusion matrix (Random Forest)**")
    st.dataframe(matrix,use_container_width=True)
    st.caption(f"Test observations: {metrics['Test rows']}. Historical results do not guarantee future performance.")
    st.markdown("### Feature importance")
    imp = pd.DataFrame({"Feature":FEATURES,"Importance":rf.feature_importances_}).sort_values("Importance")
    fig = px.bar(imp,x="Importance",y="Feature",orientation="h",template="plotly_dark")
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1730",
        plot_bgcolor="#0b1730",
        font=dict(color="#FFFFFF", size=14, family="Arial"),
        title=dict(font=dict(color="#FFFFFF", size=20)),
        xaxis=dict(tickfont=dict(color="#FFFFFF", size=12),
                   title=dict(font=dict(color="#FFFFFF", size=14)),
                   gridcolor="rgba(255,255,255,0.12)"),
        yaxis=dict(tickfont=dict(color="#FFFFFF", size=12),
                   title=dict(font=dict(color="#FFFFFF", size=14)),
                   gridcolor="rgba(255,255,255,0.12)")
    )
    st.plotly_chart(fig,use_container_width=True)
    st.markdown("### Daily return distribution")
    hist = px.histogram(clean_data,x="Return",nbins=40,template="plotly_dark",
                        title="Daily percentage returns")
    hist.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1730",
        plot_bgcolor="#0b1730",
        font=dict(color="#FFFFFF", size=14, family="Arial"),
        title=dict(font=dict(color="#FFFFFF", size=20)),
        xaxis=dict(tickfont=dict(color="#FFFFFF", size=12),
                   title=dict(font=dict(color="#FFFFFF", size=14)),
                   gridcolor="rgba(255,255,255,0.12)"),
        yaxis=dict(tickfont=dict(color="#FFFFFF", size=12),
                   title=dict(font=dict(color="#FFFFFF", size=14)),
                   gridcolor="rgba(255,255,255,0.12)")
    )
    st.plotly_chart(hist,use_container_width=True)

with tab3:
    st.subheader("💼 Virtual paper-trading account")
    if "cash" not in st.session_state:
        st.session_state.cash=100000.0
        st.session_state.holdings={}
        st.session_state.trades=[]
    shares=st.session_state.holdings.get(ticker,0)
    total=st.session_state.cash+shares*price
    p1,p2,p3=st.columns(3)
    p1.metric("Virtual cash",f"₹{st.session_state.cash:,.2f}")
    p2.metric("Units held",f"{shares:.4f}")
    p3.metric("Portfolio value",f"₹{total:,.2f}")
    st.caption("Starting virtual balance: ₹1,00,000. Portfolio data lasts only during the current app session.")
    qty=st.number_input("Quantity to trade",min_value=0.0,value=1.0,step=1.0)
    buy_col,sell_col=st.columns(2)
    with buy_col:
        if st.button("🟢 Buy with virtual cash"):
            cost=qty*price
            if qty<=0:
                st.warning("Enter a quantity greater than zero.")
            elif cost>st.session_state.cash:
                st.error("Not enough virtual cash.")
            else:
                st.session_state.cash-=cost
                st.session_state.holdings[ticker]=shares+qty
                st.session_state.trades.append({"Date":str(date.today()),"Asset":asset_label,
                    "Action":"BUY","Quantity":qty,"Price":price})
                st.success("Virtual purchase completed.")
                st.rerun()
    with sell_col:
        if st.button("🔴 Sell virtual units"):
            if qty<=0 or qty>shares:
                st.error("You do not have enough units to sell.")
            else:
                st.session_state.cash+=qty*price
                st.session_state.holdings[ticker]=shares-qty
                st.session_state.trades.append({"Date":str(date.today()),"Asset":asset_label,
                    "Action":"SELL","Quantity":qty,"Price":price})
                st.success("Virtual sale completed.")
                st.rerun()
    st.markdown("### Trade history")
    if st.session_state.trades:
        st.dataframe(pd.DataFrame(st.session_state.trades),use_container_width=True)
    else:
        st.info("No virtual trades yet. Try buying one unit.")
    if st.button("↩️ Reset virtual account"):
        st.session_state.cash=100000.0
        st.session_state.holdings={}
        st.session_state.trades=[]
        st.rerun()

with tab4:
    st.subheader("📘 About this student project")
    st.write("TradeMentor AI is a prediction-based paper-trading coach for beginners. It demonstrates supervised machine learning, unsupervised clustering, a rule-based decision agent, market indicators, sentiment analysis and an optional Generative AI explanation.")
    st.markdown("**Responsible AI practices**")
    st.markdown("""
    - Virtual money only; no broker connection or real orders.
    - Displays model confidence and test metrics.
    - Uses chronological train/test splitting to reduce data leakage.
    - Explains that predictions are uncertain.
    - No bank, Demat or personal financial details are requested.
    - Human user remains responsible for decisions.
    """)
    st.markdown("**Limitations**")
    st.markdown("""
    - Market data may be delayed, incomplete or unavailable.
    - Historical patterns may not repeat.
    - User-entered news sentiment is a basic TextBlob demonstration, not FinBERT.
    - K-Means risk grouping is a simplified volatility-based classroom demonstration.
    - Optional Gemini explanation requires an API key and may have free-tier quotas.
    - Virtual portfolio resets when the app session restarts.
    """)
    st.caption("Project disclaimer: This tool is for education only and is not financial advice.")
