import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import LabelEncoder
import os
import warnings

warnings.filterwarnings("ignore")

# ─── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Zomato Rating Prediction",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="st-"] { font-family: 'Inter', sans-serif; }

.main-header {
    background: linear-gradient(135deg, #e63946 0%, #d62828 50%, #a4161a 100%);
    padding: 2.5rem 2rem; border-radius: 16px; margin-bottom: 2rem;
    text-align: center; box-shadow: 0 8px 32px rgba(230,57,70,.3);
}
.main-header h1 { color:#fff; font-size:2.4rem; font-weight:800; margin:0; }
.main-header p  { color:rgba(255,255,255,.85); font-size:1.1rem; margin-top:.5rem; font-weight:300; }

.metric-card {
    background: linear-gradient(135deg,#1d3557 0%,#264653 100%);
    padding:1.5rem; border-radius:14px; text-align:center;
    box-shadow:0 4px 20px rgba(29,53,87,.25); transition:transform .2s ease;
}
.metric-card:hover { transform:translateY(-4px); }
.metric-card h3 { color:rgba(255,255,255,.7); font-size:.85rem; font-weight:500;
    margin:0; text-transform:uppercase; letter-spacing:1px; }
.metric-card h2 { color:#f1faee; font-size:2rem; font-weight:700; margin:.3rem 0 0; }

.section-header {
    color:#1d3557; font-size:1.5rem; font-weight:700;
    margin-top:2rem; margin-bottom:1rem; padding-bottom:.5rem;
    border-bottom:3px solid #e63946; display:inline-block;
}

.insight-box {
    background:linear-gradient(135deg,#f8f9fa 0%,#e9ecef 100%);
    border-left:4px solid #e63946; padding:1rem 1.5rem;
    border-radius:0 10px 10px 0; margin:1rem 0; font-size:.95rem; color:#495057;
}

.model-result {
    background:#fff; border:1px solid #dee2e6; border-radius:12px;
    padding:1.2rem; text-align:center;
    box-shadow:0 2px 12px rgba(0,0,0,.06); transition:all .2s ease;
}
.model-result:hover { box-shadow:0 4px 20px rgba(0,0,0,.12); transform:translateY(-2px); }
.model-result.best { border:2px solid #2a9d8f; background:linear-gradient(135deg,#f0faf8,#e6f7f4); }

div[data-testid="stSidebar"] { background:linear-gradient(180deg,#1d3557 0%,#264653 100%); }
div[data-testid="stSidebar"] .stMarkdown h1,
div[data-testid="stSidebar"] .stMarkdown h2,
div[data-testid="stSidebar"] .stMarkdown h3,
div[data-testid="stSidebar"] .stMarkdown p,
div[data-testid="stSidebar"] .stMarkdown label { color:#f1faee !important; }
</style>
""",
    unsafe_allow_html=True,
)


# ─── Data Loading & Cleaning (mirrors the notebook) ───────────────────────────
@st.cache_data
def load_data():
    """Load raw zomato.csv → clean → return two DataFrames:
       df_display  : cleaned with original string columns (for EDA visuals)
       df_model    : label-encoded numerics (for modelling)
    """
    csv_path = os.path.join(os.path.dirname(__file__), "zomato.csv")
    raw = pd.read_csv(csv_path)

    # 1. Drop unnecessary columns
    df = raw.drop(["url", "phone"], axis=1)

    # 2. Drop nulls & duplicates
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)

    # 3. Rename columns
    df = df.rename(columns={
        "approx_cost(for two people)": "cost",
        "listed_in(type)": "type",
        "listed_in(city)": "city",
    })

    # 4. Clean cost column (remove commas → float)
    df["cost"] = df["cost"].apply(lambda x: str(x).replace(",", ""))
    df["cost"] = df["cost"].astype(float)

    # 5. Clean rate column (remove '/5', drop 'NEW')
    df = df[df["rate"] != "NEW"].copy()
    df["rate"] = df["rate"].apply(lambda x: float(str(x).replace("/5", "").strip()))

    df.reset_index(drop=True, inplace=True)

    # ── Build display DF (keeps string labels) ──
    df_display = df.copy()

    # ── Build model DF (label-encoded) ──
    df_model = df.copy()
    le_dict = {}                              # store encoders for prediction page
    for col in ["online_order", "book_table", "location", "rest_type",
                "dish_liked", "cuisines", "menu_item"]:
        le = LabelEncoder()
        df_model[col] = le.fit_transform(df_model[col].astype(str))
        le_dict[col] = le

    return df_display, df_model, le_dict


@st.cache_resource
def train_all_models(_df_model):
    """Train four regression models, return results dict."""
    feature_cols = ["online_order", "book_table", "votes", "location",
                    "rest_type", "cuisines", "cost", "menu_item"]
    X = _df_model[feature_cols]
    y = _df_model["rate"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=10
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(min_samples_leaf=0.01),
        "Random Forest": RandomForestRegressor(
            n_estimators=650, random_state=245, min_samples_leaf=0.0001
        ),
        "Extra Trees": ExtraTreesRegressor(n_estimators=120, random_state=42),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        results[name] = {
            "r2": r2_score(y_test, y_pred),
            "mae": mean_absolute_error(y_test, y_pred),
            "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
            "model": model,
            "y_pred": y_pred,
            "y_test": np.array(y_test),
        }
    return results


# ─── Load once ─────────────────────────────────────────────────────────────────
df_display, df_model, le_dict = load_data()

# ─── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.markdown("# 🍽️ Navigation")
page = st.sidebar.radio(
    "Go to",
    ["📊 Overview", "🔍 EDA", "🤖 Model Training", "🎯 Predict Rating"],
    label_visibility="collapsed",
)
st.sidebar.markdown("---")
st.sidebar.markdown("### 📋 Dataset Info")
st.sidebar.markdown(f"**Rows:** {len(df_display):,}")
st.sidebar.markdown(f"**Columns:** {len(df_display.columns)}")
st.sidebar.markdown("**City:** Bangalore")
st.sidebar.markdown("**Source:** Kaggle / Zomato")


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE 1 — Overview
# ═══════════════════════════════════════════════════════════════════════════════
if page == "📊 Overview":
    st.markdown(
        '<div class="main-header"><h1>🍽️ Zomato Restaurant Rating Prediction</h1>'
        '<p>Exploratory Data Analysis &amp; ML on Bangalore Restaurant Data</p></div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    for col, lbl, val in [
        (c1, "Total Restaurants", f"{len(df_display):,}"),
        (c2, "Avg Rating", f"{df_display['rate'].mean():.2f}"),
        (c3, "Unique Locations", f"{df_display['location'].nunique()}"),
        (c4, "Avg Cost (₹)", f"{df_display['cost'].mean():.0f}"),
    ]:
        col.markdown(
            f'<div class="metric-card"><h3>{lbl}</h3><h2>{val}</h2></div>',
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<p class="section-header">📄 Dataset Preview</p>', unsafe_allow_html=True)
    st.dataframe(df_display.head(20), use_container_width=True)

    st.markdown('<p class="section-header">ℹ️ About This Project</p>', unsafe_allow_html=True)
    st.markdown(
        '<div class="insight-box"><strong>Objective:</strong> Perform extensive EDA on the '
        'Zomato Bangalore dataset and build ML models to predict restaurant ratings based on '
        'features like online-order availability, table booking, votes, location, restaurant '
        'type, cuisines, and cost for two.</div>',
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Features used for prediction:**")
        st.markdown(
            "- `online_order` – Online ordering (Yes/No)\n"
            "- `book_table` – Table booking (Yes/No)\n"
            "- `votes` – Total votes\n"
            "- `location` – Neighbourhood\n"
            "- `rest_type` – Restaurant type\n"
            "- `cuisines` – Cuisines served\n"
            "- `cost` – Approx cost for two\n"
            "- `menu_item` – Menu items"
        )
    with c2:
        st.markdown("**Models compared:**")
        st.markdown(
            "- 📈 Linear Regression\n"
            "- 🌳 Decision Tree Regressor\n"
            "- 🌲 Random Forest Regressor\n"
            "- 🌿 Extra Trees Regressor"
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE 2 — EDA
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 EDA":
    st.markdown(
        '<div class="main-header"><h1>🔍 Exploratory Data Analysis</h1>'
        '<p>Visual insights into the Zomato Bangalore restaurant dataset</p></div>',
        unsafe_allow_html=True,
    )

    # ── Top Restaurant Chains ──
    st.markdown('<p class="section-header">🏪 Most Famous Restaurant Chains</p>',
                unsafe_allow_html=True)
    chains = df_display["name"].value_counts().head(20)
    fig = px.bar(x=chains.values, y=chains.index, orientation="h",
                 color=chains.values, color_continuous_scale="Reds",
                 labels={"x": "Number of Outlets", "y": ""})
    fig.update_layout(height=500, yaxis=dict(autorange="reversed"),
                      coloraxis_showscale=False, template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown(
        '<div class="insight-box"><strong>Insight:</strong> Onesta, Empire Restaurant '
        '&amp; KFC are the most popular chains in Bangalore.</div>',
        unsafe_allow_html=True,
    )

    # ── Online Order + Book Table ──
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<p class="section-header">📱 Online Order</p>', unsafe_allow_html=True)
        oo = df_display["online_order"].value_counts()
        fig = px.pie(values=oo.values, names=oo.index, hole=0.45,
                     color_discrete_sequence=["#e63946", "#457b9d"])
        fig.update_traces(textinfo="percent+label", textfont_size=14)
        fig.update_layout(height=380, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('<div class="insight-box"><strong>Insight:</strong> Most restaurants offer online ordering.</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<p class="section-header">🪑 Table Booking</p>', unsafe_allow_html=True)
        bt = df_display["book_table"].value_counts()
        fig = px.pie(values=bt.values, names=bt.index, hole=0.45,
                     color_discrete_sequence=["#264653", "#2a9d8f"])
        fig.update_traces(textinfo="percent+label", textfont_size=14)
        fig.update_layout(height=380, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('<div class="insight-box"><strong>Insight:</strong> Most restaurants do NOT offer table booking.</div>', unsafe_allow_html=True)

    # ── Rating Distribution ──
    st.markdown('<p class="section-header">⭐ Rating Distribution</p>', unsafe_allow_html=True)
    fig = px.histogram(df_display, x="rate", nbins=30,
                       color_discrete_sequence=["#e63946"],
                       labels={"rate": "Rating", "count": "Count"})
    fig.update_layout(template="plotly_white", height=400,
                      xaxis_title="Rating", yaxis_title="Number of Restaurants")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('<div class="insight-box"><strong>Insight:</strong> Most ratings fall between 3.5 and 4.5.</div>', unsafe_allow_html=True)

    # ── Top Locations ──
    st.markdown('<p class="section-header">📍 Top Restaurant Locations</p>', unsafe_allow_html=True)
    loc = df_display["location"].value_counts().head(20)
    fig = px.bar(x=loc.values, y=loc.index, orientation="h",
                 color=loc.values, color_continuous_scale="Teal",
                 labels={"x": "Number of Restaurants", "y": ""})
    fig.update_layout(height=500, yaxis=dict(autorange="reversed"),
                      coloraxis_showscale=False, template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown(
        '<div class="insight-box"><strong>Insight:</strong> Koramangala 5th Block, BTM '
        '&amp; Indiranagar have the highest concentration of restaurants.</div>',
        unsafe_allow_html=True,
    )

    # ── Restaurant Types ──
    st.markdown('<p class="section-header">🍴 Top Restaurant Types</p>', unsafe_allow_html=True)
    rt = df_display["rest_type"].value_counts().head(15)
    fig = px.bar(x=rt.values, y=rt.index, orientation="h",
                 color=rt.values, color_continuous_scale="Oranges",
                 labels={"x": "Count", "y": ""})
    fig.update_layout(height=450, yaxis=dict(autorange="reversed"),
                      coloraxis_showscale=False, template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)

    # ── Cost Distribution ──
    st.markdown('<p class="section-header">💰 Cost for Two Distribution</p>', unsafe_allow_html=True)
    fig = px.histogram(df_display, x="cost", nbins=50,
                       color_discrete_sequence=["#2a9d8f"],
                       labels={"cost": "Approx Cost (₹)"})
    fig.update_layout(template="plotly_white", height=400)
    st.plotly_chart(fig, use_container_width=True)

    # ── Votes vs Rating ──
    st.markdown('<p class="section-header">📊 Votes vs Rating</p>', unsafe_allow_html=True)
    sample = df_display.sample(min(2000, len(df_display)), random_state=42)
    fig = px.scatter(sample, x="votes", y="rate", color="rate",
                     color_continuous_scale="RdYlGn", opacity=0.6,
                     labels={"votes": "Number of Votes", "rate": "Rating"})
    fig.update_layout(template="plotly_white", height=450)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown(
        '<div class="insight-box"><strong>Insight:</strong> Higher-voted restaurants tend '
        'to have higher ratings. Votes is the most correlated feature with rating.</div>',
        unsafe_allow_html=True,
    )

    # ── Correlation Heatmap ──
    st.markdown('<p class="section-header">🔥 Correlation Heatmap</p>', unsafe_allow_html=True)
    corr = df_model[["online_order", "book_table", "rate", "votes",
                      "location", "rest_type", "cuisines", "cost", "menu_item"]].corr()
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", aspect="auto")
    fig.update_layout(height=500, template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown(
        '<div class="insight-box"><strong>Insight:</strong> <code>rate</code> is most '
        'highly correlated with <code>votes</code>.</div>',
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE 3 — Model Training
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Model Training":
    st.markdown(
        '<div class="main-header"><h1>🤖 Model Training &amp; Comparison</h1>'
        '<p>Training multiple regression models and comparing performance</p></div>',
        unsafe_allow_html=True,
    )

    with st.spinner("🔧 Training models — please wait …"):
        results = train_all_models(df_model)

    best_name = max(results, key=lambda k: results[k]["r2"])

    # ── Cards ──
    st.markdown('<p class="section-header">📊 Performance Comparison</p>', unsafe_allow_html=True)
    cols = st.columns(len(results))
    for i, (name, res) in enumerate(results.items()):
        is_best = name == best_name
        badge = "🏆 Best" if is_best else ""
        cls = "best" if is_best else ""
        clr = "#2a9d8f" if is_best else "#e63946"
        cols[i].markdown(
            f'<div class="model-result {cls}">'
            f'<h4 style="margin:0;color:#1d3557;">{name}</h4>'
            f'<p style="font-size:.8rem;color:#6c757d;margin:.2rem 0;">{badge}</p>'
            f'<h2 style="color:{clr};margin:.5rem 0;">{res["r2"]:.4f}</h2>'
            f'<p style="font-size:.8rem;color:#6c757d;margin:0;">R² Score</p>'
            f'<hr style="margin:.5rem 0;">'
            f'<p style="font-size:.85rem;margin:.2rem 0;">MAE: <b>{res["mae"]:.4f}</b></p>'
            f'<p style="font-size:.85rem;margin:.2rem 0;">RMSE: <b>{res["rmse"]:.4f}</b></p>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── R² Bar ──
    st.markdown('<p class="section-header">📈 R² Score Comparison</p>', unsafe_allow_html=True)
    names = list(results.keys())
    r2s = [results[n]["r2"] for n in names]
    colors = ["#2a9d8f" if n == best_name else "#457b9d" for n in names]
    fig = go.Figure(go.Bar(x=names, y=r2s, marker_color=colors,
                           text=[f"{s:.4f}" for s in r2s], textposition="outside"))
    fig.update_layout(template="plotly_white", height=400,
                      yaxis_title="R² Score", yaxis_range=[0, 1.05])
    st.plotly_chart(fig, use_container_width=True)

    # ── Actual vs Predicted ──
    st.markdown(f'<p class="section-header">🎯 Actual vs Predicted — {best_name}</p>',
                unsafe_allow_html=True)
    br = results[best_name]
    rng = np.random.RandomState(42)
    idx = rng.choice(len(br["y_test"]), min(500, len(br["y_test"])), replace=False)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=br["y_test"][idx], y=br["y_pred"][idx], mode="markers",
        marker=dict(color="#e63946", opacity=0.5, size=6), name="Predictions"))
    fig.add_trace(go.Scatter(
        x=[1, 5], y=[1, 5], mode="lines",
        line=dict(color="#2a9d8f", dash="dash", width=2), name="Ideal"))
    fig.update_layout(template="plotly_white", height=450,
                      xaxis_title="Actual Rating", yaxis_title="Predicted Rating")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        f'<div class="insight-box"><strong>Conclusion:</strong> The <b>{best_name}</b> '
        f'model achieves the best R² of <b>{results[best_name]["r2"]:.4f}</b>, making it '
        f'the chosen model for rating prediction.</div>',
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE 4 — Predict Rating
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🎯 Predict Rating":
    st.markdown(
        '<div class="main-header"><h1>🎯 Predict Restaurant Rating</h1>'
        '<p>Use the best trained model to predict a restaurant\'s rating</p></div>',
        unsafe_allow_html=True,
    )

    with st.spinner("Loading models …"):
        results = train_all_models(df_model)
    best_name = max(results, key=lambda k: results[k]["r2"])
    best_model = results[best_name]["model"]

    st.markdown(
        f'<div class="insight-box">Using <b>{best_name}</b> '
        f'(R² = {results[best_name]["r2"]:.4f}) for predictions.</div>',
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        online_order = st.selectbox("🛒 Online Order Available?", ["Yes", "No"])
        book_table = st.selectbox("🪑 Table Booking Available?", ["Yes", "No"])
        votes = st.number_input("👍 Number of Votes", 0, 20000, 100, 10)
        cost = st.number_input("💰 Approx Cost for Two (₹)", 40, 6000, 500, 50)

    with c2:
        locations = sorted(df_display["location"].unique())
        location = st.selectbox("📍 Location", locations)
        rest_types = sorted(df_display["rest_type"].unique())
        rest_type = st.selectbox("🍴 Restaurant Type", rest_types)
        cuisines_list = sorted(df_display["cuisines"].unique())
        cuisine = st.selectbox("🥘 Cuisine", cuisines_list)
        menu_items_list = sorted(df_display["menu_item"].unique())
        menu_item = st.selectbox("📋 Menu Item", menu_items_list)

    if st.button("🔮 Predict Rating", use_container_width=True, type="primary"):
        # Encode using saved LabelEncoders
        def safe_encode(le, val):
            try:
                return le.transform([str(val)])[0]
            except ValueError:
                return 0

        row = pd.DataFrame({
            "online_order": [safe_encode(le_dict["online_order"], online_order)],
            "book_table": [safe_encode(le_dict["book_table"], book_table)],
            "votes": [votes],
            "location": [safe_encode(le_dict["location"], location)],
            "rest_type": [safe_encode(le_dict["rest_type"], rest_type)],
            "cuisines": [safe_encode(le_dict["cuisines"], cuisine)],
            "cost": [cost],
            "menu_item": [safe_encode(le_dict["menu_item"], menu_item)],
        })

        pred = float(np.clip(best_model.predict(row)[0], 1.0, 5.0))
        stars = "⭐" * int(round(pred))
        clr = "#2a9d8f" if pred >= 3.5 else "#e9c46a" if pred >= 2.5 else "#e63946"

        st.markdown(
            f'<div style="text-align:center;padding:2rem;'
            f'background:linear-gradient(135deg,#f8f9fa,#e9ecef);'
            f'border-radius:16px;margin-top:1rem;box-shadow:0 4px 20px rgba(0,0,0,.08);">'
            f'<p style="font-size:1.1rem;color:#6c757d;margin:0;">Predicted Rating</p>'
            f'<h1 style="font-size:4rem;color:{clr};margin:.3rem 0;">{pred:.1f}</h1>'
            f'<p style="font-size:2rem;margin:0;">{stars}</p>'
            f'<p style="font-size:.9rem;color:#adb5bd;margin-top:.5rem;">out of 5.0</p>'
            f'</div>',
            unsafe_allow_html=True,
        )
