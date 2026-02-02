import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.linear_model import LinearRegression

# --------------------------------------------------------------
# PAGE SETTINGS
# --------------------------------------------------------------
st.set_page_config(page_title="Climate Trend Analysis", page_icon="🌦️", layout="wide")

# --------------------------------------------------------------
# THEME SWITCH (Light / Dark)
# --------------------------------------------------------------
theme = st.sidebar.selectbox("Theme Mode", ["Light Mode", "Dark Mode"])

if theme == "Light Mode":
    bg_color = "#f5f7fa"
    card_bg = "rgba(255, 255, 255, 0.65)"
    text_color = "#1e1e1e"
else:
    bg_color = "#121212"
    card_bg = "rgba(25, 25, 25, 0.75)"
    text_color = "#e5e5e5"

# --------------------------------------------------------------
# PROFESSIONAL UI CSS
# --------------------------------------------------------------
professional_css = f"""
    <style>
    .stApp {{
        background: {bg_color};
    }}
    h1, h2, h3, h4, h5, h6, p, label, span {{
        color: {text_color} !important;
    }}
    div[data-testid="metric-container"] {{
        background: {card_bg};
        padding: 15px;
        border-radius: 12px;
        box-shadow: 0 4px 16px rgba(0,0,0,0.08);
        backdrop-filter: blur(6px);
    }}
    section[data-testid="stSidebar"] {{
        background-color: {card_bg};
        backdrop-filter: blur(10px);
        padding: 10px;
    }}
    .stSelectbox, .stTextInput, .stNumberInput {{
        background-color: rgba(255,255,255,0.15);
    }}
    .stPlotlyChart {{
        padding: 12px;
        border-radius: 12px;
        background: {card_bg};
        backdrop-filter: blur(6px);
    }}
    </style>
"""
st.markdown(professional_css, unsafe_allow_html=True)

# --------------------------------------------------------------
# CUSTOM INSIGHT BOX FUNCTION
# --------------------------------------------------------------
def insight_box(content, mode):
    if mode == "Light Mode":
        bg = "rgba(240, 240, 240, 0.95)"
        text = "#000000"
        border = "#bfbfbf"
    else:
        bg = "rgba(30, 30, 30, 0.95)"
        text = "#ffffff"
        border = "#444444"

    box_html = f"""
    <div style="
        background: {bg};
        color: {text};
        padding: 15px;
        border-left: 6px solid {border};
        border-radius: 8px;
        font-size: 16px;
        margin-top: 10px;">
        {content}
    </div>
    """
    st.markdown(box_html, unsafe_allow_html=True)

# --------------------------------------------------------------
# LOAD DATASET
# --------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("India_MultiState_MultiDistrict_ClimateDataset.csv")
    df.columns = df.columns.str.lower().str.strip()
    return df

df = load_data()

# --------------------------------------------------------------
# CHECK REQUIRED COLUMNS
# --------------------------------------------------------------
required_cols = [
    "state","district","year",
    "jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec",
    "jan_feb","mar_may","jun_sep","oct_dec","annual"
]

missing = [c for c in required_cols if c not in df.columns]
if missing:
    st.error(f"❌ Missing columns: {missing}")
    st.stop()

# --------------------------------------------------------------
# SIDEBAR MENU
# --------------------------------------------------------------
menu = st.sidebar.radio("Navigation", [
    "Home",
    "State & District Analysis",
    "Trend & Prediction",
    "Seasonal Analysis",
    "About"
])

states = sorted(df["state"].unique())
years = sorted(df["year"].unique())
months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
month_cols = [m.lower() for m in months]

# --------------------------------------------------------------
# HOME PAGE
# --------------------------------------------------------------
if menu == "Home":

    st.title("🌦️ Temperature & Rainfall Trends Across Indian States")

    c1, c2, c3 = st.columns(3)
    c1.metric("Total States", len(states))
    c2.metric("Total Districts", df["district"].nunique())
    c3.metric("Years Covered", f"{years[0]} – {years[-1]}")

    avg_state = df.groupby("state")["annual"].mean().reset_index()

    st.subheader("📊 State-wise Annual Climate Value")
    fig_hbar = px.bar(avg_state, x="annual", y="state",
                      orientation="h", color="annual",
                      color_continuous_scale="Blues")
    st.plotly_chart(fig_hbar, use_container_width=True)

    #st.subheader("🌐 Radar Comparison of States")
   ## fig_radar = px.line_polar(avg_state, r="annual", theta="state", line_close=True)
   # fig_radar.update_traces(fill="toself")
   # st.plotly_chart(fig_radar, use_container_width=True)

    st.subheader("🔥 Heatmap — Annual Climate Values")
    fig_heat = px.imshow([avg_state["annual"]],
                         x=avg_state["state"],
                         color_continuous_scale="Turbo")
    st.plotly_chart(fig_heat, use_container_width=True)

# --------------------------------------------------------------
# STATE & DISTRICT ANALYSIS
# --------------------------------------------------------------
elif menu == "State & District Analysis":

    st.title("📊 Monthly Climate Analysis")

    state = st.selectbox("Select State", states)
    districts = sorted(df[df["state"] == state]["district"].unique())
    district = st.selectbox("Select District", districts)
    year = st.selectbox("Select Year", years)

    row = df[(df["state"] == state) & 
             (df["district"] == district) & 
             (df["year"] == year)]

    if not row.empty:
        row = row.iloc[0]
        values = row[month_cols].values

        st.subheader(f"Monthly Climate Pattern — {district}, {state}")
        fig_month = px.line(pd.DataFrame({"Month": months, "Value": values}),
                            x="Month", y="Value", markers=True)
        st.plotly_chart(fig_month, use_container_width=True)

        st.subheader("Monthly Heatmap")
        fig_heatmap = px.imshow([values], x=months, y=[district],
                                color_continuous_scale="Plasma")
        st.plotly_chart(fig_heatmap, use_container_width=True)

        st.subheader("Insights")
        insight_box(f"""
        <b>Highest Month:</b> {months[np.argmax(values)]}<br>
        <b>Lowest Month:</b> {months[np.argmin(values)]}<br>
        <b>Annual Average:</b> {row['annual']:.2f}
        """, theme)

# --------------------------------------------------------------
# TREND & PREDICTION (WITH INSIGHT BOX)
# --------------------------------------------------------------
elif menu == "Trend & Prediction":

    st.title("📈 Annual Trend & Prediction")

    state = st.selectbox("State", states)
    districts = sorted(df[df["state"] == state]["district"].unique())
    district = st.selectbox("District", districts)

    trend = df[(df["state"] == state) & 
               (df["district"] == district)].sort_values("year")

    st.subheader("Annual Trend")
    fig_trend = px.line(trend, x="year", y="annual", markers=True)
    st.plotly_chart(fig_trend, use_container_width=True)

    # --- Linear Regression Model ---
    model = LinearRegression()
    model.fit(trend[["year"]], trend["annual"])

    next_year = trend["year"].max() + 1
    prediction = model.predict([[next_year]])[0]

    # --- INSIGHT BOX FOR PREDICTION ---
    insight_box(f"""
    <b>Predicted Annual Climate Value for {next_year}:</b> {prediction:.2f}<br><br>
    <b>State:</b> {state}<br>
    <b>District:</b> {district}<br>
    """, theme)

    # --- PREDICTION PLOT ---
    pred_df = trend.copy()
    pred_df.loc[len(pred_df)] = [
        state, district, next_year
    ] + [None]*12 + [None]*4 + [prediction]

    fig_pred = px.line(pred_df, x="year", y="annual", markers=True)
    st.plotly_chart(fig_pred, use_container_width=True)

# --------------------------------------------------------------
# SEASONAL ANALYSIS
# --------------------------------------------------------------
elif menu == "Seasonal Analysis":

    st.title("🌦️ Seasonal Climate Analysis")

    state = st.selectbox("Select State", states)
    districts = sorted(df[df["state"] == state]["district"].unique())
    district = st.selectbox("Select District", districts)
    year = st.selectbox("Select Year", years)

    row = df[(df["state"] == state) &
             (df["district"] == district) &
             (df["year"] == year)].iloc[0]

    season_df = pd.DataFrame({
        "Season": ["Winter (Jan-Feb)", "Pre-Monsoon (Mar-May)", 
                   "Monsoon (Jun-Sep)", "Post-Monsoon (Oct-Dec)"],
        "Value": [row["jan_feb"], row["mar_may"],
                  row["jun_sep"], row["oct_dec"]]
    })

    fig_season = px.bar(season_df, x="Season", y="Value",
                        color="Season", text="Value")
    st.plotly_chart(fig_season, use_container_width=True)

# --------------------------------------------------------------
# ABOUT PAGE
# --------------------------------------------------------------
else:
    st.title("ℹ️ About This Project")
    st.write("""
This project visualizes *multi-state, multi-district climate trends*  
for 11 years (2015–2025).

### ✔ Features  
- State → District → Year Monthly Analysis  
- Heatmaps  
- Annual Trends  
- Seasonal Patterns  
- Machine Learning Prediction  
- Radar + Heatmap + Horizontal Bar Charts  
""")
