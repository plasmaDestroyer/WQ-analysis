from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestRegressor

# --- Configuration & Constants ---
st.set_page_config(page_title="WQI Predictor", page_icon="💧", layout="centered")

APP_AUTHOR = "Satyx Singh"

FEATURE_COLS = ["Temp", "DO", "pH", "Conductivity", "BOD", "Nitrate"]
FEATURE_LABELS = {
    "Temp": "Temperature (°C)",
    "DO": "Dissolved Oxygen (mg/L)",
    "pH": "pH Level",
    "Conductivity": "Conductivity (µmhos/cm)",
    "BOD": "BOD (mg/L)",
    "Nitrate": "Nitrate (mg/L)",
}
TOOLTIPS = {
    "Temp": "Water temperature. Higher temperatures generally reduce dissolved oxygen levels.",
    "DO": "Dissolved Oxygen. High levels are critical for the survival of aquatic life.",
    "pH": "Measure of acidity/alkalinity. A range of 6.5 to 8.5 is generally optimal for rivers.",
    "Conductivity": "Indicates the amount of dissolved salts and inorganic materials in the water.",
    "BOD": "Biochemical Oxygen Demand. High BOD indicates organic pollution and poor water quality.",
    "Nitrate": "Nutrient level. Excess nitrates from runoff can lead to harmful algal blooms.",
}
STATE_CENTROIDS = {
    "ANDHRA PRADESH": (15.9129, 79.7400), "ARUNACHAL PRADESH": (28.2180, 94.7278),
    "ASSAM": (26.2006, 92.9376), "BIHAR": (25.0961, 85.3131),
    "CHANDIGARH": (30.7333, 76.7794), "CHHATTISGARH": (21.2787, 81.8661),
    "DAMAN & DIU": (20.4283, 72.8397), "DELHI": (28.7041, 77.1025),
    "GOA": (15.2993, 74.1240), "GUJARAT": (22.2587, 71.1924),
    "HARYANA": (29.0588, 76.0856), "HIMACHAL PRADESH": (31.1048, 77.1734),
    "JAMMU & KASHMIR": (33.7782, 76.5762), "JHARKHAND": (23.6102, 85.2799),
    "KARNATAKA": (15.3173, 75.7139), "KERALA": (10.8505, 76.2711),
    "MADHYA PRADESH": (22.9734, 78.6569), "MAHARASHTRA": (19.7515, 75.7139),
    "MANIPUR": (24.6637, 93.9063), "MEGHALAYA": (25.4670, 91.3662),
    "MIZORAM": (23.1645, 92.9376), "NAGALAND": (26.1584, 94.5624),
    "ODISHA": (20.9517, 85.0985), "PUDUCHERRY": (11.9416, 79.8083),
    "PUNJAB": (31.1471, 75.3412), "RAJASTHAN": (27.0238, 74.2179),
    "SIKKIM": (27.5330, 88.5122), "TAMIL NADU": (11.1271, 78.6569),
    "TELANGANA": (18.1124, 79.0193), "TRIPURA": (23.9408, 91.9882),
    "UTTAR PRADESH": (26.8467, 80.9462), "UTTARAKHAND": (30.0668, 79.0193),
    "WEST BENGAL": (22.9868, 87.8550),
}

# --- Core Logic ---
WQI_BANDS = [
    (25, "Excellent", "excellent"),
    (50, "Good", "good"),
    (75, "Poor", "poor"),
    (100, "Very Poor", "very_poor"),
    (float("inf"), "Unsuitable", "unsuitable"),
]

THEMES = {
    "Light": {
        "bg": "#f6f6f1",
        "surface": "#ffffff",
        "text": "#111111",
        "muted": "#3f3f3f",
        "border": "#111111",
        "shadow": "#111111",
        "accent": "#ffdd00",
        "card_bg": "#f0efe8",
        "band_colors": {
            "excellent": "#39d353",
            "good": "#7ee787",
            "poor": "#ffd33d",
            "very_poor": "#ff9f1c",
            "unsuitable": "#ff4d4f",
        },
        "status_colors": {
            "healthy": "#39d353",
            "watch": "#ffd33d",
            "caution": "#ff9f1c",
            "danger": "#ff4d4f",
        },
        "map_land": "#ece9dc",
    },
    "Dark": {
        "bg": "#111111",
        "surface": "#1a1a1a",
        "text": "#f5f5f5",
        "muted": "#bfbfbf",
        "border": "#f5f5f5",
        "shadow": "#050505",
        "accent": "#00e5ff",
        "card_bg": "#1f1f1f",
        "band_colors": {
            "excellent": "#2ea043",
            "good": "#56d364",
            "poor": "#f2cc60",
            "very_poor": "#ff8b3d",
            "unsuitable": "#ff5c5c",
        },
        "status_colors": {
            "healthy": "#2ea043",
            "watch": "#f2cc60",
            "caution": "#ff8b3d",
            "danger": "#ff5c5c",
        },
        "map_land": "#2a2a2a",
    },
}

PARAM_HEALTH_BANDS = {
    "pH": [(6.5, 8.5, "healthy"), (6.0, 9.0, "watch"), (5.5, 9.5, "caution")],
    "Temp": [(18.0, 30.0, "healthy"), (10.0, 34.0, "watch"), (5.0, 38.0, "caution")],
    "DO": [(6.0, 14.0, "healthy"), (4.0, 16.0, "watch"), (2.0, 20.0, "caution")],
    "Conductivity": [(50.0, 700.0, "healthy"), (0.0, 1200.0, "watch"), (0.0, 2000.0, "caution")],
    "BOD": [(0.0, 3.0, "healthy"), (0.0, 5.0, "watch"), (0.0, 8.0, "caution")],
    "Nitrate": [(0.0, 10.0, "healthy"), (0.0, 20.0, "watch"), (0.0, 45.0, "caution")],
}

INPUT_LIMITS = {
    "pH": {"min": 0.0, "max": 14.0, "step": 0.1},
    "Temp_C": {"min": 0.0, "max": 45.0, "step": 0.1},
    "Temp_F": {"min": 32.0, "max": 113.0, "step": 0.1},
    "DO": {"min": 0.0, "max": 20.0, "step": 0.1},
    "Conductivity_uS": {"min": 0.0, "max": 5000.0, "step": 1.0},
    "Conductivity_mS": {"min": 0.0, "max": 5.0, "step": 0.01},
    "BOD": {"min": 0.0, "max": 30.0, "step": 0.1},
    "Nitrate": {"min": 0.0, "max": 50.0, "step": 0.1},
}


def classify_wqi(value):
    for threshold, label, key in WQI_BANDS:
        if value <= threshold:
            return label, key
    return "Unsuitable", "unsuitable"


def classify_parameter(feature_name, value):
    for min_val, max_val, level in PARAM_HEALTH_BANDS[feature_name]:
        if min_val <= value <= max_val:
            return level
    return "danger"


def render_key_drivers_table(importance_df):
    rows = "".join(
        f"<tr><td>{row['Feature']}</td><td>{row['Contribution (%)']:.1f}%</td></tr>"
        for _, row in importance_df.iterrows()
    )
    return f"""
    <div class="drivers-table-wrap">
        <table class="drivers-table">
            <thead>
                <tr><th>Parameter</th><th>Contribution</th></tr>
            </thead>
            <tbody>
                {rows}
            </tbody>
        </table>
    </div>
    """


def slider_with_edit(label, value, limits, key_prefix, help_text=None):
    col_slider, col_edit = st.columns([3, 1])
    current_value = col_slider.slider(
        label,
        min_value=float(limits["min"]),
        max_value=float(limits["max"]),
        value=float(value),
        step=float(limits["step"]),
        help=help_text,
        key=f"{key_prefix}_slider",
    )
    typed_value = col_edit.text_input(
        "Value",
        value=f"{current_value:.2f}",
        key=f"{key_prefix}_value",
        label_visibility="collapsed",
    )
    try:
        parsed = float(typed_value)
        parsed = min(max(parsed, float(limits["min"])), float(limits["max"]))
        return parsed
    except (TypeError, ValueError):
        return float(current_value)


def slider_with_edit_and_unit(
    label,
    value,
    limits,
    key_prefix,
    unit_options,
    unit_key,
    help_text=None,
):
    col_slider, col_edit, col_unit = st.columns([2.9, 1.15, 1.35])
    current_value = col_slider.slider(
        label,
        min_value=float(limits["min"]),
        max_value=float(limits["max"]),
        value=float(value),
        step=float(limits["step"]),
        help=help_text,
        key=f"{key_prefix}_slider",
    )
    typed_value = col_edit.text_input(
        "Value",
        value=f"{current_value:.2f}",
        key=f"{key_prefix}_value",
        label_visibility="collapsed",
    )
    unit = col_unit.selectbox("Unit", unit_options, key=unit_key, label_visibility="collapsed")
    try:
        parsed = float(typed_value)
        parsed = min(max(parsed, float(limits["min"])), float(limits["max"]))
    except (TypeError, ValueError):
        parsed = float(current_value)
    return parsed, unit

@st.cache_data
def load_data():
    path = Path("clean_data.csv")
    if not path.exists():
        raise FileNotFoundError("clean_data.csv not found. Run the notebook first.")
    return pd.read_csv(path)

@st.cache_resource
def train_model(data):
    model = RandomForestRegressor(
        n_estimators=400,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(data[FEATURE_COLS], data["WQI"])
    return model

@st.cache_data
def build_state_map_data(data):
    state_avg = data.dropna(subset=["State"]).groupby("State", as_index=False)["WQI"].mean()
    state_avg[["lat", "lon"]] = state_avg["State"].map(STATE_CENTROIDS).apply(pd.Series)
    return state_avg.dropna(subset=["lat", "lon"]).sort_values("WQI", ascending=False)


# --- Brutalist Custom Styling ---
if "theme_mode" not in st.session_state:
    st.session_state["theme_mode"] = "Light"

st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)

hdr_left, hdr_right = st.columns([5, 1])
with hdr_right:
    dark_mode = st.toggle(
        "Dark mode",
        value=st.session_state["theme_mode"] == "Dark",
        help="Toggle between high-contrast light and dark neo-brutalist themes.",
    )
    st.session_state["theme_mode"] = "Dark" if dark_mode else "Light"

theme = THEMES[st.session_state["theme_mode"]]

st.markdown("""
<style>
    :root {
        --bg: %(bg)s;
        --surface: %(surface)s;
        --text: %(text)s;
        --muted: %(muted)s;
        --border: %(border)s;
        --shadow: %(shadow)s;
        --accent: %(accent)s;
        --card-bg: %(card_bg)s;
    }

    html, body {
        background: var(--bg) !important;
    }

    .stApp, [data-testid="stAppViewContainer"], section.main,
    [data-testid="stHeader"], [data-testid="stDecoration"],
    [data-testid="stToolbar"], [data-testid="stToolbarActions"] {
        background: var(--bg) !important;
        background-color: var(--bg) !important;
    }

    [data-testid="stDecoration"] {
        background-image: none !important;
    }

    [data-testid="stAppViewContainer"] > .main .block-container {
        padding-top: 2rem;
    }

    /* Global clean up */
    .block-container {
        padding-top: 2.6rem;
        padding-bottom: 2rem;
        max-width: 950px;
    }
    [data-testid="column"] {
        overflow: visible !important;
    }
    
    /* Typography overrides: Brutalist */
    h1, h2, h3, p, div, label {
        font-family: 'Courier New', Courier, monospace !important;
        color: var(--text) !important;
    }
    
    /* Header: one giant brutalist box */
    .header-container {
        text-align: center;
        margin-top: 0.9rem;
        margin-bottom: 2.25rem;
        border: 4px solid var(--border);
        padding: 1.2rem 1rem;
        background-color: var(--surface);
        box-shadow: 8px 8px 0px var(--shadow);
    }
    .header-container h1 {
        font-weight: 900;
        font-size: clamp(2rem, 4.8vw, 3rem);
        margin: 0 0 0.35rem 0;
        text-transform: uppercase;
        letter-spacing: -0.05em;
    }
    .header-container .header-sub {
        margin: 0;
        font-size: 1rem;
        font-weight: 700;
        color: var(--muted) !important;
    }
    .header-container .author-name {
        color: var(--text) !important;
        font-weight: 900;
        border-bottom: 3px solid var(--accent);
        padding-bottom: 1px;
    }

    /* Prediction Card */
    .prediction-card {
        padding: 2.5rem 2rem;
        border: 4px solid var(--border);
        text-align: center;
        color: var(--text);
        margin-bottom: 2rem;
        box-shadow: 8px 8px 0px var(--shadow);
        transition: transform 0.1s ease, box-shadow 0.1s ease;
    }
    .prediction-card:hover {
        transform: translate(-2px, -2px);
        box-shadow: 10px 10px 0px var(--shadow);
    }
    .prediction-card:active {
        transform: translate(4px, 4px);
        box-shadow: 4px 4px 0px var(--shadow);
    }
    .prediction-value {
        font-size: 5rem;
        font-weight: 900;
        line-height: 1;
        margin-bottom: 0.5rem;
    }
    .prediction-label {
        font-size: 1.5rem;
        font-weight: 900;
        text-transform: uppercase;
        border: 4px solid var(--border);
        display: inline-block;
        padding: 0.25rem 1rem;
        margin-bottom: 0.5rem;
        background-color: var(--surface);
    }
    .prediction-subtitle {
        font-size: 0.9rem;
        font-weight: bold;
        margin-top: 0.5rem;
        color: var(--muted);
    }
    
    /* Divider */
    hr {
        margin-top: 3rem;
        margin-bottom: 3rem;
        border: none;
        border-top: 4px solid var(--border);
    }
    
    /* Section tags: full brutalist stroke */
    .section-title {
        font-size: 1.25rem;
        font-weight: 900;
        text-transform: uppercase;
        color: var(--text) !important;
        margin-bottom: 1.5rem;
        border: 4px solid var(--border);
        padding: 0.35rem 0.75rem;
        display: inline-block;
        background-color: var(--accent);
        box-shadow: 4px 4px 0px var(--shadow);
    }

    /* Selectboxes / dropdowns (unit pickers) */
    div[data-baseweb="select"] > div {
        position: relative;
        background-color: var(--surface) !important;
        border: 3px solid var(--border) !important;
        border-radius: 0 !important;
        color: var(--text) !important;
        box-shadow: 3px 3px 0 var(--shadow) !important;
    }
    div[data-testid="stSelectbox"] {
        margin-top: 0.58rem !important;
    }
    div[data-baseweb="select"] span {
        color: var(--text) !important;
    }
    div[data-baseweb="select"] svg {
        display: block !important;
        color: var(--text) !important;
        fill: var(--text) !important;
        opacity: 1 !important;
        width: 16px !important;
        height: 16px !important;
    }
    div[data-baseweb="select"] [aria-hidden="true"] {
        opacity: 1 !important;
    }
    div[data-baseweb="select"] * {
        white-space: nowrap !important;
    }
    ul[role="listbox"], div[data-baseweb="popover"] {
        background-color: var(--surface) !important;
        border: 3px solid var(--border) !important;
        border-radius: 0 !important;
        color: var(--text) !important;
    }
    div[data-baseweb="popover"] > div,
    div[data-baseweb="popover"] > div > div,
    div[data-baseweb="popover"] [role="listbox"] {
        background-color: var(--surface) !important;
        border-radius: 0 !important;
    }
    li[role="option"] {
        color: var(--text) !important;
        font-family: 'Courier New', Courier, monospace !important;
        background: var(--surface) !important;
        border-radius: 0 !important;
        margin: 0 !important;
    }
    li[role="option"] > div,
    li[role="option"] > div > div,
    li[role="option"] span {
        background: transparent !important;
        border-radius: 0 !important;
    }
    li[role="option"]:hover {
        background-color: var(--accent) !important;
    }
    li[role="option"]:hover > div,
    li[role="option"]:hover > div > div,
    li[role="option"]:hover span {
        background: transparent !important;
        border-radius: 0 !important;
    }
    li[role="option"][aria-selected="true"] {
        background: var(--card-bg) !important;
    }

    /* Slider + editable text input alignment */
    [data-testid="stSlider"] {
        padding-right: 0.4rem;
    }
    div[data-testid="stTextInput"] input {
        background: transparent !important;
        color: var(--text) !important;
        border: 1px solid rgba(120, 120, 120, 0.45) !important;
        border-radius: 0 !important;
        box-shadow: none !important;
        font-family: 'Courier New', Courier, monospace !important;
        font-weight: 700 !important;
        text-align: center;
        padding: 0.35rem 0.4rem !important;
    }
    div[data-testid="stTextInput"] {
        margin-top: 0.58rem !important;
    }
    div[data-testid="stTextInput"] > div {
        background: transparent !important;
        border-radius: 0 !important;
    }
    div[data-testid="stTextInput"] * {
        border-radius: 0 !important;
    }
    div[data-testid="stTextInput"] [data-baseweb="base-input"],
    div[data-testid="stTextInput"] [data-baseweb="input"],
    div[data-testid="stTextInput"] [data-baseweb="input"] > div,
    div[data-testid="stTextInput"] [data-baseweb="input"] > div > div {
        background: var(--bg) !important;
        background-color: var(--bg) !important;
        box-shadow: none !important;
        border-radius: 0 !important;
    }
    div[data-testid="stTextInput"] input:-webkit-autofill,
    div[data-testid="stTextInput"] input:-webkit-autofill:hover,
    div[data-testid="stTextInput"] input:-webkit-autofill:focus {
        -webkit-text-fill-color: var(--text) !important;
        -webkit-box-shadow: 0 0 0px 1000px var(--bg) inset !important;
        transition: background-color 5000s ease-in-out 0s;
    }
    div[data-testid="stTextInput"] input:focus {
        outline: none !important;
        border-color: var(--border) !important;
    }
    [data-testid="stSlider"] [role="slider"] {
        border: 2px solid var(--border) !important;
    }
    [data-testid="stSlider"] > div > div {
        color: var(--text) !important;
    }

    /* Make toggle switch clearly visible */
    div[data-testid="stToggle"] {
        margin-top: 0.9rem;
    }
    div[data-testid="stToggle"] label[data-baseweb="checkbox"] > div:nth-child(2) {
        background: var(--surface) !important;
        border: 2px solid var(--border) !important;
        border-radius: 0 !important;
    }
    div[data-testid="stToggle"] label[data-baseweb="checkbox"] > div:nth-child(2) > div {
        background: var(--accent) !important;
        border-radius: 0 !important;
    }

    .status-badge {
        display: inline-block;
        margin: 0.35rem 0 1rem 0;
        padding: 0.18rem 0.55rem;
        border: 2px solid var(--border);
        font-size: 0.78rem;
        font-weight: 900;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        box-shadow: 2px 2px 0px var(--shadow);
    }

    /* Number inputs to match brutalist theme */
    div[data-testid="stNumberInput"] input {
        background-color: var(--surface) !important;
        color: var(--text) !important;
        border: 3px solid var(--border) !important;
        border-radius: 0 !important;
        box-shadow: 3px 3px 0 var(--shadow) !important;
        font-family: 'Courier New', Courier, monospace !important;
        font-weight: 700 !important;
    }
    div[data-testid="stNumberInput"] button {
        border-radius: 0 !important;
    }

    .wqi-legend {
        border: 4px solid var(--border);
        box-shadow: 6px 6px 0px var(--shadow);
        background-color: var(--surface);
        padding: 0.8rem;
        margin-bottom: 1rem;
    }

    .legend-row {
        display: flex;
        gap: 0.45rem;
        align-items: center;
        margin: 0.2rem 0;
    }

    .legend-dot {
        width: 18px;
        height: 18px;
        border: 2px solid var(--border);
    }

    .drivers-table-wrap {
        border: 4px solid var(--border);
        background: var(--surface);
        box-shadow: 6px 6px 0 var(--shadow);
        overflow: hidden;
    }
    .drivers-table {
        width: 100%%;
        border-collapse: collapse;
        font-family: 'Courier New', Courier, monospace;
    }
    .drivers-table thead th {
        background: var(--accent);
        color: #111111;
        text-transform: uppercase;
        font-weight: 900;
        letter-spacing: 0.04em;
        padding: 0.6rem 0.7rem;
        border-bottom: 4px solid var(--border);
    }
    .drivers-table tbody td {
        padding: 0.5rem 0.7rem;
        border-top: 2px solid var(--border);
        font-weight: 700;
    }
    .drivers-table tbody tr td:first-child {
        border-right: 2px solid var(--border);
    }
    .drivers-table tbody tr:hover td {
        background: var(--card-bg);
    }
</style>
""" % {
    "bg": theme["bg"],
    "surface": theme["surface"],
    "text": theme["text"],
    "muted": theme["muted"],
    "border": theme["border"],
    "shadow": theme["shadow"],
    "accent": theme["accent"],
    "card_bg": theme["card_bg"],
}, unsafe_allow_html=True)

# --- App Layout ---

with hdr_left:
    st.markdown(
        f"""
    <div class="header-container">
      <h1>WATER QUALITY SYS</h1>
      <p class="header-sub">REAL-TIME WQI ESTIMATION · <span class="author-name">{APP_AUTHOR}</span></p>
    </div>
    """,
        unsafe_allow_html=True,
    )

# Load data
try:
    with st.spinner("Loading data..."):
        df = load_data()
        model = train_model(df)
        map_df = build_state_map_data(df)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.info("💡 Please ensure `clean_data.csv` is present in the directory.")
    st.stop()

# Initialize inputs dictionary
inputs = {}

# Main Layout: Form and Results side by side
col1, col_gap, col2 = st.columns([1.1, 0.1, 0.9])

with col1:
    st.markdown("<div class='section-title'>INPUT PARAMETERS</div>", unsafe_allow_html=True)

    status_colors = theme["status_colors"]

    def render_status(feature_name):
        level = classify_parameter(feature_name, inputs[feature_name])
        label = {
            "healthy": "Healthy",
            "watch": "Watch",
            "caution": "Caution",
            "danger": "Danger",
        }[level]
        color = status_colors[level]
        st.markdown(
            f"<span class='status-badge' style='background:{color}; color:#111;'>{label}</span>",
            unsafe_allow_html=True,
        )
    
    # pH (slider + editable typed value)
    inputs["pH"] = slider_with_edit(
        "pH Level",
        float(df["pH"].median()),
        INPUT_LIMITS["pH"],
        "ph",
        TOOLTIPS["pH"],
    )
    render_status("pH")
    
    st.markdown("<br/>", unsafe_allow_html=True)
    
    # Temperature (aligned slider + value + dropdown)
    default_temp_unit = st.session_state.get("temp_unit", "°C")
    temp_limits = INPUT_LIMITS["Temp_C"] if default_temp_unit == "°C" else INPUT_LIMITS["Temp_F"]
    temp_default_value = (
        float(df["Temp"].median()) if default_temp_unit == "°C"
        else float(df["Temp"].median()) * 9 / 5 + 32
    )
    temp_val, temp_unit = slider_with_edit_and_unit(
        "Temperature",
        temp_default_value,
        temp_limits,
        "temp",
        ["°C", "°F"],
        "temp_unit",
        TOOLTIPS["Temp"],
    )
    if temp_unit == "°C":
        inputs["Temp"] = temp_val
    else:
        inputs["Temp"] = (temp_val - 32) * 5 / 9
    render_status("Temp")

    # DO (aligned slider + value + dropdown)
    do_val, _do_unit = slider_with_edit_and_unit(
        "Dissolved Oxygen",
        float(df["DO"].median()),
        INPUT_LIMITS["DO"],
        "do",
        ["mg/L", "ppm"],
        "do_unit",
        TOOLTIPS["DO"],
    )
    inputs["DO"] = do_val  # 1 mg/L = 1 ppm
    render_status("DO")
    
    # Conductivity (aligned slider + value + dropdown)
    default_cond_unit = st.session_state.get("cond_unit", "µS/cm")
    cond_limits = INPUT_LIMITS["Conductivity_uS"] if default_cond_unit == "µS/cm" else INPUT_LIMITS["Conductivity_mS"]
    cond_default_value = (
        float(df["Conductivity"].median()) if default_cond_unit == "µS/cm"
        else float(df["Conductivity"].median()) / 1000.0
    )
    cond_val, cond_unit = slider_with_edit_and_unit(
        "Conductivity",
        cond_default_value,
        cond_limits,
        "cond",
        ["µS/cm", "mS/cm"],
        "cond_unit",
        TOOLTIPS["Conductivity"],
    )
    if cond_unit == "µS/cm":
        inputs["Conductivity"] = cond_val
    else:
        inputs["Conductivity"] = cond_val * 1000.0
    render_status("Conductivity")

    # BOD (aligned slider + value + dropdown)
    bod_val, _bod_unit = slider_with_edit_and_unit(
        "BOD",
        float(df["BOD"].median()),
        INPUT_LIMITS["BOD"],
        "bod",
        ["mg/L", "ppm"],
        "bod_unit",
        TOOLTIPS["BOD"],
    )
    inputs["BOD"] = bod_val
    render_status("BOD")
    
    # Nitrate (aligned slider + value + dropdown)
    nit_val, _nit_unit = slider_with_edit_and_unit(
        "Nitrate",
        float(df["Nitrate"].median()),
        INPUT_LIMITS["Nitrate"],
        "nitrate",
        ["mg/L", "ppm"],
        "nit_unit",
        TOOLTIPS["Nitrate"],
    )
    inputs["Nitrate"] = nit_val
    render_status("Nitrate")

with col2:
    st.markdown("<div class='section-title'>ESTIMATED WQI</div>", unsafe_allow_html=True)
    
    sample = pd.DataFrame([[inputs[col] for col in FEATURE_COLS]], columns=FEATURE_COLS)
    prediction = float(model.predict(sample)[0])
    band, band_key = classify_wqi(prediction)
    color = theme["band_colors"][band_key]

    st.markdown(f"""
    <div class='wqi-legend'>
        <div class='legend-row'><span class='legend-dot' style='background:{theme["band_colors"]["excellent"]};'></span> Excellent / Healthy</div>
        <div class='legend-row'><span class='legend-dot' style='background:{theme["band_colors"]["good"]};'></span> Good / Stable</div>
        <div class='legend-row'><span class='legend-dot' style='background:{theme["band_colors"]["poor"]};'></span> Poor / Watch</div>
        <div class='legend-row'><span class='legend-dot' style='background:{theme["band_colors"]["very_poor"]};'></span> Very Poor / Caution</div>
        <div class='legend-row'><span class='legend-dot' style='background:{theme["band_colors"]["unsuitable"]};'></span> Unsuitable / Dangerous</div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown(f"""
    <div class='prediction-card' style='background-color: {color};'>
        <div class='prediction-value'>{prediction:.1f}</div>
        <div class='prediction-label'>{band}</div>
        <div class='prediction-subtitle'>BASED ON {len(df):,} TRAINING SAMPLES</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Feature Importance (Model explainability)
    st.caption("**KEY DRIVERS IN THIS MODEL**")
    importance_df = pd.DataFrame({
        "Feature": FEATURE_COLS,
        "Importance": model.feature_importances_,
    }).sort_values("Importance", ascending=False)
    importance_df["Contribution (%)"] = (importance_df["Importance"] * 100).round(1)

    with st.expander("What does 'Key Drivers' mean?"):
        st.write(
            "These values show how much each input influences the model prediction. "
            "Higher percentage means that parameter contributes more when estimating WQI."
        )
    st.markdown(
        render_key_drivers_table(
            importance_df[["Feature", "Contribution (%)"]]
        ),
        unsafe_allow_html=True,
    )
    
    # Keeping one representation only (table) for clarity.


st.markdown("<hr>", unsafe_allow_html=True)

# Secondary Section: Map and Data Exploration
st.markdown("<div class='section-title'>REGIONAL AVERAGES</div>", unsafe_allow_html=True)

fig_map = px.scatter_geo(
    map_df,
    lat="lat",
    lon="lon",
    color="WQI",
    size="WQI",
    hover_name="State",
    hover_data={"lat": False, "lon": False, "WQI": ":.2f"},
    scope="asia",
    projection="natural earth",
    color_continuous_scale=[
        theme["band_colors"]["excellent"],
        theme["band_colors"]["good"],
        theme["band_colors"]["poor"],
        theme["band_colors"]["very_poor"],
        theme["band_colors"]["unsuitable"],
    ]
)
fig_map.update_geos(
    center={"lat": 22.5, "lon": 79.0}, 
    lataxis_range=[5, 38], 
    lonaxis_range=[67, 98],
    showcountries=True,
    countrycolor=theme["border"],
    showland=True,
    landcolor=theme["map_land"],
    bgcolor=theme["bg"],
    coastlinecolor=theme["border"]
)
fig_map.update_layout(
    margin={"l": 0, "r": 0, "t": 0, "b": 0}, 
    height=400,
    paper_bgcolor=theme["bg"],
    plot_bgcolor=theme["bg"],
    font=dict(family="Courier New", color=theme["text"]),
    coloraxis_colorbar=dict(
        title="WQI",
        thicknessmode="pixels", thickness=15,
        lenmode="pixels", len=200,
        yanchor="bottom", y=0.1,
        xanchor="right", x=0.95
    )
)
st.plotly_chart(fig_map, width="stretch", config={'displayModeBar': False})

st.caption("AVERAGE WATER QUALITY INDEX ACROSS STATES. LOWER IS BETTER.")