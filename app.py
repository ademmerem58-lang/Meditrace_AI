import os
import warnings
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

MODEL_PATH = "meditrace_risk_model.pkl"
SUMMARY_PATH = "processed_measles_summary.csv"
COMBINED_PATH = "combined_score_measles_data.csv"
ADMIN3_PATH = "eth_admin3_gzt.csv"

# Page Configuration
st.set_page_config(
    page_title="MediTrace AI - Measles Outbreak Decision Support",
    page_icon="🦠",
    layout="wide",
)

# White background + black text additions on top of existing dashboard structure
st.markdown(
    """
    <style>
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stHeader"],
    .main .block-container {
        background-color: #FFFFFF !important;
        color: #000000 !important;
    }

    [data-testid="stSidebar"],
    [data-testid="stSidebar"] > div:first-child {
        background-color: #FFFFFF !important;
        color: #000000 !important;
        border-right: 1px solid #D1D5DB;
    }

    h1, h2, h3, h4, h5, h6,
    p, span, div, label, li,
    .stMarkdown, .stMarkdown p, .stMarkdown span, .stMarkdown li,
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label,
    [data-testid="stCaptionContainer"],
    [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"],
    [data-testid="stMetricDelta"] {
        color: #000000 !important;
    }

    [data-testid="stTextInput"] input {
        background-color: #FFFFFF !important;
        color: #000000 !important;
        border: 1px solid #9CA3AF !important;
        border-radius: 8px !important;
    }
    [data-testid="stTextInput"] input::placeholder {
        color: #4B5563 !important;
        opacity: 1 !important;
    }

    [data-testid="stSelectbox"] > div > div,
    [data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        color: #000000 !important;
        border: 1px solid #9CA3AF !important;
        border-radius: 8px !important;
    }
    [data-baseweb="select"] span,
    [data-baseweb="select"] div,
    [data-baseweb="select"] input {
        color: #000000 !important;
    }

    [data-baseweb="popover"],
    [data-baseweb="menu"],
    [data-baseweb="menu"] ul,
    [data-baseweb="menu"] li,
    ul[role="listbox"],
    li[role="option"] {
        background-color: #FFFFFF !important;
        color: #000000 !important;
    }
    li[role="option"]:hover,
    [data-baseweb="menu"] li:hover {
        background-color: #E5E7EB !important;
        color: #000000 !important;
    }

    [data-testid="stMetric"] {
        background-color: #FFFFFF !important;
        border: 1px solid #D1D5DB !important;
        border-radius: 10px !important;
        padding: 12px 16px !important;
    }

    .main-header {
        font-size: 2.5rem;
        color: #000000 !important;
        font-weight: 700;
        margin-bottom: 0px;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #000000 !important;
        margin-bottom: 20px;
    }
    .status-badge {
        display: inline-block;
        background-color: #ECFDF5 !important;
        color: #000000 !important;
        border: 1px solid #6EE7B7;
        padding: 5px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.85rem;
        margin-bottom: 15px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _read_csv_smart(path: str) -> pd.DataFrame:
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, encoding="latin1", low_memory=False, errors="replace")


def _normalize_master_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize raw/alternate administrative column names into Master_* columns."""
    frame = frame.copy()

    alias_map = {
        "Region": "Master_Region_name",
        "region": "Master_Region_name",
        "ADM1_EN": "Master_Region_name",
        "admin1Name_en": "Master_Region_name",
        "Master_region_name": "Master_Region_name",
        "Region_PCODE": "Master_Region_PCODE",
        "ADM1_PCODE": "Master_Region_PCODE",
        "admin1Pcode": "Master_Region_PCODE",
        "Zone": "Master_zone_name",
        "zone": "Master_zone_name",
        "Sub-city": "Master_zone_name",
        "Subcity": "Master_zone_name",
        "ADM2_EN": "Master_zone_name",
        "admin2Name_en": "Master_zone_name",
        "Master_Zone_name": "Master_zone_name",
        "Zone_PCODE": "Master_zone_PCODE",
        "ADM2_PCODE": "Master_zone_PCODE",
        "admin2Pcode": "Master_zone_PCODE",
        "Wereda": "Master_wereda_name",
        "Woreda": "Master_wereda_name",
        "wereda": "Master_wereda_name",
        "woreda": "Master_wereda_name",
        "ADM3_EN": "Master_wereda_name",
        "admin3Name_en": "Master_wereda_name",
        "Master_Wereda_name": "Master_wereda_name",
        "Wereda_PCODE": "Master_wereda_PCODE",
        "Woreda_PCODE": "Master_wereda_PCODE",
        "ADM3_PCODE": "Master_wereda_PCODE",
        "admin3Pcode": "Master_wereda_PCODE",
    }

    for src, dst in alias_map.items():
        if src in frame.columns and dst not in frame.columns:
            frame[dst] = frame[src]
        elif src in frame.columns and dst in frame.columns:
            src_series = frame[src].fillna("").astype(str).str.strip()
            dst_series = frame[dst].fillna("").astype(str).str.strip()
            empty_vals = {"", "nan", "None", "null", "NA", "N/A"}
            mask = dst_series.isin(empty_vals) & (~src_series.isin(empty_vals))
            frame.loc[mask, dst] = src_series[mask]

    master_cols = [
        "Master_Region_PCODE",
        "Master_Region_name",
        "Master_zone_PCODE",
        "Master_zone_name",
        "Master_wereda_PCODE",
        "Master_wereda_name",
    ]
    for col in master_cols:
        if col in frame.columns:
            frame[col] = frame[col].fillna("").astype(str).str.strip()
            frame.loc[frame[col].isin(["nan", "None", "null", "NA", "N/A"]), col] = ""

    if "Master_Region_name" in frame.columns:
        region_map = {
            "Region 14": "Addis Ababa",
            "region 14": "Addis Ababa",
            "Addis Abeba": "Addis Ababa",
            "addis ababa": "Addis Ababa",
        }
        frame["Master_Region_name"] = frame["Master_Region_name"].replace(region_map)

    if "Master_zone_name" in frame.columns:
        zone_map = {
            "addiss ketema": "Addis Ketema",
            "addis ketema": "Addis Ketema",
            "akaki kaliti": "Akaky Kaliti",
            "akaky kaliti": "Akaky Kaliti",
            "arada": "Arada",
            "bole": "Bole",
            "gulele": "Gulele",
            "kirkos": "Kirkos",
            "kolfe keranyo": "Kolfe Keranio",
            "kolfe keranio": "Kolfe Keranio",
            "lemitura": "Lemi Kura",
            "lemi kura": "Lemi Kura",
            "lideta": "Lideta",
            "nfas silk lafto": "Nifas Silk-Lafto",
            "nifas silk lafto": "Nifas Silk-Lafto",
            "nifas silk-lafto": "Nifas Silk-Lafto",
            "yeka": "Yeka",
        }
        lowered = frame["Master_zone_name"].str.lower()
        frame["Master_zone_name"] = lowered.map(zone_map).fillna(frame["Master_zone_name"])

    if "Master_Region_name" in frame.columns and "Master_zone_name" in frame.columns:
        addis_subcities = {
            "Addis Ketema",
            "Akaky Kaliti",
            "Arada",
            "Bole",
            "Gulele",
            "Kirkos",
            "Kolfe Keranio",
            "Lemi Kura",
            "Lideta",
            "Nifas Silk-Lafto",
            "Yeka",
        }
        empty_reg = frame["Master_Region_name"] == ""
        in_addis = frame["Master_zone_name"].isin(addis_subcities)
        frame.loc[empty_reg & in_addis, "Master_Region_name"] = "Addis Ababa"

    return frame


def _merge_additional_locations(base_df: pd.DataFrame, extra_path: str) -> pd.DataFrame:
    """Append any Master Region/Zone/Wereda combinations present in extra_path that are missing in base_df."""
    if not os.path.exists(extra_path):
        return base_df

    extra_raw = _read_csv_smart(extra_path)
    extra = _normalize_master_columns(extra_raw)

    if "Master_wereda_name" not in extra.columns or "Master_wereda_name" not in base_df.columns:
        return base_df

    keep_master = [
        c
        for c in [
            "Master_Region_PCODE",
            "Master_Region_name",
            "Master_zone_PCODE",
            "Master_zone_name",
            "Master_wereda_PCODE",
            "Master_wereda_name",
        ]
        if c in extra.columns
    ]
    if not keep_master:
        return base_df

    loc_only = extra[keep_master].copy()
    loc_only = loc_only[
        (loc_only["Master_wereda_name"] != "")
        | (("Master_zone_name" in loc_only.columns) & (loc_only["Master_zone_name"] != ""))
    ].drop_duplicates()

    if loc_only.empty:
        return base_df

    existing_keys = set(
        zip(
            base_df.get("Master_Region_name", pd.Series([""] * len(base_df))),
            base_df.get("Master_zone_name", pd.Series([""] * len(base_df))),
            base_df.get("Master_wereda_name", pd.Series([""] * len(base_df))),
        )
    )

    new_rows = []
    for _, row in loc_only.iterrows():
        key = (
            row.get("Master_Region_name", ""),
            row.get("Master_zone_name", ""),
            row.get("Master_wereda_name", ""),
        )
        if key not in existing_keys:
            new_rows.append(row.to_dict())

    if not new_rows:
        return base_df

    add_df = pd.DataFrame(new_rows)
    for col in base_df.columns:
        if col not in add_df.columns:
            if pd.api.types.is_numeric_dtype(base_df[col]):
                add_df[col] = 0
            else:
                add_df[col] = ""

    return pd.concat([base_df, add_df[base_df.columns]], ignore_index=True)


@st.cache_resource
def load_resources():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = joblib.load(MODEL_PATH)

    df = _read_csv_smart(SUMMARY_PATH)
    df = _normalize_master_columns(df)

    df = _merge_additional_locations(df, COMBINED_PATH)
    df = _merge_additional_locations(df, ADMIN3_PATH)

    for num_col in ["total_cases", "vaccinated_count", "risk_target", "avg_age", "lat", "long"]:
        if num_col in df.columns:
            df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

    for int_col in ["total_cases", "vaccinated_count", "risk_target"]:
        if int_col in df.columns:
            df[int_col] = df[int_col].fillna(0).astype(int)

    return model, df


model, df = load_resources()

# --- HERO SECTION WITH BANNER & STATUS ---
st.image(
    "https://images.unsplash.com/photo-1584515979956-d9f6e5d09982?auto=format&fit=crop&w=1600&q=80",
    caption="MediTrace AI: Spatial-Temporal Health Intelligence & Resource Allocation System",
)

st.markdown(
    '<span class="status-badge">🟢 System Status: Active | Model Accuracy: 94% | Scope: Ethiopia Woreda-Level</span>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="main-header">🦠 MediTrace AI: Measles Intelligence Dashboard</p>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="sub-header">An advanced spatial-temporal decision-support platform empowering health professionals to visualize outbreaks, identify high-risk hotspots, and optimize vaccination resource allocation across Ethiopia.</p>',
    unsafe_allow_html=True,
)

st.markdown("---")

# --- SIDEBAR FILTERS & SEARCH BAR ---
st.sidebar.header("🔍 Geographic & Temporal Filters")

search_query = st.sidebar.text_input(
    "Search Area / Rural Locality / Code",
    placeholder="Type area, woreda, zone, or code...",
    help="Search across Regions, Zones/Sub-cities, Woredas, and any locality/text columns in the dataset.",
)

st.sidebar.markdown("Filter data across Master administrative hierarchies:")

regions = ["All"] + sorted(
    [r for r in df["Master_Region_name"].dropna().unique() if r != ""]
)
selected_region = st.sidebar.selectbox("Select Master Region", regions)

if selected_region != "All":
    region_df = df[df["Master_Region_name"] == selected_region]
else:
    region_df = df

zones = ["All"] + sorted(
    [z for z in region_df["Master_zone_name"].dropna().unique() if z != ""]
)
selected_zone = st.sidebar.selectbox("Select Master Zone / Sub-city", zones)

if selected_zone != "All":
    zone_df = region_df[region_df["Master_zone_name"] == selected_zone]
else:
    zone_df = region_df

woredas = ["All"] + sorted(
    [w for w in zone_df["Master_wereda_name"].dropna().unique() if w != ""]
)
selected_woreda = st.sidebar.selectbox("Select Master Woreda", woredas)

if selected_woreda != "All":
    filtered_df = zone_df[zone_df["Master_wereda_name"] == selected_woreda]
else:
    filtered_df = zone_df

if search_query.strip():
    q = search_query.strip().lower()
    searchable_cols = [
        c
        for c in [
            "Master_Region_name",
            "Master_Region_PCODE",
            "Master_zone_name",
            "Master_zone_PCODE",
            "Master_wereda_name",
            "Master_wereda_PCODE",
        ]
        if c in filtered_df.columns
    ]
    extra_text_cols = [
        c
        for c in filtered_df.select_dtypes(include=["object", "string"]).columns
        if c not in searchable_cols
    ]
    all_search_cols = searchable_cols + extra_text_cols

    if all_search_cols:
        match_mask = pd.Series(False, index=filtered_df.index)
        for col in all_search_cols:
            match_mask = match_mask | filtered_df[col].fillna("").astype(str).str.lower().str.contains(q, regex=False)
        filtered_df = filtered_df[match_mask]

st.sidebar.caption(
    f"Showing **{filtered_df['Master_wereda_name'].replace('', pd.NA).dropna().nunique()}** Woredas | "
    f"**{filtered_df['Master_zone_name'].replace('', pd.NA).dropna().nunique()}** Zones/Sub-cities | "
    f"**{filtered_df['Master_Region_name'].replace('', pd.NA).dropna().nunique()}** Regions"
)

# --- MAIN METRICS ROW ---
st.markdown("### 📊 Key Performance Indicators (KPIs)")
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Woredas Analyzed", len(filtered_df))
with col2:
    total_cases = int(filtered_df["total_cases"].sum()) if "total_cases" in filtered_df.columns else 0
    st.metric("Total Reported Cases", total_cases)
with col3:
    high_risk_count = int((filtered_df["risk_target"] == 1).sum()) if "risk_target" in filtered_df.columns else 0
    st.metric("High-Risk Hotspots", high_risk_count, delta_color="inverse")
with col4:
    avg_vacc = int(filtered_df["vaccinated_count"].sum()) if "vaccinated_count" in filtered_df.columns else 0
    st.metric("Total Vaccinated Doses", avg_vacc)

st.markdown("---")

# --- VISUALIZATIONS SECTION ---
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("🗺️ Geographic Risk Hotspot Map")
    map_df = (
        filtered_df.dropna(subset=["lat", "long"])
        if {"lat", "long"}.issubset(filtered_df.columns)
        else pd.DataFrame()
    )
    if not map_df.empty:
        hover_cols = [
            c
            for c in ["Master_zone_name", "total_cases", "avg_age"]
            if c in map_df.columns
        ]
        fig_map = px.scatter_map(
            map_df,
            lat="lat",
            lon="long",
            color="risk_target" if "risk_target" in map_df.columns else None,
            size="total_cases" if "total_cases" in map_df.columns else None,
            hover_name="Master_wereda_name" if "Master_wereda_name" in map_df.columns else None,
            hover_data=hover_cols,
            color_continuous_scale=["green", "red"],
            zoom=5,
            height=420,
            title="Woreda-Level Risk Hotspots (Green: Low Risk, Red: High Risk)",
        )
        fig_map.update_layout(
            map_style="open-street-map",
            paper_bgcolor="#FFFFFF",
            font={"color": "#000000"},
            margin={"r": 0, "t": 40, "l": 0, "b": 0},
        )
        st.plotly_chart(fig_map)
    else:
        st.warning("No geographic coordinates available for the selected filter.")

with col_right:
    st.subheader("📊 Cases Distribution by Zone")
    if not filtered_df.empty and "total_cases" in filtered_df.columns:
        zone_summary = (
            filtered_df.groupby("Master_zone_name", as_index=False)["total_cases"].sum()
        )
        fig_bar = px.bar(
            zone_summary,
            x="Master_zone_name",
            y="total_cases",
            title="Total Measles Cases per Zone",
            color="total_cases",
            color_continuous_scale="Reds",
        )
        fig_bar.update_layout(
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            font={"color": "#000000"},
            margin={"r": 0, "t": 40, "l": 0, "b": 0},
        )
        st.plotly_chart(fig_bar)
    else:
        st.info("No data to display.")

# --- DETAILED DATA TABLE ---
st.markdown("---")
st.subheader("📋 Woreda Risk Assessment Details")
table_cols = [
    c
    for c in [
        "Master_Region_name",
        "Master_zone_name",
        "Master_wereda_name",
        "total_cases",
        "vaccinated_count",
        "risk_target",
    ]
    if c in filtered_df.columns
]
st.dataframe(filtered_df[table_cols])

# --- RESOURCE ALLOCATION RECOMMENDATION ---
st.markdown("---")
st.subheader("💡 Actionable Resource Allocation Recommendation")
if high_risk_count > 0:
    st.error(
        f"⚠️ **Priority Alert:** There are **{high_risk_count}** high-risk woredas identified in the current selection. Immediate deployment of vaccines, emergency medical supplies, and mobile health teams is strongly recommended for these designated hotspots!"
    )
else:
    st.success(
        "✅ **Status:** Selected areas are currently within safe low-risk thresholds. Maintain routine surveillance and preventive immunization coverage."
    )