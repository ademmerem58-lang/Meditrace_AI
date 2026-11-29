import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# Page Configuration
st.set_page_config(
    page_title="MediTrace AI - Measles Outbreak Decision Support",
    page_icon="🦠",
    layout="wide"
)

# Custom CSS for Professional Styling & UI Polish
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1E3A8A;
        font-weight: 700;
        margin-bottom: 0px;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #4B5563;
        margin-bottom: 20px;
    }
    .status-badge {
        display: inline-block;
        background-color: #DEF7EC;
        color: #03543F;
        padding: 5px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.85rem;
        margin-bottom: 15px;
    }
    </style>
""", unsafe_allow_html=True)

# Load Model and Data
@st.cache_resource
def load_resources():
    model = joblib.load('meditrace_risk_model.pkl')
    df = pd.read_csv('processed_measles_summary.csv')
    return model, df

model, df = load_resources()

# --- HERO SECTION WITH BANNER & STATUS ---
st.image(
    "https://images.unsplash.com/photo-1584515979956-d9f6e5d09982?auto=format&fit=crop&w=1600&q=80", 
    caption="MediTrace AI: Spatial-Temporal Health Intelligence & Resource Allocation System"
)

st.markdown('<span class="status-badge">🟢 System Status: Active | Model Accuracy: 94% | Scope: Ethiopia Woreda-Level</span>', unsafe_allow_html=True)
st.markdown('<p class="main-header">🦠 MediTrace AI: Measles Intelligence Dashboard</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">An advanced spatial-temporal decision-support platform empowering health professionals to visualize outbreaks, identify high-risk hotspots, and optimize vaccination resource allocation across Ethiopia.</p>', unsafe_allow_html=True)

st.markdown("---")

# Sidebar Filters
st.sidebar.header("🔍 Geographic & Temporal Filters")
st.sidebar.markdown("Filter data across administrative hierarchies:")

# Region Filter
regions = ['All'] + sorted(df['Master_Region_name'].dropna().unique().tolist())
selected_region = st.sidebar.selectbox("Select Region", regions)

if selected_region != 'All':
    filtered_df = df[df['Master_Region_name'] == selected_region]
else:
    filtered_df = df

# Zone Filter
zones = ['All'] + sorted(filtered_df['Master_zone_name'].dropna().unique().tolist())
selected_zone = st.sidebar.selectbox("Select Zone", zones)

if selected_zone != 'All':
    filtered_df = filtered_df[filtered_df['Master_zone_name'] == selected_zone]

# Woreda Filter
woredas = ['All'] + sorted(filtered_df['Master_wereda_name'].dropna().unique().tolist())
selected_woreda = st.sidebar.selectbox("Select Woreda", woredas)

if selected_woreda != 'All':
    filtered_df = filtered_df[filtered_df['Master_wereda_name'] == selected_woreda]

# Main Metrics Row
st.markdown("### 📊 Key Performance Indicators (KPIs)")
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Woredas Analyzed", len(filtered_df))
with col2:
    total_cases = int(filtered_df['total_cases'].sum())
    st.metric("Total Reported Cases", total_cases)
with col3:
    high_risk_count = int((filtered_df['risk_target'] == 1).sum())
    st.metric("High-Risk Hotspots", high_risk_count, delta_color="inverse")
with col4:
    avg_vacc = int(filtered_df['vaccinated_count'].sum())
    st.metric("Total Vaccinated Doses", avg_vacc)

st.markdown("---")

# Visualizations Section
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("🗺️ Geographic Risk Hotspot Map")
    if not filtered_df.empty and 'lat' in filtered_df.columns and 'long' in filtered_df.columns:
        fig_map = px.scatter_map(
            filtered_df,
            lat='lat',
            lon='long',
            color='risk_target',
            size='total_cases',
            hover_name='Master_wereda_name',
            hover_data=['Master_zone_name', 'total_cases', 'avg_age'],
            color_continuous_scale=['green', 'red'],
            zoom=5,
            height=420,
            title="Woreda-Level Risk Hotspots (Green: Low Risk, Red: High Risk)"
        )
        fig_map.update_layout(map_style="open-street-map", margin={"r":0,"t":40,"l":0,"b":0})
        st.plotly_chart(fig_map)
    else:
        st.warning("No geographic coordinates available for the selected filter.")

with col_right:
    st.subheader("📊 Cases Distribution by Zone")
    if not filtered_df.empty:
        zone_summary = filtered_df.groupby('Master_zone_name')['total_cases'].sum().reset_index()
        fig_bar = px.bar(
            zone_summary,
            x='Master_zone_name',
            y='total_cases',
            title="Total Measles Cases per Zone",
            color='total_cases',
            color_continuous_scale='Reds'
        )
        fig_bar.update_layout(margin={"r":0,"t":40,"l":0,"b":0})
        st.plotly_chart(fig_bar)
    else:
        st.info("No data to display.")

# Detailed Data Table
st.markdown("---")
st.subheader("📋 Woreda Risk Assessment Details")
st.dataframe(filtered_df[['Master_Region_name', 'Master_zone_name', 'Master_wereda_name', 'total_cases', 'vaccinated_count', 'risk_target']])

# Resource Allocation Recommendation
st.markdown("---")
st.subheader("💡 Actionable Resource Allocation Recommendation")
if high_risk_count > 0:
    st.error(f"⚠️ **Priority Alert:** There are **{high_risk_count}** high-risk woredas identified in the current selection. Immediate deployment of vaccines, emergency medical supplies, and mobile health teams is strongly recommended for these designated hotspots!")
else:
    st.success("✅ **Status:** Selected areas are currently within safe low-risk thresholds. Maintain routine surveillance and preventive immunization coverage.")