
import streamlit as st


def apply_styles():
    st.markdown("""
    <style>
    /* Overall dark luxury theme */
    .stApp {
        background: #21141B;
        color: #F5EDEB;
        font-family: 'Segoe UI', sans-serif;
    }

    .block-container {
        max-width: 1500px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #190F15;
        border-right: 1px solid #49303B;
    }

    [data-testid="stSidebar"] * {
        color: #F1E5E5;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #C9B6BC;
    }

    /* Headings */
    h1, h2, h3 {
        color: #F7EDEF;
        font-weight: 650;
    }

    p, label {
        color: #CDBEC3;
    }

    /* Sidebar navigation */
    [data-testid="stSidebar"] .stRadio label {
        background: transparent;
        padding: 8px 10px;
        border-radius: 8px;
    }

    /* Main buttons */
    .stButton > button {
        width: 100%;
        background: #49303B;
        color: #F8EDEE;
        border: 1px solid #806070;
        border-radius: 10px;
        padding: 0.65rem 1rem;
        font-weight: 600;
        transition: all 0.2s ease;
    }

    .stButton > button:hover {
        background: #704354;
        border-color: #D2AD91;
        color: white;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background: #30202A;
        border: 1px solid #59404B;
        border-radius: 13px;
        padding: 17px;
    }

    [data-testid="stMetricLabel"] {
        color: #CDB5BB;
    }

    [data-testid="stMetricValue"] {
        color: #E3BB98;
    }

    /* Hero panel */
    .hero-panel {
        background: linear-gradient(120deg, #321B28 0%, #512B3A 55%, #39202C 100%);
        border: 1px solid #805A68;
        border-radius: 20px;
        padding: 34px;
        margin-bottom: 22px;
        box-shadow: 0 12px 35px rgba(0, 0, 0, 0.18);
    }

    .eyebrow {
        color: #E0B894;
        font-size: 11px;
        letter-spacing: 3px;
        font-weight: 700;
        text-transform: uppercase;
    }

    .hero-heading {
        color: #FFF6F4;
        font-size: clamp(30px, 4vw, 46px);
        line-height: 1.15;
        font-weight: 750;
        margin: 15px 0 12px 0;
    }

    .hero-description {
        color: #E2D0D4;
        font-size: 15px;
        line-height: 1.8;
        max-width: 690px;
    }

    .hero-note {
        color: #E0B894;
        font-size: 12px;
        letter-spacing: 1px;
        margin-top: 22px;
    }

    /* Dashboard section cards */
    .studio-card {
        background: linear-gradient(145deg, #382531, #2A1B24);
        border: 1px solid #604451;
        border-radius: 15px;
        padding: 21px;
        min-height: 145px;
        margin-bottom: 9px;
        transition: all 0.2s ease;
    }

    .studio-card:hover {
        border-color: #D0A98B;
        background: #422A36;
    }

    .studio-icon {
        color: #DDB493;
        font-size: 25px;
        margin-bottom: 12px;
    }

    .studio-title {
        color: #F7E9E9;
        font-size: 17px;
        font-weight: 700;
        margin-bottom: 7px;
    }

    .studio-description {
        color: #CDBCC2;
        font-size: 13px;
        line-height: 1.6;
    }

    /* Section labels */
    .section-kicker {
        color: #D8AF91;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
    }

    /* Dividers */
    hr {
        border-color: #49333E;
    }

    /* Select boxes and inputs */
    [data-baseweb="select"] > div,
    .stTextInput input,
    .stNumberInput input {
        background: #30202A;
        color: #F5EDEE;
        border-color: #624654;
        border-radius: 9px;
    }

    /* Data tables */
    [data-testid="stDataFrame"] {
        border: 1px solid #59404B;
        border-radius: 10px;
    }

    /* Hide Streamlit footer and menu */
    #MainMenu, footer {
        visibility: hidden;
    }

    </style>
    """, unsafe_allow_html=True)
