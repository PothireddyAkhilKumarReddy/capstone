"""
PoseTrust — Deepfake Detection Web Application
Main Streamlit entry point
"""

import streamlit as st

st.set_page_config(
    page_title="PoseTrust | Deepfake Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ──────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* Global */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Hide deploy button & footer, keep sidebar toggle visible */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stAppDeployButton {display: none;}
    header[data-testid="stHeader"] {background: transparent;}

    /* Hero section */
    .hero-container {
        text-align: center;
        padding: 60px 20px 40px 20px;
    }
    .hero-title {
        font-size: 3.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 10px;
        letter-spacing: -1px;
    }
    .hero-subtitle {
        font-size: 1.2rem;
        color: #94a3b8;
        margin-bottom: 30px;
        font-weight: 300;
    }

    /* Feature cards */
    .feature-card {
        background: linear-gradient(145deg, #1e1e2e, #2a2a3e);
        border: 1px solid #333355;
        border-radius: 16px;
        padding: 28px;
        text-align: center;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
        height: 100%;
    }
    .feature-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 30px rgba(102, 126, 234, 0.15);
    }
    .feature-icon {
        font-size: 2.5rem;
        margin-bottom: 12px;
    }
    .feature-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: #e2e8f0;
        margin-bottom: 8px;
    }
    .feature-desc {
        font-size: 0.85rem;
        color: #94a3b8;
        line-height: 1.5;
    }

    /* Stats bar */
    .stats-bar {
        display: flex;
        justify-content: center;
        gap: 60px;
        padding: 30px 0;
        margin: 30px 0;
        border-top: 1px solid #333355;
        border-bottom: 1px solid #333355;
    }
    .stat-item {
        text-align: center;
    }
    .stat-number {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .stat-label {
        font-size: 0.8rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 4px;
    }

    /* How it works */
    .step-card {
        background: linear-gradient(145deg, #1a1a2e, #252540);
        border: 1px solid #333355;
        border-radius: 12px;
        padding: 24px;
        text-align: center;
    }
    .step-number {
        display: inline-block;
        width: 36px;
        height: 36px;
        line-height: 36px;
        border-radius: 50%;
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        font-weight: 700;
        font-size: 0.9rem;
        margin-bottom: 12px;
    }
    .step-title {
        font-weight: 600;
        color: #e2e8f0;
        margin-bottom: 6px;
    }
    .step-desc {
        font-size: 0.82rem;
        color: #94a3b8;
    }

    /* CTA Button */
    .cta-container {
        text-align: center;
        margin: 40px 0;
    }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0f1a 0%, #1a1a2e 100%);
    }

    /* Streamlit button override */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 12px 32px;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 20px rgba(102, 126, 234, 0.4);
    }

    /* Divider */
    .section-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, #667eea, transparent);
        margin: 50px 0;
        border: none;
    }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🛡️ PoseTrust")
    st.markdown("---")
    st.page_link("app.py", label="🏠  Home", use_container_width=True)
    st.page_link("pages/1_analyze.py", label="🔍  Analyze", use_container_width=True)
    st.page_link("pages/2_results.py", label="📊  Results", use_container_width=True)
    st.page_link("pages/3_history.py", label="📜  History", use_container_width=True)
    st.page_link("pages/4_about.py", label="ℹ️  About", use_container_width=True)
    st.markdown("---")
    st.markdown(
        "<p style='text-align:center; color:#64748b; font-size:0.75rem;'>"
        "PoseTrust v1.0<br>KL University Capstone</p>",
        unsafe_allow_html=True,
    )

# ── Hero Section ────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-container">
    <div class="hero-title">PoseTrust</div>
    <div class="hero-subtitle">
        Explainable Deepfake Detection with Forensic Precision
    </div>
</div>
""", unsafe_allow_html=True)

# ── Stats Bar ───────────────────────────────────────────────────────────
st.markdown("""
<div class="stats-bar">
    <div class="stat-item">
        <div class="stat-number">95%+</div>
        <div class="stat-label">Detection Accuracy</div>
    </div>
    <div class="stat-item">
        <div class="stat-number">3</div>
        <div class="stat-label">Analysis Streams</div>
    </div>
    <div class="stat-item">
        <div class="stat-number">SHA-256</div>
        <div class="stat-label">Evidence Integrity</div>
    </div>
    <div class="stat-item">
        <div class="stat-number">&lt;30s</div>
        <div class="stat-label">Analysis Time</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Feature Cards ───────────────────────────────────────────────────────
st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
st.markdown("#### 🔬 Detection Capabilities")
st.markdown("")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">🎥</div>
        <div class="feature-title">Visual Analysis</div>
        <div class="feature-desc">
            Deep learning–based face analysis detects texture anomalies,
            blending artifacts, and manipulation patterns invisible to the eye.
        </div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">🧠</div>
        <div class="feature-title">Explainable AI</div>
        <div class="feature-desc">
            GradCAM heatmaps highlight exactly which facial regions triggered
            the detection — not just "fake", but <em>where</em> and <em>why</em>.
        </div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">🔒</div>
        <div class="feature-title">Forensic Integrity</div>
        <div class="feature-desc">
            Every analysis includes SHA-256 hashing for chain-of-custody
            records and downloadable PDF forensic reports.
        </div>
    </div>
    """, unsafe_allow_html=True)

# ── Second row of features ──────────────────────────────────────────────
st.markdown("")
col4, col5, col6 = st.columns(3)

with col4:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">📸</div>
        <div class="feature-title">Image & Video</div>
        <div class="feature-desc">
            Upload images (JPG, PNG) or videos (MP4, AVI, MOV). Videos are
            analyzed frame-by-frame with a temporal confidence timeline.
        </div>
    </div>
    """, unsafe_allow_html=True)

with col5:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">📊</div>
        <div class="feature-title">Detailed Dashboard</div>
        <div class="feature-desc">
            Interactive charts, per-frame analysis, confidence gauges,
            and side-by-side comparison of real vs. detected regions.
        </div>
    </div>
    """, unsafe_allow_html=True)

with col6:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">📄</div>
        <div class="feature-title">PDF Reports</div>
        <div class="feature-desc">
            Generate professional forensic reports with evidence,
            heatmaps, confidence scores, and SHA-256 verification hashes.
        </div>
    </div>
    """, unsafe_allow_html=True)

# ── How It Works ────────────────────────────────────────────────────────
st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
st.markdown("#### ⚙️ How It Works")
st.markdown("")

cols = st.columns(4)
steps = [
    ("1", "Upload", "Upload a video or image file for analysis"),
    ("2", "Detect Faces", "MTCNN extracts and aligns faces from each frame"),
    ("3", "Analyze", "EfficientNet classifies each face as real or manipulated"),
    ("4", "Report", "View results with heatmaps and download forensic report"),
]
for col, (num, title, desc) in zip(cols, steps):
    with col:
        st.markdown(f"""
        <div class="step-card">
            <div class="step-number">{num}</div>
            <div class="step-title">{title}</div>
            <div class="step-desc">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

# ── CTA ─────────────────────────────────────────────────────────────────
st.markdown("")
st.markdown("")
col_left, col_center, col_right = st.columns([1, 1, 1])
with col_center:
    if st.button("🔍  Start Analyzing", use_container_width=True):
        st.switch_page("pages/1_analyze.py")

st.markdown("")
st.markdown("")
