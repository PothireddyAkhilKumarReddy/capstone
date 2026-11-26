"""
PoseTrust — About Page
Project information, architecture, and team.
"""

import streamlit as st

st.set_page_config(page_title="About | PoseTrust", page_icon="ℹ️", layout="wide")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stAppDeployButton {display: none;}
    header[data-testid="stHeader"] {background: transparent;}

    .about-card {
        background: linear-gradient(145deg, #1e1e2e, #2a2a3e);
        border: 1px solid #333355;
        border-radius: 12px;
        padding: 24px;
        margin: 10px 0;
    }
    .team-member {
        background: linear-gradient(145deg, #1a1a2e, #252540);
        border: 1px solid #333355;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
    }
    .team-name {
        font-weight: 600;
        color: #e2e8f0;
        font-size: 0.9rem;
    }
    .team-role {
        color: #94a3b8;
        font-size: 0.75rem;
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

# ── Page ────────────────────────────────────────────────────────────────
st.markdown("## ℹ️ About PoseTrust")
st.markdown("---")

# ── Project Overview ────────────────────────────────────────────────────
st.markdown("### 🎯 Project Overview")
st.markdown("""
**PoseTrust** is an explainable deepfake detection framework designed for
forensic video authentication. Unlike traditional detectors that only examine
facial pixels, PoseTrust proposes a multimodal approach using three
complementary evidence streams:

1. **Visual Stream** — Deep learning–based face analysis to detect texture
   anomalies, blending artifacts, and manipulation patterns
2. **Pose Stream** _(Phase 2)_ — Whole-body pose dynamics using ST-GCN to
   flag unnatural joint movements, frozen limbs, and motion inconsistencies
3. **Audio Stream** _(Phase 2)_ — WavLM-based speech analysis with
   lip-voice synchronization checking

The current release implements the **baseline visual detection model**
using EfficientNet-B0, with GradCAM explainability and forensic reporting.
""")

# ── Architecture ────────────────────────────────────────────────────────
st.markdown("### 🏗️ System Architecture")
st.markdown("")

st.markdown("""
```
┌─────────────────────────────────────────────────────────────┐
│                    PoseTrust Web Application                │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────┐   ┌──────────────┐   ┌────────────────────┐  │
│  │  Upload   │──▶│ Face Detect  │──▶│  EfficientNet-B0   │  │
│  │  (Image/  │   │   (MTCNN)    │   │  Classification    │  │
│  │  Video)   │   └──────────────┘   └────────┬───────────┘  │
│  └──────────┘                                │              │
│                                              ▼              │
│  ┌──────────┐   ┌──────────────┐   ┌────────────────────┐  │
│  │  SHA-256  │   │   GradCAM    │◀──│  Prediction Score  │  │
│  │  Hashing  │   │  Heatmaps    │   │  Real / Fake       │  │
│  └──────────┘   └──────────────┘   └────────────────────┘  │
│                         │                    │              │
│                         ▼                    ▼              │
│              ┌─────────────────────────────────┐            │
│              │      Forensic Report            │            │
│              │  (Dashboard + PDF + JSON)        │            │
│              └─────────────────────────────────┘            │
│                                                             │
│  ┌─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─┐  │
│  ╎              Phase 2: Coming Soon                     ╎  │
│  ╎  ┌──────────┐  ┌──────────┐  ┌────────────────────┐  ╎  │
│  ╎  │  DWPose  │  │  WavLM   │  │  Cross-Modal       │  ╎  │
│  ╎  │  ST-GCN  │  │  Audio   │  │  Attention Fusion  │  ╎  │
│  ╎  └──────────┘  └──────────┘  └────────────────────┘  ╎  │
│  └─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─┘  │
└─────────────────────────────────────────────────────────────┘
```
""")

# ── Tech Stack ──────────────────────────────────────────────────────────
st.markdown("### 🛠️ Technology Stack")
st.markdown("")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div class="about-card">
        <h4>Frontend</h4>
        <ul>
            <li><strong>Streamlit</strong> — Interactive web UI</li>
            <li><strong>Plotly</strong> — Charts & gauges</li>
            <li><strong>Custom CSS</strong> — Dark forensic theme</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="about-card">
        <h4>Backend / ML</h4>
        <ul>
            <li><strong>PyTorch + timm</strong> — EfficientNet-B0</li>
            <li><strong>MTCNN</strong> — Face detection</li>
            <li><strong>GradCAM</strong> — Explainability</li>
            <li><strong>OpenCV</strong> — Video processing</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

# ── Datasets ────────────────────────────────────────────────────────────
st.markdown("### 📊 Training Datasets")
st.markdown("""
| Dataset | Videos | Purpose |
|---|---|---|
| **Celeb-DF v2** | ~6,200 | High-quality face synthesis benchmark |
| **FakeAVCeleb** | ~20,000 | Audio + video manipulation (Phase 2) |
| **AV-Deepfake1M** | >1,000,000 | Temporal localization (Phase 2) |
""")

# ── Team ────────────────────────────────────────────────────────────────
st.markdown("### 👥 Team")
st.markdown("")

team = [
    ("Anusha Papasani", "Guide / Advisor"),
    ("Rajyalakshmi K.", "Guide / Advisor"),
    ("Akella Lakshmi Ananya", "Developer"),
    ("Gangitla Mounika", "Developer"),
    ("Pothireddy Akhil Kumar Reddy", "Developer"),
    ("Muppidi Venkata Sai Reethika", "Developer"),
]

cols = st.columns(3)
for i, (name, role) in enumerate(team):
    with cols[i % 3]:
        st.markdown(f"""
        <div class="team-member">
            <div class="team-name">{name}</div>
            <div class="team-role">{role}</div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("")

# ── Reference ──────────────────────────────────────────────────────────
st.markdown("### 📄 Reference Paper")
st.markdown("""
> **PoseTrust: Explainable Audio-Visual Deepfake Detection Using Whole-Body
> Pose Dynamics for Forensic Video Authentication**
>
> Koneru Lakshmaiah Education Foundation, Andhra Pradesh, India
""")

st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#64748b;'>"
    "PoseTrust v1.0 · KL University Capstone Project · 2026"
    "</p>",
    unsafe_allow_html=True,
)
