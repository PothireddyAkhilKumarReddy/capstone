"""
PoseTrust — Results Dashboard
Interactive forensic results with charts, heatmaps, and timeline.
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
from datetime import datetime

st.set_page_config(page_title="Results | PoseTrust", page_icon="📊", layout="wide")

# ── CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stAppDeployButton {display: none;}
    header[data-testid="stHeader"] {background: transparent;}

    .verdict-banner {
        border-radius: 16px;
        padding: 30px;
        text-align: center;
        margin: 20px 0;
    }
    .verdict-real {
        background: linear-gradient(135deg, #064e3b, #065f46);
        border: 2px solid #22c55e;
    }
    .verdict-fake {
        background: linear-gradient(135deg, #7f1d1d, #991b1b);
        border: 2px solid #ef4444;
    }
    .verdict-label {
        font-size: 2.5rem;
        font-weight: 800;
        margin-bottom: 8px;
    }
    .verdict-confidence {
        font-size: 1.2rem;
        font-weight: 300;
    }

    .metric-card {
        background: linear-gradient(145deg, #1e1e2e, #2a2a3e);
        border: 1px solid #333355;
        border-radius: 12px;
        padding: 24px;
        text-align: center;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #667eea;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 4px;
    }

    .evidence-header {
        font-size: 1rem;
        font-weight: 600;
        color: #e2e8f0;
        margin-bottom: 12px;
        padding-bottom: 8px;
        border-bottom: 1px solid #333355;
    }

    .hash-box {
        background: #0d0d1a;
        border: 1px solid #333355;
        border-radius: 8px;
        padding: 10px 14px;
        font-family: 'Courier New', monospace;
        font-size: 0.7rem;
        color: #667eea;
        word-break: break-all;
    }

    .demo-banner {
        background: linear-gradient(135deg, #92400e, #a16207);
        border: 1px solid #fbbf24;
        border-radius: 8px;
        padding: 10px 16px;
        text-align: center;
        color: #fef3c7;
        font-size: 0.85rem;
        margin-bottom: 20px;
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

# ── Check for results ──────────────────────────────────────────────────
if "latest_results" not in st.session_state:
    st.markdown("## 📊 Results Dashboard")
    st.markdown("---")
    st.info("No analysis results available. Upload a file on the **Analyze** page first.")
    if st.button("🔍  Go to Analyze"):
        st.switch_page("pages/1_analyze.py")
    st.stop()

results = st.session_state["latest_results"]

# ── Demo mode warning ───────────────────────────────────────────────────
if results.get("demo_mode"):
    st.markdown(
        '<div class="demo-banner">'
        "⚠️ DEMO MODE — These are simulated results. Train and load the real model for actual predictions."
        "</div>",
        unsafe_allow_html=True,
    )

# ── Page Header ─────────────────────────────────────────────────────────
st.markdown("## 📊 Forensic Analysis Report")
st.markdown(
    f"**File:** {results['file_name']} · "
    f"**Analyzed:** {results.get('analysis_timestamp', 'N/A')[:19]}"
)

# ── Verdict Banner ──────────────────────────────────────────────────────
overall_score = results.get("overall_fake_probability", 0.5)
is_fake = overall_score > 0.5
verdict_class = "verdict-fake" if is_fake else "verdict-real"
verdict_text = "⚠️ MANIPULATED" if is_fake else "✅ AUTHENTIC"
verdict_color = "#ef4444" if is_fake else "#22c55e"
confidence = overall_score if is_fake else (1 - overall_score)

st.markdown(f"""
<div class="verdict-banner {verdict_class}">
    <div class="verdict-label" style="color: {verdict_color};">{verdict_text}</div>
    <div class="verdict-confidence" style="color: #e2e8f0;">
        Confidence: {confidence * 100:.1f}%
    </div>
</div>
""", unsafe_allow_html=True)

# ── Metric Cards ────────────────────────────────────────────────────────
st.markdown("---")
col1, col2, col3, col4 = st.columns(4)

faces_detected = results.get("faces_detected", 0)
frames_analyzed = results.get("frames_analyzed", 1)
fake_frames = results.get("fake_frame_count", 0)
analysis_time = results.get("analysis_time_seconds", 0)

with col1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{faces_detected}</div>
        <div class="metric-label">Faces Detected</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{frames_analyzed}</div>
        <div class="metric-label">Frames Analyzed</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value" style="color: {'#ef4444' if fake_frames > 0 else '#22c55e'};">{fake_frames}</div>
        <div class="metric-label">Suspicious Frames</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{analysis_time:.1f}s</div>
        <div class="metric-label">Analysis Time</div>
    </div>
    """, unsafe_allow_html=True)

# ── Confidence Gauge ────────────────────────────────────────────────────
st.markdown("---")
st.markdown("#### 🎯 Confidence Score")

fig_gauge = go.Figure(go.Indicator(
    mode="gauge+number",
    value=overall_score * 100,
    number={"suffix": "%", "font": {"size": 40, "color": "#e2e8f0"}},
    title={"text": "Fake Probability", "font": {"size": 16, "color": "#94a3b8"}},
    gauge={
        "axis": {"range": [0, 100], "tickcolor": "#94a3b8", "tickfont": {"color": "#94a3b8"}},
        "bar": {"color": verdict_color},
        "bgcolor": "#1a1a2e",
        "borderwidth": 0,
        "steps": [
            {"range": [0, 30], "color": "rgba(34, 197, 94, 0.15)"},
            {"range": [30, 70], "color": "rgba(234, 179, 8, 0.15)"},
            {"range": [70, 100], "color": "rgba(239, 68, 68, 0.15)"},
        ],
        "threshold": {
            "line": {"color": "#e2e8f0", "width": 2},
            "thickness": 0.8,
            "value": 50,
        },
    },
))
fig_gauge.update_layout(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    height=280,
    margin=dict(l=40, r=40, t=60, b=20),
)
st.plotly_chart(fig_gauge, use_container_width=True)

# ── Frame-by-Frame Timeline (for videos) ───────────────────────────────
frame_scores = results.get("frame_scores", [])
if len(frame_scores) > 1:
    st.markdown("---")
    st.markdown("#### 📈 Frame-by-Frame Analysis Timeline")

    fig_timeline = go.Figure()
    frames_x = list(range(1, len(frame_scores) + 1))

    # Color each point
    colors = ["#ef4444" if s > 0.5 else "#22c55e" for s in frame_scores]

    fig_timeline.add_trace(go.Scatter(
        x=frames_x,
        y=[s * 100 for s in frame_scores],
        mode="lines+markers",
        line=dict(color="#667eea", width=2),
        marker=dict(size=4, color=colors),
        fill="tozeroy",
        fillcolor="rgba(102, 126, 234, 0.1)",
        name="Fake Probability",
        hovertemplate="Frame %{x}<br>Fake: %{y:.1f}%<extra></extra>",
    ))

    # Threshold line
    fig_timeline.add_hline(
        y=50, line_dash="dash", line_color="#fbbf24",
        annotation_text="Threshold", annotation_font_color="#fbbf24",
    )

    fig_timeline.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=350,
        margin=dict(l=40, r=20, t=20, b=40),
        xaxis=dict(
            title="Frame", color="#94a3b8",
            gridcolor="rgba(51, 51, 85, 0.5)",
        ),
        yaxis=dict(
            title="Fake Probability (%)", range=[0, 100], color="#94a3b8",
            gridcolor="rgba(51, 51, 85, 0.5)",
        ),
        showlegend=False,
    )
    st.plotly_chart(fig_timeline, use_container_width=True)

# ── GradCAM Heatmaps ───────────────────────────────────────────────────
heatmaps = results.get("heatmap_images", [])
if heatmaps:
    st.markdown("---")
    st.markdown("#### 🔥 GradCAM Explainability Heatmaps")
    st.markdown(
        "Highlighted regions show where the model detected manipulation evidence."
    )

    # Show up to 6 heatmaps in a grid
    display_heatmaps = heatmaps[:6]
    cols = st.columns(min(3, len(display_heatmaps)))
    for i, hm in enumerate(display_heatmaps):
        with cols[i % 3]:
            if isinstance(hm, np.ndarray):
                st.image(hm, caption=f"Frame {hm.get('frame_idx', i+1) if isinstance(hm, dict) else i+1}", use_container_width=True)
            elif isinstance(hm, dict):
                st.image(hm["image"], caption=f"Frame {hm.get('frame_idx', i+1)}", use_container_width=True)

# ── Detected Faces ──────────────────────────────────────────────────────
face_images = results.get("face_images", [])
if face_images:
    st.markdown("---")
    st.markdown("#### 👤 Detected Faces")

    cols = st.columns(min(4, len(face_images)))
    for i, face in enumerate(face_images):
        with cols[i % 4]:
            if isinstance(face, dict):
                st.image(face["image"], caption=f"Face {i+1}: {'FAKE' if face.get('score', 0) > 0.5 else 'REAL'} ({face.get('score', 0)*100:.0f}%)", use_container_width=True)
            else:
                st.image(face, caption=f"Face {i+1}", use_container_width=True)

# ── Evidence & Forensics ───────────────────────────────────────────────
st.markdown("---")
st.markdown("#### 🔒 Forensic Evidence")

col1, col2 = st.columns(2)

with col1:
    st.markdown('<div class="evidence-header">📋 Analysis Summary</div>', unsafe_allow_html=True)
    st.markdown(f"- **Verdict:** {'Manipulated' if is_fake else 'Authentic'}")
    st.markdown(f"- **Confidence:** {confidence * 100:.1f}%")
    st.markdown(f"- **Faces Detected:** {faces_detected}")
    st.markdown(f"- **Frames Analyzed:** {frames_analyzed}")
    st.markdown(f"- **Suspicious Frames:** {fake_frames}")
    st.markdown(f"- **Analysis Time:** {analysis_time:.2f} seconds")
    st.markdown(f"- **Model:** EfficientNet-B0 (Face Analysis)")

with col2:
    st.markdown('<div class="evidence-header">🔗 Chain of Custody</div>', unsafe_allow_html=True)
    st.markdown("**Input File Hash (SHA-256):**")
    st.markdown(f'<div class="hash-box">{results.get("file_hash", "N/A")}</div>', unsafe_allow_html=True)

    # Compute result hash
    import hashlib, json
    result_str = json.dumps({
        "verdict": "fake" if is_fake else "real",
        "score": overall_score,
        "file_hash": results.get("file_hash"),
        "timestamp": results.get("analysis_timestamp"),
    }, sort_keys=True)
    result_hash = hashlib.sha256(result_str.encode()).hexdigest()

    st.markdown("**Report Hash (SHA-256):**")
    st.markdown(f'<div class="hash-box">{result_hash}</div>', unsafe_allow_html=True)

# ── Action Buttons ──────────────────────────────────────────────────────
st.markdown("---")
col1, col2, col3, col4 = st.columns(4)

with col1:
    if st.button("🔍  Analyze Another", use_container_width=True):
        st.switch_page("pages/1_analyze.py")

with col2:
    # PDF Forensic Report
    try:
        import sys
        from pathlib import Path
        backend_dir = Path(__file__).resolve().parent.parent.parent / "backend"
        if str(backend_dir) not in sys.path:
            sys.path.insert(0, str(backend_dir))
        from core.report_generator import generate_pdf_report
        pdf_data = generate_pdf_report(results)
        st.download_button(
            label="📄  Download Forensic PDF",
            data=pdf_data,
            file_name=f"posetrust_forensic_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
            mime="application/pdf",
            use_container_width=True,
            type="primary",
        )
    except Exception as e:
        st.error(f"PDF generation error: {e}")

with col3:
    # JSON download
    st.download_button(
        label="💾  Download Data (JSON)",
        data=json.dumps(
            {k: v for k, v in results.items() if k not in ["heatmap_images", "face_images", "frame_faces"]},
            indent=2, default=str,
        ),
        file_name=f"posetrust_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
        mime="application/json",
        use_container_width=True,
    )

with col4:
    if st.button("📜  View History", use_container_width=True):
        st.switch_page("pages/3_history.py")
