"""
PoseTrust — Analysis History
View and revisit past analyses.
"""

import streamlit as st
from datetime import datetime

st.set_page_config(page_title="History | PoseTrust", page_icon="📜", layout="wide")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stAppDeployButton {display: none;}
    header[data-testid="stHeader"] {background: transparent;}

    .history-card {
        background: linear-gradient(145deg, #1e1e2e, #2a2a3e);
        border: 1px solid #333355;
        border-radius: 12px;
        padding: 20px;
        margin: 10px 0;
        transition: all 0.3s ease;
    }
    .history-card:hover {
        border-color: #667eea;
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
st.markdown("## 📜 Analysis History")
st.markdown("Review past deepfake analyses performed in this session.")
st.markdown("---")

history = st.session_state.get("history", [])

if not history:
    st.info("No analyses yet. Go to the **Analyze** page to get started.")
    if st.button("🔍  Go to Analyze"):
        st.switch_page("pages/1_analyze.py")
else:
    st.markdown(f"**{len(history)}** analysis/analyses in this session.")
    st.markdown("")

    for i, result in enumerate(history):
        score = result.get("overall_fake_probability", 0.5)
        is_fake = score > 0.5
        verdict_emoji = "⚠️" if is_fake else "✅"
        verdict_text = "MANIPULATED" if is_fake else "AUTHENTIC"
        verdict_color = "#ef4444" if is_fake else "#22c55e"
        confidence = (score if is_fake else 1 - score) * 100
        demo_tag = " [DEMO]" if result.get("demo_mode") else ""

        col1, col2, col3, col4 = st.columns([3, 2, 2, 1])

        with col1:
            st.markdown(f"**{result.get('file_name', 'Unknown')}**{demo_tag}")
            st.caption(f"{result.get('media_type', '').upper()} · {result.get('file_size_mb', 0):.1f} MB")

        with col2:
            st.markdown(
                f"<span style='color:{verdict_color}; font-weight:600;'>"
                f"{verdict_emoji} {verdict_text}</span>",
                unsafe_allow_html=True,
            )
            st.caption(f"Confidence: {confidence:.1f}%")

        with col3:
            ts = result.get("analysis_timestamp", "")
            st.caption(f"🕐 {ts[:19] if ts else 'N/A'}")
            st.caption(f"Faces: {result.get('faces_detected', 0)} · Frames: {result.get('frames_analyzed', 1)}")

        with col4:
            if st.button("View", key=f"view_{i}"):
                st.session_state["latest_results"] = result
                st.switch_page("pages/2_results.py")

        st.markdown("---")

    # Clear history
    st.markdown("")
    if st.button("🗑️  Clear History"):
        st.session_state["history"] = []
        st.rerun()
