"""
PoseTrust — Analyze Page
Upload an image or video for deepfake detection.
"""

import streamlit as st
import sys, os, json, hashlib, tempfile, time
from pathlib import Path
from datetime import datetime

# Add backend and frontend to path
BACKEND_DIR = Path(__file__).resolve().parent.parent.parent / "backend"
FRONTEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))
sys.path.insert(0, str(FRONTEND_DIR))

st.set_page_config(page_title="Analyze | PoseTrust", page_icon="🔍", layout="wide")

# ── Page CSS ────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stAppDeployButton {display: none;}
    header[data-testid="stHeader"] {background: transparent;}

    /* Style the real Streamlit file uploader dropzone */
    [data-testid="stFileUploaderDropzone"] {
        border: 2px dashed #667eea !important;
        border-radius: 16px !important;
        padding: 48px 32px !important;
        background: linear-gradient(145deg, #1a1a2e, #1e1e35) !important;
        transition: all 0.3s ease !important;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: #764ba2 !important;
        background: linear-gradient(145deg, #1e1e35, #252545) !important;
    }

    .file-info-card {
        background: linear-gradient(145deg, #1e1e2e, #2a2a3e);
        border: 1px solid #333355;
        border-radius: 12px;
        padding: 20px;
        margin: 15px 0;
    }
    .file-info-label { color: #94a3b8; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 1px; }
    .file-info-value { color: #e2e8f0; font-size: 1rem; font-weight: 500; }

    .hash-display {
        background: #0d0d1a;
        border: 1px solid #333355;
        border-radius: 8px;
        padding: 12px 16px;
        font-family: 'Courier New', monospace;
        font-size: 0.75rem;
        color: #667eea;
        word-break: break-all;
        margin-top: 8px;
    }

    .progress-step {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 8px 0;
    }
    .progress-dot {
        width: 10px;
        height: 10px;
        border-radius: 50%;
        background: #333355;
    }
    .progress-dot.active {
        background: #667eea;
        box-shadow: 0 0 10px rgba(102, 126, 234, 0.5);
    }
    .progress-dot.done {
        background: #22c55e;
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

# ── Page Header ─────────────────────────────────────────────────────────
st.markdown("## 🔍 Analyze Media")
st.markdown("Upload an image or video to detect potential deepfake manipulation.")
st.markdown("---")

# ── Upload Zone ─────────────────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Choose a file",
    type=["jpg", "jpeg", "png", "bmp", "mp4", "avi", "mov", "mkv", "webm"],
    help="Supported: Images (JPG, PNG, BMP) and Videos (MP4, AVI, MOV, MKV, WEBM)",
    label_visibility="collapsed",
)

if uploaded_file is None:
    st.caption("Supports images (JPG, PNG, BMP) and videos (MP4, AVI, MOV, MKV, WEBM) · Max 500 MB")

else:
    # ── File Info ───────────────────────────────────────────────────────
    file_bytes = uploaded_file.getvalue()
    file_hash = hashlib.sha256(file_bytes).hexdigest()
    file_size_mb = len(file_bytes) / (1024 * 1024)
    file_ext = Path(uploaded_file.name).suffix.lower()
    is_video = file_ext in [".mp4", ".avi", ".mov", ".mkv", ".webm"]
    is_image = file_ext in [".jpg", ".jpeg", ".png", ".bmp"]

    col1, col2 = st.columns([1, 1])

    with col1:
        # Preview
        if is_image:
            st.image(file_bytes, caption=uploaded_file.name, use_container_width=True)
        elif is_video:
            st.video(file_bytes)

    with col2:
        st.markdown(f"""
        <div class="file-info-card">
            <div class="file-info-label">File Name</div>
            <div class="file-info-value">{uploaded_file.name}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="file-info-card">
            <div class="file-info-label">File Size</div>
            <div class="file-info-value">{file_size_mb:.2f} MB</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="file-info-card">
            <div class="file-info-label">Type</div>
            <div class="file-info-value">{"🎥 Video" if is_video else "📸 Image"} ({file_ext})</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="file-info-card">
            <div class="file-info-label">SHA-256 Hash</div>
            <div class="hash-display">{file_hash}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Analyze Button ──────────────────────────────────────────────────
    col_l, col_c, col_r = st.columns([1, 1, 1])
    with col_c:
        analyze_clicked = st.button(
            "🚀  Run Deepfake Analysis",
            use_container_width=True,
            type="primary",
        )

    if analyze_clicked:
        # Save uploaded file to temp location
        tmp_dir = tempfile.mkdtemp()
        tmp_path = os.path.join(tmp_dir, uploaded_file.name)
        with open(tmp_path, "wb") as f:
            f.write(file_bytes)

        try:
            from core.detector import DeepfakeDetector

            detector = DeepfakeDetector()

            # Progress bar with stages
            progress_bar = st.progress(0, text="Initializing analysis...")

            # Stage 1: Face Detection
            progress_bar.progress(10, text="🔍 Detecting faces...")
            time.sleep(0.3)

            if is_image:
                results = detector.analyze_image(tmp_path)
            else:
                results = detector.analyze_video(
                    tmp_path,
                    progress_callback=lambda p, msg: progress_bar.progress(
                        int(10 + p * 0.8), text=msg
                    ),
                )

            progress_bar.progress(95, text="📄 Generating report...")
            time.sleep(0.3)

            # Add metadata
            results["file_name"] = uploaded_file.name
            results["file_size_mb"] = round(file_size_mb, 2)
            results["file_hash"] = file_hash
            results["analysis_timestamp"] = datetime.now().isoformat()
            results["media_type"] = "video" if is_video else "image"

            progress_bar.progress(100, text="✅ Analysis complete!")
            time.sleep(0.5)
            progress_bar.empty()

            # Store results in session state
            st.session_state["latest_results"] = results

            # Also save to history
            if "history" not in st.session_state:
                st.session_state["history"] = []
            st.session_state["history"].insert(0, results)

            # Navigate to results
            st.success("Analysis complete! Redirecting to results...")
            time.sleep(1)
            st.switch_page("pages/2_results.py")

        except (ImportError, FileNotFoundError):
            st.error(
                "⚠️ **Model not loaded yet.** \n\n"
                "Place your trained model file (`efficientnet_deepfake.pth`) "
                "in the `backend/models/` folder and restart the app."
            )
            st.info(
                "💡 **For testing without a model**, the app will use random "
                "predictions. Run the Colab training notebook first to get "
                "real model weights."
            )

            # Demo mode — run with mock predictions
            progress_bar = st.progress(0, text="Running in DEMO mode...")

            from demo_mode import run_demo_analysis

            results = run_demo_analysis(tmp_path, is_video)
            results["file_name"] = uploaded_file.name
            results["file_size_mb"] = round(file_size_mb, 2)
            results["file_hash"] = file_hash
            results["analysis_timestamp"] = datetime.now().isoformat()
            results["media_type"] = "video" if is_video else "image"
            results["demo_mode"] = True

            progress_bar.progress(100, text="✅ Demo analysis complete!")
            time.sleep(0.5)
            progress_bar.empty()

            st.session_state["latest_results"] = results
            if "history" not in st.session_state:
                st.session_state["history"] = []
            st.session_state["history"].insert(0, results)

            st.success("Demo analysis complete! Redirecting to results...")
            time.sleep(1)
            st.switch_page("pages/2_results.py")

        except Exception as e:
            st.error(f"❌ Analysis failed: {str(e)}")
            st.exception(e)

        finally:
            # Clean up temp file
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
