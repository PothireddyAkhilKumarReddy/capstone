# 🛡️ PoseTrust — Deepfake Detection Platform

**Explainable Audio-Visual Deepfake Detection Using Whole-Body Pose Dynamics for Forensic Video Authentication**

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Add Trained Model
Place `efficientnet_deepfake.pth` in `backend/models/`.

### 3. Run the App
```bash
cd frontend
streamlit run app.py
```

The app will open at `http://localhost:8501`.

## Features
- 📸 **Image & Video** upload and analysis
- 🧠 **EfficientNet-B0** deepfake classification
- 🔥 **GradCAM** explainability heatmaps
- 📈 **Frame-by-frame** timeline analysis for videos
- 🔒 **SHA-256** chain-of-custody hashing
- 📄 **Forensic report** download (JSON/PDF)
- 🎨 **Professional dark theme** UI

## Project Structure
```
capstone/
├── frontend/           # Streamlit web application
│   ├── app.py          # Main page
│   ├── pages/          # Multi-page app
│   └── demo_mode.py    # Demo mode (no model needed)
├── backend/            # ML pipeline
│   ├── core/           # Detection modules
│   └── models/         # Trained model weights
├── dd/                 # Reference materials
└── requirements.txt    # All dependencies
```

## Team
KL University, Department of CSE — Capstone Project 2026
