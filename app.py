# app.py
import utils.transport
import utils.session
import streamlit as st
import os
from pathlib import Path
import time
from detect_stream import detect_stream

# Create necessary folders
Path("inputs").mkdir(exist_ok=True)
Path("outputs").mkdir(exist_ok=True)

uploaded_video_path = "inputs/uploaded_video.mp4"
output_path = "outputs/output_video.mp4"
cctv_output_path = "outputs/cctv_output.mp4"

# Streamlit Page Setup
st.set_page_config(page_title="🚦 Live Lane Detection", layout="wide")

# Custom CSS
st.markdown("""
    <style>
    body {
        background-color: #0d1b2a;
        color: #e0e1dd;
    }
    .stApp {
        background-color: #0d1b2a;
        color: #e0e1dd;
    }
    .css-18ni7ap {
        background-color: #1b263b;
        border-radius: 10px;
        padding: 10px;
    }
    .stButton>button {
        background-color: #1b98e0;
        color: white;
        border-radius: 8px;
        padding: 0.5em 1.5em;
        border: none;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #247ba0;
        transition: 0.3s;
    }
    </style>
""", unsafe_allow_html=True)

# Page Title
st.markdown("<h1 style='text-align:center;'>🚦 Real-Time Lane Detection Dashboard</h1>", unsafe_allow_html=True)
st.markdown("---")

# Tabs Setup
tab1, tab2, tab3, tab4 = st.tabs([
    "📤 Upload & Detect Video",
    "📺 CCTV Live Stream (RTSP)",
    "💾 Saved Detections",
    "💬 Feedback & Help"
])

# ==== TAB 1 ====
with tab1:
    st.subheader("📤 Upload a video file for lane detection")
    uploaded_file = st.file_uploader("🎥 Choose a video", type=["mp4"])

    if uploaded_file:
        with open(uploaded_video_path, "wb") as f:
            f.write(uploaded_file.read())
        st.success("✅ Video uploaded successfully!")
        st.video(uploaded_video_path)

    if st.button("🚀 Start Lane Detection", key="video_process"):
        if not uploaded_file:
            st.warning("⚠️ Please upload a video first.")
        else:
            stframe = st.empty()
            progress_text = st.empty()
            st.info("⏳ Detecting lanes... Please wait.")

            for frame, prog in detect_stream(uploaded_video_path, output_path):
                if frame is None:
                    st.error("❌ Detection failed. Try another video or check logs.")
                    break
                stframe.image(frame, channels="BGR")
                progress_text.markdown(f"**Progress:** {prog}")

            st.success("✅ Lane detection completed!")

    # Download Processed Video
    if Path(output_path).exists():
        with open(output_path, "rb") as f:
            video_data = f.read()
        if st.button("📥 Download Processed Video"):
            progress_bar = st.progress(0)
            for i in range(100):
                time.sleep(0.01)
                progress_bar.progress(i + 1)
            st.download_button("💾 Save Detected Video", data=video_data,
                               file_name="lane_detected_output.mp4", mime="video/mp4")

# ==== TAB 2 ====
with tab2:
    st.subheader("📡 RTSP Stream Lane Detection (CCTV)")
    st.warning("⚠️ RTSP stream is being simulated. Ensure your stream is running.")

    rtsp_url = st.text_input("🔗 RTSP Stream URL", value="rtsp://localhost:8554/mystream")

    start_rtsp = st.checkbox("▶️ Start RTSP Stream Detection")
    if start_rtsp:
        from detect_rtsp_stream import detect_rtsp
        st.info("📡 RTSP Stream Detection Running...")
        stframe = st.empty()
        progress_text = st.empty()

        for frame, info in detect_rtsp(rtsp_url):
            if frame is None:
                st.error(info)
                break
            stframe.image(frame, channels="BGR")
            progress_text.markdown(f"**{info}**")

        st.success("✅ RTSP Stream Ended")

# ==== TAB 3 ====
with tab3:
    st.subheader("📂 Previously Saved Detections")
    files = sorted(Path("outputs").glob("*.mp4"), key=os.path.getmtime, reverse=True)
    if files:
        for file in files:
            st.markdown(f"📹 **{file.name}**")
            st.video(str(file))
            with open(file, "rb") as f:
                st.download_button("⬇️ Download", data=f.read(), file_name=file.name, mime="video/mp4")
            st.markdown("---")
    else:
        st.info("📭 No saved detections found.")

# ==== TAB 4 ====
with tab4:
    st.subheader("💬 Share Your Feedback")
    feedback = st.text_area("📝 What would you like to share with us?")
    contact = st.text_input("📧 Your email (optional)")

    if st.button("📨 Submit Feedback"):
        with open("feedback.txt", "a") as f:
            f.write(f"Feedback: {feedback}\nEmail: {contact or 'N/A'}\n---\n")
        st.success("🙏 Thanks for your feedback!")

    st.markdown("---")
    st.subheader("❓ Need Help?")
    st.markdown("""
    ### 🔧 Common Issues & Fixes
    - 🎥 *Video not processing?* Make sure it's an MP4 file and not corrupted.
    - 📁 *Model not loading?* Ensure the model file `models/yolov8-seg.pt` exists.
    - 🐍 *App not responding?* Restart Streamlit or check your terminal logs.

    ### 📬 Still Stuck?
    Reach out to us at **lane.support@example.com**
    """)
