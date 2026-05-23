import streamlit as st
import tempfile
import os
import cv2
import pandas as pd
import json
from tracker import PersonTracker

# -----------------------------------------
# Page Configuration & CSS
# -----------------------------------------
st.set_page_config(
    page_title="Zone Analytics Dashboard",
    page_icon="🎥",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Hide sidebar and main menu completely for a clean look
st.markdown("""
<style>
    /* Hide default elements */
    #MainMenu {visibility: hidden;}
    [data-testid="collapsedControl"] {display: none;}
    header {visibility: hidden;}
    
    /* Dark Red Background */
    .stApp {
        background-color: #8B0000 !important; /* Dark Red */
        background-image: linear-gradient(315deg, #4a0000 0%, #8B0000 74%) !important;
    }
    
    /* Clean layout styling */
    .title-text {
        text-align: center;
        font-weight: 900;
        font-size: 3.5rem;
        margin-bottom: 0.5rem;
        color: #ffffff;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    
    .desc-text {
        text-align: center;
        font-size: 1.3rem;
        color: #ffffff;
        opacity: 0.9;
        margin-bottom: 3rem;
    }
    
    /* Completely hide the dark grey box and text from the uploader */
    [data-testid="stFileUploader"] {
        background-color: transparent;
    }
    
    [data-testid="stFileUploadDropzone"] {
        background-color: transparent;
        border: none;
        display: flex;
        justify-content: center;
        align-items: center;
    }
    
    /* Hide the cloud icon, 'Drag and drop file here' text, and limit text */
    [data-testid="stFileUploadDropzone"] > div > svg { display: none; }
    [data-testid="stFileUploadDropzone"] > div > div { display: none; }
    [data-testid="stFileUploadDropzone"] > div > small { display: none; }
    
    /* Style the actual 'Browse files' button to look like a giant custom upload button */
    [data-testid="stFileUploadDropzone"] button {
        background-color: white !important;
        color: #8B0000 !important;
        font-weight: bold !important;
        font-size: 1.5rem !important;
        padding: 1rem 3rem !important;
        border-radius: 50px !important;
        border: none !important;
        box-shadow: 0 10px 20px rgba(0, 0, 0, 0.2) !important;
        transition: transform 0.2s ease !important;
        width: auto !important;
    }
    
    [data-testid="stFileUploadDropzone"] button:hover {
        transform: scale(1.05) !important;
        box-shadow: 0 15px 25px rgba(0, 0, 0, 0.3) !important;
    }
    
    /* Metric Cards */
    div[data-testid="metric-container"] {
        background-color: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.3);
        padding: 1.5rem;
        border-radius: 15px;
        color: white !important;
    }
    
    label[data-testid="stMetricLabel"] {
        color: white !important;
    }
    
    div[data-testid="stMetricValue"] {
        color: white !important;
    }
    
    /* Change text color of general text */
    p, h1, h2, h3 {
        color: #ffffff !important;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------
# Main Application Area
# -----------------------------------------
st.markdown('<div class="title-text">Smart Person Tracking</div>', unsafe_allow_html=True)
st.markdown('<div class="desc-text">Upload a video to automatically track individuals and monitor when they enter or exit the zone.</div>', unsafe_allow_html=True)

# Hidden default configurations (Simplifying the UI for the user)
model_file = "yolov8s.pt"
tracker_type = "bytetrack"
conf_threshold = 0.60
zone_polygon = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]] # Full Frame

# Initialize Session States
if "logs" not in st.session_state:
    st.session_state.logs = []
if "processed_video_path" not in st.session_state:
    st.session_state.processed_video_path = None

# Upload Section (Centered and styled)
col_spacer1, col_upload, col_spacer2 = st.columns([1, 2, 1])
with col_upload:
    uploaded_file = st.file_uploader("Drop your video here to start tracking", type=["mp4", "avi", "mov"], label_visibility="collapsed")

st.markdown("<br>", unsafe_allow_html=True)

if uploaded_file is not None:
    # Save uploaded file
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tfile.write(uploaded_file.read())
    tfile.close()
    video_path = tfile.name

    # Layout: Video on left, Stats on right
    col_video, col_stats = st.columns([2, 1])

    with col_video:
        video_placeholder = st.empty()
        
        # Display the first frame as a preview
        cap_preview = cv2.VideoCapture(video_path)
        ret, frame = cap_preview.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            video_placeholder.image(frame_rgb, channels="RGB", width="stretch")
        cap_preview.release()
        
        start_btn = st.button("Analyze Video Now", type="primary", use_container_width=True)

    with col_stats:
        m1, m2 = st.columns(2)
        with m1:
            active_placeholder = st.empty()
            active_placeholder.metric(label="Active Inside", value="0")
        with m2:
            total_placeholder = st.empty()
            total_placeholder.metric(label="Total Entries", value="0")
            
        st.markdown("<br>", unsafe_allow_html=True)
        table_placeholder = st.empty()
        table_placeholder.info("Activity logs will appear here during analysis...")

    if start_btn:
        st.session_state.logs = []
        tracker = PersonTracker(model_path=model_file, log_path="tracking_logs.json")
        
        # Setup Video Writer
        cap_orig = cv2.VideoCapture(video_path)
        orig_width = int(cap_orig.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_height = int(cap_orig.get(cv2.CAP_PROP_FRAME_HEIGHT))
        orig_fps = cap_orig.get(cv2.CAP_PROP_FPS)
        cap_orig.release()
        
        out_temp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        out_path = out_temp.name
        out_temp.close()
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_writer = cv2.VideoWriter(out_path, fourcc, orig_fps if orig_fps > 0 else 30.0, (orig_width, orig_height))

        progress_bar = st.progress(0.0)

        # Run Tracking Generator
        generator = tracker.process_video_gen(
            video_path=video_path,
            zone_polygon=zone_polygon,
            conf_threshold=conf_threshold,
            tracker_type=tracker_type
        )

        for frame, progress, logs, active_count in generator:
            if frame is not None:
                out_writer.write(frame)
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Update Video
                video_placeholder.image(frame_rgb, channels="RGB", width="stretch")

                # Update Metrics
                total_entries = sum(1 for log in logs if log["event"] == "entry")
                active_placeholder.metric(label="Active Inside", value=active_count)
                total_placeholder.metric(label="Total Entries", value=total_entries)

                # Update Table
                if logs:
                    df = pd.DataFrame(logs)[["video_time_str", "person_id", "event"]]
                    df.columns = ["Time", "ID", "Event"]
                    df["Event"] = df["Event"].map({"entry": "Entry", "exit": "Exit"})
                    table_placeholder.dataframe(df.tail(8), hide_index=True, use_container_width=True)

                # Update Progress
                progress_bar.progress(progress)

        out_writer.release()
        st.session_state.processed_video_path = out_path
        st.session_state.logs = logs

        progress_bar.progress(1.0)
        st.success("Analysis Completed!")

        try:
            os.remove(video_path)
        except Exception:
            pass

    # --- Export Results State ---
    if st.session_state.logs:
        st.markdown("<hr>", unsafe_allow_html=True)
        dl_col1, dl_col2, dl_col3 = st.columns([1, 1, 2])
        
        with dl_col1:
            json_logs = json.dumps(st.session_state.logs, indent=4)
            st.download_button(
                label="Download Logs (.json)",
                data=json_logs,
                file_name="zone_logs.json",
                mime="application/json",
                use_container_width=True
            )

        with dl_col2:
            if st.session_state.processed_video_path and os.path.exists(st.session_state.processed_video_path):
                with open(st.session_state.processed_video_path, "rb") as file:
                    st.download_button(
                        label="Download Video (.mp4)",
                        data=file,
                        file_name="tracked_video.mp4",
                        mime="video/mp4",
                        use_container_width=True
                    )
