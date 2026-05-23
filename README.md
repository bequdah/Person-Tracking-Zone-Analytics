# Smart Person Tracking 🎥

A professional, high-performance Computer Vision dashboard for real-time person tracking and zone-based analytics. Built with **YOLOv8**, **ByteTrack**, and **Streamlit**, designed with a sleek, minimalist SaaS interface.

This application processes video feeds, detects individuals, assigns them unique persistent IDs, and logs when they enter or exit specific predefined zones.

## Features ✨

*   **SaaS-Style Dashboard**: A beautifully designed, minimalist Dark Red web interface that removes clutter and focuses purely on the video and analytics.
*   **Robust Object Detection**: Powered by state-of-the-art YOLOv8 (`yolov8s` model) for accurate person detection.
*   **High-Speed Tracking**: Utilizes ByteTrack to maintain consistent IDs across frames even with occlusions.
*   **Real-time Analytics**: See video tracking side-by-side with live metrics (Active Inside, Total Entries) and event logs.
*   **Event Logging**: Automatically exports timestamped entry and exit events to a structured JSON file.
*   **Ready out-of-the-box**: The model weights (`yolov8s.pt`), sample videos, and tracked results are all included in the repository.

## Included Files 📂
- `sample_people.mp4`: A raw sample video to test the system.
- `tracked_video.mp4`: The final output demonstrating the AI tracking and bounding boxes in action.
- `yolov8s.pt`: The pre-trained YOLOv8 small model weights.

## Installation ⚙️

1. Clone this repository:
   ```bash
   git clone https://github.com/bequdah/Person-Tracking-Zone-Analytics.git
   cd Person-Tracking-Zone-Analytics
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage 🚀

To launch the interactive web dashboard, run:
```bash
streamlit run app.py
```
This will open a browser window. Simply drag and drop your video file (or use the provided `sample_people.mp4`), and the system will automatically process the video and display the analytics in real-time.

![نتيجة التتبع (GIF)](output.gif)

## How it Works 🧠
1. **Detection**: Every frame is passed through the YOLOv8 network to locate bounding boxes for all persons.
2. **Tracking**: The tracking algorithm associates current detections with previous trajectories based on bounding box overlaps (ByteTrack).
3. **Logic**: The system checks if the center-bottom point of a person's bounding box falls inside the predefined zone.
4. **Logging**: If a person's ID appears in the zone, an `entry` event is logged. If they disappear for several frames, an `exit` event is logged.

## Technologies Used 🛠️
*   [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
*   [OpenCV](https://opencv.org/)
*   [ByteTrack](https://github.com/ifzhang/ByteTrack)
*   [Streamlit](https://streamlit.io/)
*   [Pandas](https://pandas.pydata.org/)
