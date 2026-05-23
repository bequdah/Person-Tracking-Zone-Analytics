import json
import os
from datetime import datetime

class ZoneLogger:
    def __init__(self, output_path="tracking_logs.json"):
        self.output_path = output_path
        self.logs = []

    def log_event(self, person_id, event_type, frame_number, video_time_sec):
        """
        Logs an entry or exit event.
        :param person_id: ID of the tracked person
        :param event_type: 'entry' or 'exit'
        :param frame_number: The frame number in the video
        :param video_time_sec: The time in seconds from the start of the video
        """
        timestamp = datetime.now().isoformat()
        
        # Format video time as HH:MM:SS
        minutes = int(video_time_sec // 60)
        seconds = int(video_time_sec % 60)
        milliseconds = int((video_time_sec - int(video_time_sec)) * 1000)
        video_time_str = f"{minutes:02d}:{seconds:02d}.{milliseconds:03d}"

        log_entry = {
            "timestamp": timestamp,
            "video_time_sec": round(video_time_sec, 2),
            "video_time_str": video_time_str,
            "frame_number": frame_number,
            "event": event_type,
            "person_id": int(person_id)
        }
        self.logs.append(log_entry)
        print(f"[LOG] {event_type.upper()} - Person ID: {person_id} at {video_time_str} (Frame {frame_number})")

    def save_logs(self):
        """Saves the logged events to a JSON file."""
        try:
            with open(self.output_path, "w", encoding="utf-8") as f:
                json.dump(self.logs, f, indent=4)
            print(f"[INFO] Logs successfully saved to {self.output_path}")
        except Exception as e:
            print(f"[ERROR] Failed to save logs: {e}")

    def get_logs(self):
        """Returns the in-memory log list."""
        return self.logs

    def clear(self):
        """Clears the in-memory logs."""
        self.logs = []
