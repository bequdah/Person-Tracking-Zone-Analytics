import cv2
import numpy as np
from ultralytics import YOLO
from logger import ZoneLogger

class PersonTracker:
    def __init__(self, model_path="yolov8n.pt", log_path="tracking_logs.json"):
        # Load YOLOv8 model
        self.model = YOLO(model_path)
        self.logger = ZoneLogger(output_path=log_path)
        self.max_unseen_frames = 15  # Grace period for occlusion (~0.5s at 30fps)

    def process_video_gen(self, video_path, zone_polygon=None, conf_threshold=0.3, tracker_type="bytetrack"):
        """
        Generator to process video frame by frame.
        Yields: (processed_frame, progress_percentage, logs_list, active_count)
        """
        self.logger.clear()
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[ERROR] Could not open video file: {video_path}")
            return

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30.0

        # Initialize DeepSORT if selected
        deepsort_tracker = None
        if tracker_type == "deepsort":
            from deep_sort_realtime.deepsort_tracker import DeepSort
            # max_age specifies max frames to keep a track active without detection
            deepsort_tracker = DeepSort(
                max_age=30,
                n_init=3,
                nms_max_overlap=1.0,
                max_cosine_distance=0.3,
                nn_budget=None,
                embedder="mobilenet",
                half=False,
                bgr=True,
                embedder_gpu=False
            )

        # active_persons dictionary: person_id -> last_seen_frame_number
        active_persons = {}
        frame_num = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_num += 1
            video_time_sec = frame_num / fps
            height, width, _ = frame.shape

            # Draw zone polygon if defined, otherwise zone is the entire frame
            zone_color = (0, 0, 255)  # Red default (no active target in zone)
            if zone_polygon is not None:
                # Convert normalized polygon coordinates [0, 1] to absolute pixel coordinates
                pts = np.array([[int(p[0] * width), int(p[1] * height)] for p in zone_polygon], np.int32)
                pts = pts.reshape((-1, 1, 2))
            else:
                pts = None

            current_frame_ids = []
            detected_boxes = []

            if tracker_type == "bytetrack":
                # Run YOLOv8 built-in tracking
                # classes=[0] tracks only 'person'
                results = self.model.track(
                    source=frame,
                    persist=True,
                    classes=[0],
                    conf=conf_threshold,
                    tracker="bytetrack.yaml",
                    verbose=False
                )

                if results and results[0].boxes is not None and results[0].boxes.id is not None:
                    boxes = results[0].boxes
                    xyxy = boxes.xyxy.cpu().numpy()
                    ids = boxes.id.int().cpu().numpy()
                    confs = boxes.conf.cpu().numpy()

                    for box, track_id, conf in zip(xyxy, ids, confs):
                        x1, y1, x2, y2 = map(int, box)
                        
                        # Determine tracking point (bottom center of the bounding box - feet level)
                        cx = int((x1 + x2) / 2)
                        cy = int(y2)

                        # Check if tracking point is inside the zone
                        is_inside = True
                        if zone_polygon is not None and pts is not None:
                            dist = cv2.pointPolygonTest(pts, (cx, cy), False)
                            is_inside = (dist >= 0)

                        if is_inside:
                            current_frame_ids.append(track_id)
                            detected_boxes.append((x1, y1, x2, y2, track_id, conf))
            
            elif tracker_type == "deepsort" and deepsort_tracker is not None:
                # Run standard YOLOv8 detection (no tracking)
                results = self.model(
                    source=frame,
                    conf=conf_threshold,
                    classes=[0],
                    verbose=False
                )

                detections = []
                if results and results[0].boxes is not None:
                    boxes = results[0].boxes
                    xyxy = boxes.xyxy.cpu().numpy()
                    confs = boxes.conf.cpu().numpy()

                    for box, conf in zip(xyxy, confs):
                        x1, y1, x2, y2 = map(int, box)
                        w = x2 - x1
                        h = y2 - y1
                        # deep-sort-realtime expectations: [([x, y, w, h], confidence, class_name)]
                        detections.append(([x1, y1, w, h], conf, "person"))

                # Update tracks
                tracks = deepsort_tracker.update_tracks(detections, frame=frame)

                for track in tracks:
                    if not track.is_confirmed():
                        continue
                    
                    # Convert string track_id to int if possible
                    track_id_raw = track.track_id
                    try:
                        track_id = int(track_id_raw)
                    except ValueError:
                        track_id = hash(track_id_raw) % 10000  # fallback to unique int

                    l, t, r, b = map(int, track.to_ltrb())
                    conf = track.get_det_conf()
                    if conf is None:
                        conf = 1.0

                    # Determine tracking point (feet level)
                    cx = int((l + r) / 2)
                    cy = int(b)

                    # Check if tracking point is inside the zone
                    is_inside = True
                    if zone_polygon is not None and pts is not None:
                        dist = cv2.pointPolygonTest(pts, (cx, cy), False)
                        is_inside = (dist >= 0)

                    if is_inside:
                        current_frame_ids.append(track_id)
                        detected_boxes.append((l, t, r, b, track_id, conf))

            # Change zone color to green if there is anyone inside
            if len(current_frame_ids) > 0:
                zone_color = (0, 255, 0)  # Green

            # Draw the zone boundaries on the frame
            if pts is not None:
                cv2.polylines(frame, [pts], isClosed=True, color=zone_color, thickness=3)
                # Draw semi-transparent zone fill
                overlay = frame.copy()
                cv2.fillPoly(overlay, [pts], zone_color)
                cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)

            # Draw bounding boxes and labels for active targets
            for (x1, y1, x2, y2, track_id, conf) in detected_boxes:
                # Premium style bounding box: rounded corners or clean sleek line
                # Draw main rectangle
                cv2.rectangle(frame, (x1, y1), (x2, y2), zone_color, 2)
                
                # Draw a sleek track ID tag
                label = f"Person #{track_id} ({conf:.2f})"
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                
                # Draw label background
                cv2.rectangle(frame, (x1, y1 - 22), (x1 + w + 10, y1), zone_color, -1)
                # Draw label text
                cv2.putText(frame, label, (x1 + 5, y1 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                
                # Draw target point indicator (feet level)
                cx = int((x1 + x2) / 2)
                cv2.circle(frame, (cx, y2), 5, (255, 255, 0), -1)

            # Manage entries
            for track_id in current_frame_ids:
                if track_id not in active_persons:
                    # Log entry
                    self.logger.log_event(track_id, "entry", frame_num, video_time_sec)
                active_persons[track_id] = frame_num

            # Manage exits (check which active persons have disappeared)
            exited_ids = []
            for track_id, last_seen_frame in active_persons.items():
                # If they haven't been seen in this frame, and the gap exceeds threshold
                if track_id not in current_frame_ids:
                    if frame_num - last_seen_frame > self.max_unseen_frames:
                        # Log exit at the last frame they were seen
                        last_seen_time = last_seen_frame / fps
                        self.logger.log_event(track_id, "exit", last_seen_frame, last_seen_time)
                        exited_ids.append(track_id)

            for track_id in exited_ids:
                del active_persons[track_id]

            # Yield frame data for UI
            progress = (frame_num / total_frames) if total_frames > 0 else 0.0
            yield frame, progress, self.logger.get_logs(), len(active_persons)

        # Clear remaining active persons as exit events at the end of the video
        for track_id, last_seen_frame in active_persons.items():
            last_seen_time = last_seen_frame / fps
            self.logger.log_event(track_id, "exit", last_seen_frame, last_seen_time)

        self.logger.save_logs()
        cap.release()
        
        # Yield final update
        yield None, 1.0, self.logger.get_logs(), 0
