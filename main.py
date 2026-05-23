import argparse
import sys
import cv2
import json
import logging
from tracker import PersonTracker

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def parse_args():
    parser = argparse.ArgumentParser(description="Person Tracking & Zone Analytics CLI")
    parser.add_argument("--video", type=str, required=True, help="Path to the input video file")
    parser.add_argument("--output", type=str, default="tracked_video.mp4", help="Path to save the output video")
    parser.add_argument("--logs", type=str, default="tracking_logs.json", help="Path to save the JSON logs")
    parser.add_argument("--model", type=str, default="yolov8s.pt", help="YOLOv8 model weights path")
    parser.add_argument("--tracker", type=str, choices=["bytetrack", "deepsort"], default="bytetrack", help="Tracking algorithm")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold for detection")
    
    # Zone selection arguments
    parser.add_argument("--zone", type=str, choices=["full", "bottom", "right"], default="full", help="Predefined zone type")
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Define zone polygon based on selection
    zone_polygon = None
    if args.zone == "bottom":
        zone_polygon = [[0.0, 0.5], [1.0, 0.5], [1.0, 1.0], [0.0, 1.0]]
    elif args.zone == "right":
        zone_polygon = [[0.5, 0.0], [1.0, 0.0], [1.0, 1.0], [0.5, 1.0]]
        
    logging.info(f"Initializing Person Tracker using model: {args.model}")
    logging.info(f"Tracker: {args.tracker.upper()} | Confidence Threshold: {args.conf}")
    
    tracker = PersonTracker(model_path=args.model, log_path=args.logs)
    
    # Setup Video Writer
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        logging.error(f"Cannot open video file: {args.video}")
        sys.exit(1)
        
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_writer = cv2.VideoWriter(args.output, fourcc, fps if fps > 0 else 30.0, (width, height))
    
    logging.info(f"Processing video: {args.video}")
    logging.info("Press 'q' in the window to stop early (if GUI is available).")
    
    generator = tracker.process_video_gen(
        video_path=args.video,
        zone_polygon=zone_polygon,
        conf_threshold=args.conf,
        tracker_type=args.tracker
    )
    
    for frame, progress, logs, active_count in generator:
        if frame is not None:
            out_writer.write(frame)
            
            # Print progress every 10%
            if int(progress * 100) % 10 == 0:
                logging.info(f"Progress: {int(progress * 100)}% - Active Persons: {active_count}")
    
    out_writer.release()
    logging.info(f"Processing complete! Video saved to: {args.output}")
    logging.info(f"Event logs saved to: {args.logs}")

if __name__ == "__main__":
    main()
