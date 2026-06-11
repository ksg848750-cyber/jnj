import os
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pandas as pd
import shutil
from pathlib import Path
from tqdm import tqdm

# MediaPipe Pose Tasks API setup
base_options = python.BaseOptions(model_asset_path='pose_landmarker_full.task')
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    output_segmentation_masks=False)
detector = vision.PoseLandmarker.create_from_options(options)

# Thresholds
MIN_VISIBILITY = 0.5
MAX_FRAMES_TO_PROCESS = 30

def process_video(video_path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return "Rejected", 0.0, 0.0

    frame_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    
    separation_ratios = []
    z_diffs = []
    frame_count = 0

    while cap.isOpened() and frame_count < MAX_FRAMES_TO_PROCESS:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Create MediaPipe Image object
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        
        # Process the image
        detection_result = detector.detect(mp_image)
        
        if detection_result.pose_landmarks and len(detection_result.pose_landmarks) > 0:
            landmarks = detection_result.pose_landmarks[0]
            
            # left shoulder is 11, right shoulder is 12
            l_shoulder = landmarks[11]
            r_shoulder = landmarks[12]
            
            # check visibility exists, it's an optional float
            if l_shoulder.visibility and l_shoulder.visibility > MIN_VISIBILITY and r_shoulder.visibility and r_shoulder.visibility > MIN_VISIBILITY:
                # Horizontal separation (x is normalized to [0, 1])
                separation_ratio = abs(l_shoulder.x - r_shoulder.x)
                separation_ratios.append(separation_ratio)
                
                # Z depth difference
                z_diff = abs(l_shoulder.z - r_shoulder.z)
                z_diffs.append(z_diff)

        frame_count += 1

    cap.release()
    
    if not separation_ratios:
        return "Rejected", 0.0, 0.0
        
    avg_separation = sum(separation_ratios) / len(separation_ratios)
    avg_z_diff = sum(z_diffs) / len(z_diffs)
    
    if avg_z_diff > 0.30 or avg_separation < 0.010:
        classification = "Rejected"
    elif avg_z_diff < 0.22 and avg_separation > 0.010:
        classification = "Accepted"
    else:
        classification = "Borderline"
        
    return classification, avg_separation, avg_z_diff

def main():
    dataset_dir = Path("dataset")
    clean_dir = Path("dataset_clean")
    
    if not dataset_dir.exists():
        print(f"Directory {dataset_dir} does not exist.")
        return
        
    # Create clean dir if it doesn't exist
    clean_dir.mkdir(parents=True, exist_ok=True)
    
    results = []
    
    all_videos = list(dataset_dir.rglob("*.mp4"))
    print(f"Found {len(all_videos)} videos to process.")
    
    # Process videos with a progress bar
    for video_file in tqdm(all_videos, desc="Sorting Videos", unit="video"):
        player_name = video_file.parent.name
        
        classification, sep, z_diff = process_video(video_file)
        
        results.append({
            "player_name": player_name,
            "video_name": video_file.name,
            "shoulder_separation_ratio": round(sep, 4),
            "z_depth_diff": round(z_diff, 4),
            "classification": classification
        })
        
        # Copy to clean dataset if accepted
        if classification == "Accepted":
            target_player_dir = clean_dir / player_name
            target_player_dir.mkdir(parents=True, exist_ok=True)
            target_file = target_player_dir / video_file.name
            shutil.copy2(video_file, target_file)

    # Generate Report
    df = pd.DataFrame(results)
    report_path = "dataset_sort_report.csv"
    df.to_csv(report_path, index=False)
    print(f"\nReport saved to {report_path}")
    print("\nSummary:")
    if not df.empty:
        print(df['classification'].value_counts())
    else:
        print("No videos processed.")

if __name__ == "__main__":
    main()
