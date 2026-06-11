import cv2
import pandas as pd
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pathlib import Path
from tqdm import tqdm

def extract_pose_landmarks(video_path: Path, output_dir: Path, model_asset_path: str = 'pose_landmarker_full.task'):
    """
    Extracts 3D pose landmarks for every frame of the video.
    Saves to raw_landmarks.parquet.
    """
    out_file = output_dir / "raw_landmarks.parquet"
    if out_file.exists():
        return pd.read_parquet(out_file)

    base_options = python.BaseOptions(model_asset_path=model_asset_path)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        output_segmentation_masks=False)
    
    detector = vision.PoseLandmarker.create_from_options(options)
    
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    all_landmarks = []
    frame_idx = 0
    
    pbar = tqdm(total=total_frames, desc=f"Pose: {video_path.name}", leave=False, unit="frame")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        timestamp_ms = int((frame_idx / fps) * 1000) if fps > 0 else 0
        
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        
        detection_result = detector.detect(mp_image)
        
        frame_data = {
            "frame": frame_idx,
            "timestamp_ms": timestamp_ms
        }
        
        if detection_result.pose_landmarks and len(detection_result.pose_landmarks) > 0:
            landmarks = detection_result.pose_landmarks[0]
            for i, lm in enumerate(landmarks):
                frame_data[f"x_{i}"] = lm.x
                frame_data[f"y_{i}"] = lm.y
                frame_data[f"z_{i}"] = lm.z
                frame_data[f"v_{i}"] = lm.visibility if lm.visibility is not None else 0.0
        else:
            # Fill with NaNs if no pose detected
            for i in range(33):
                frame_data[f"x_{i}"] = None
                frame_data[f"y_{i}"] = None
                frame_data[f"z_{i}"] = None
                frame_data[f"v_{i}"] = 0.0
                
        all_landmarks.append(frame_data)
        frame_idx += 1
        pbar.update(1)
        
    pbar.close()
    cap.release()
    
    df = pd.DataFrame(all_landmarks)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / "raw_landmarks.parquet"
    df.to_parquet(out_file, index=False)
    
    return df
