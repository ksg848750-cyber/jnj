import cv2
import json
from pathlib import Path

def validate_and_extract_metadata(video_path: Path, output_dir: Path):
    """
    Extracts metadata from a video and validates its basic properties.
    Saves the metadata as video_metadata.json in the output directory.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
        
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    cap.release()
    
    duration = total_frames / fps if fps > 0 else 0
    
    metadata = {
        "video_name": video_path.name,
        "fps": fps,
        "total_frames": total_frames,
        "resolution": {"width": width, "height": height},
        "duration_seconds": round(duration, 3),
        "is_valid": total_frames > 0 and fps > 0
    }
    
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / "video_metadata.json"
    with open(out_file, "w") as f:
        json.dump(metadata, f, indent=4)
        
    return metadata
