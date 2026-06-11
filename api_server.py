import os
import shutil
import uuid
import sys
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

# Add src/pipeline to sys.path so main.py can import its local modules without relative imports
sys.path.append(str(Path(__file__).parent / "src" / "pipeline"))
from src.pipeline.main import process_video

app = FastAPI(title="CricAI Biomechanics API")

# Allow frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Directories
UPLOAD_DIR = Path("api_uploads")
OUTPUT_DIR = Path("api_outputs")
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# Mount the static outputs folder so the frontend can stream the annotated video
app.mount("/outputs", StaticFiles(directory="api_outputs"), name="outputs")

@app.post("/analyze-swing")
async def analyze_swing(file: UploadFile = File(...)):
    if not file.filename.endswith(('.mp4', '.mov', '.avi')):
        raise HTTPException(status_code=400, detail="Invalid file format. Please upload a video.")

    # Unique ID for this job to prevent filename collisions
    job_id = str(uuid.uuid4())[:8]
    safe_filename = f"{job_id}_{file.filename}"
    
    video_dir = UPLOAD_DIR / job_id
    video_dir.mkdir(exist_ok=True)
    video_path = video_dir / safe_filename
    
    try:
        # Save uploaded file
        with open(video_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        print(f"Processing {video_path.name}...")
        
        # Run the pipeline
        # process_video writes to output_base_dir / video_parent_dir_name / video_stem
        result = process_video(video_path, OUTPUT_DIR)
        
        if not result:
            raise HTTPException(status_code=500, detail="Pipeline failed to process video metadata.")
            
        if result.get("status") == "ACCEPTED":
            # The debug video is generated at OUTPUT_DIR / job_id / safe_stem / {safe_stem}_debug.mp4
            stem = video_path.stem
            debug_video_url = f"/outputs/{job_id}/{stem}/{stem}_debug.mp4"
            original_video_url = f"/outputs/{job_id}/{stem}/original.mp4" # We might need to copy the original here
            
            # Copy original video to output dir so it can be served too
            out_video_dir = OUTPUT_DIR / job_id / stem
            out_video_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(video_path, out_video_dir / "original.mp4")
            
            result["debug_video_url"] = debug_video_url
            result["original_video_url"] = original_video_url
            
        return JSONResponse(content=result)
        
    except Exception as e:
        print(f"Error processing video: {e}")
        raise HTTPException(status_code=500, detail=str(e))
