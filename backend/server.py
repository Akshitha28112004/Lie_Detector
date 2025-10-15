from fastapi import FastAPI, APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
from pathlib import Path
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional
import uuid
from datetime import datetime, timezone
import shutil
import torch
from inference import DeceptionDetector

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

# MongoDB connection
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

# Create the main app without a prefix
app = FastAPI()

# Create a router with the /api prefix
api_router = APIRouter(prefix="/api")

# Initialize model
try:
    detector = DeceptionDetector('/app/backend/deception_model.pth')
    print("✓ Deception detector loaded successfully")
except Exception as e:
    print(f"Warning: Could not load model: {e}")
    detector = None

# Define Models
class ReasoningDetail(BaseModel):
    verdict: str
    confidence_level: str
    audio_indicators: List[str]
    visual_indicators: List[str]
    summary: str

class AnalysisResult(BaseModel):
    model_config = ConfigDict(extra="ignore")
    
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    filename: str
    prediction: str
    confidence: float
    deceptive_probability: float
    truthful_probability: float
    reasoning: Optional[ReasoningDetail] = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

# Routes
@api_router.get("/")
async def root():
    return {"message": "Lie Detector API", "status": "ready"}

@api_router.post("/analyze", response_model=AnalysisResult)
async def analyze_video(file: UploadFile = File(...)):
    """Analyze uploaded video for deception detection"""
    if detector is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if not file.filename.endswith(('.mp4', '.avi', '.mov')):
        raise HTTPException(status_code=400, detail="Only video files (.mp4, .avi, .mov) are supported")
    
    # Save uploaded file temporarily
    upload_dir = Path('/app/backend/uploads')
    upload_dir.mkdir(exist_ok=True)
    
    file_id = str(uuid.uuid4())
    file_path = upload_dir / f"{file_id}_{file.filename}"
    
    try:
        with open(file_path, 'wb') as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Analyze video
        result = detector.predict(str(file_path))
        
        # Create analysis result
        analysis = AnalysisResult(
            filename=file.filename,
            prediction=result['prediction'],
            confidence=result['confidence'],
            deceptive_probability=result['deceptive_probability'],
            truthful_probability=result['truthful_probability'],
            reasoning=ReasoningDetail(**result['reasoning']) if 'reasoning' in result else None
        )
        
        # Save to database
        doc = analysis.model_dump()
        doc['timestamp'] = doc['timestamp'].isoformat()
        await db.analyses.insert_one(doc)
        
        # Clean up
        file_path.unlink()
        
        return analysis
        
    except Exception as e:
        # Clean up on error
        if file_path.exists():
            file_path.unlink()
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

@api_router.get("/history", response_model=List[AnalysisResult])
async def get_history():
    """Get analysis history"""
    analyses = await db.analyses.find({}, {"_id": 0}).sort("timestamp", -1).limit(50).to_list(50)
    
    for analysis in analyses:
        if isinstance(analysis['timestamp'], str):
            analysis['timestamp'] = datetime.fromisoformat(analysis['timestamp'])
    
    return analyses

@api_router.get("/stats")
async def get_stats():
    """Get analysis statistics"""
    total = await db.analyses.count_documents({})
    deceptive = await db.analyses.count_documents({"prediction": "Deceptive"})
    truthful = await db.analyses.count_documents({"prediction": "Truthful"})
    
    return {
        "total_analyses": total,
        "deceptive_count": deceptive,
        "truthful_count": truthful
    }

# Include the router in the main app
app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()
