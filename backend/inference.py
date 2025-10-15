import torch
import torch.nn as nn
import cv2
import librosa
import numpy as np
import json
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

class MultimodalDeceptionModel(nn.Module):
    def __init__(self, audio_dim=26, visual_dim=512, hidden_dim=256):
        super(MultimodalDeceptionModel, self).__init__()
        
        # Audio processing with batch normalization
        self.audio_net = nn.Sequential(
            nn.Linear(audio_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU()
        )
        
        # Visual processing with batch normalization
        self.visual_net = nn.Sequential(
            nn.Linear(visual_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU()
        )
        
        # Fusion layer with more capacity
        fusion_input_dim = 64 + 128
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )
    
    def forward(self, audio_feat, visual_feat):
        audio_out = self.audio_net(audio_feat)
        visual_out = self.visual_net(visual_feat)
        
        # Concatenate features
        combined = torch.cat([audio_out, visual_out], dim=1)
        output = self.fusion(combined)
        return output

def extract_audio_features(video_path, duration=30):
    """Extract MFCC features from video audio"""
    try:
        y, sr = librosa.load(str(video_path), duration=duration, sr=22050)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=26)
        mfccs_mean = np.mean(mfccs, axis=1)
        return mfccs_mean
    except Exception as e:
        print(f"Error extracting audio: {e}")
        return np.zeros(26)

def extract_visual_features(video_path, num_frames=10):
    """Extract visual features from video frames"""
    try:
        cap = cv2.VideoCapture(str(video_path))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if frame_count == 0:
            cap.release()
            return np.zeros(512)
        
        frame_indices = np.linspace(0, frame_count - 1, num_frames, dtype=int)
        features = []
        
        for frame_idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            
            if ret:
                frame = cv2.resize(frame, (224, 224))
                frame = frame.astype(np.float32) / 255.0
                
                frame_feat = np.mean(frame.reshape(-1, 3), axis=0)
                spatial_feat = np.std(frame, axis=(0, 1))
                
                combined_feat = np.concatenate([frame_feat, spatial_feat])
                features.append(combined_feat)
        
        cap.release()
        
        if len(features) == 0:
            return np.zeros(512)
        
        avg_features = np.mean(features, axis=0)
        padded = np.zeros(512)
        padded[:len(avg_features)] = avg_features
        
        return padded
        
    except Exception as e:
        print(f"Error extracting visual: {e}")
        return np.zeros(512)

class DeceptionDetector:
    def __init__(self, model_path='/app/backend/deception_model.pth'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = MultimodalDeceptionModel()
        
        # Load model
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Load normalization stats
        try:
            import json
            with open('/app/backend/feature_stats.json', 'r') as f:
                stats = json.load(f)
                self.audio_mean = np.array(stats['audio_mean'])
                self.audio_std = np.array(stats['audio_std']) + 1e-8
                self.visual_mean = np.array(stats['visual_mean'])
                self.visual_std = np.array(stats['visual_std']) + 1e-8
        except Exception as e:
            print(f"Warning: Could not load normalization stats, using defaults: {e}")
            self.audio_mean = np.zeros(26)
            self.audio_std = np.ones(26)
            self.visual_mean = np.zeros(512)
            self.visual_std = np.ones(512)
        
        print(f"Model loaded successfully. Accuracy: {checkpoint.get('accuracy', 'N/A')}")
    
    def predict(self, video_path):
        """Predict if video is deceptive or truthful"""
        # Extract features
        audio_feat = extract_audio_features(video_path)
        visual_feat = extract_visual_features(video_path)
        
        # Normalize features
        audio_feat = (audio_feat - self.audio_mean) / self.audio_std
        visual_feat = (visual_feat - self.visual_mean) / self.visual_std
        
        # Convert to tensors
        audio_tensor = torch.FloatTensor(audio_feat).unsqueeze(0).to(self.device)
        visual_tensor = torch.FloatTensor(visual_feat).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(audio_tensor, visual_tensor)
            probs = torch.softmax(outputs, dim=1)
            pred = torch.argmax(outputs, dim=1).item()
        
        deceptive_prob = probs[0][0].item()
        truthful_prob = probs[0][1].item()
        
        result = {
            'prediction': 'Truthful' if pred == 1 else 'Deceptive',
            'confidence': max(deceptive_prob, truthful_prob),
            'deceptive_probability': deceptive_prob,
            'truthful_probability': truthful_prob
        }
        
        return result

if __name__ == '__main__':
    # Test the detector
    detector = DeceptionDetector()
    test_video = '/app/backend/dataset/Real-life_Deception_Detection_2016/Clips/Deceptive/trial_lie_001.mp4'
    result = detector.predict(test_video)
    print(f"Result: {result}")
