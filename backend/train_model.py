import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import cv2
import librosa
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import json
import warnings
warnings.filterwarnings('ignore')

class DeceptionDataset(Dataset):
    def __init__(self, video_paths, labels, audio_features, visual_features):
        self.video_paths = video_paths
        self.labels = labels
        self.audio_features = audio_features
        self.visual_features = visual_features
    
    def __len__(self):
        return len(self.video_paths)
    
    def __getitem__(self, idx):
        audio_feat = torch.FloatTensor(self.audio_features[idx])
        visual_feat = torch.FloatTensor(self.visual_features[idx])
        label = torch.LongTensor([self.labels[idx]])[0]
        return audio_feat, visual_feat, label, self.video_paths[idx]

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
        # Extract audio using opencv and librosa
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        
        # Use librosa to load audio from video
        y, sr = librosa.load(str(video_path), duration=duration, sr=22050)
        
        # Extract MFCC features (26 coefficients is standard)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=26)
        mfccs_mean = np.mean(mfccs, axis=1)
        
        return mfccs_mean
    except Exception as e:
        print(f"Error extracting audio from {video_path}: {e}")
        # Return zero features if extraction fails
        return np.zeros(26)

def extract_visual_features(video_path, num_frames=10):
    """Extract visual features from video frames using simple CNN"""
    try:
        cap = cv2.VideoCapture(str(video_path))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if frame_count == 0:
            cap.release()
            return np.zeros(512)
        
        # Sample frames evenly
        frame_indices = np.linspace(0, frame_count - 1, num_frames, dtype=int)
        features = []
        
        for frame_idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            
            if ret:
                # Resize and normalize
                frame = cv2.resize(frame, (224, 224))
                frame = frame.astype(np.float32) / 255.0
                
                # Simple feature extraction: use mean of color channels and spatial features
                frame_feat = np.mean(frame.reshape(-1, 3), axis=0)  # RGB means
                spatial_feat = np.std(frame, axis=(0, 1))  # Spatial variance
                
                # Combine features
                combined_feat = np.concatenate([frame_feat, spatial_feat])
                features.append(combined_feat)
        
        cap.release()
        
        if len(features) == 0:
            return np.zeros(512)
        
        # Average features across frames and pad to 512 dimensions
        avg_features = np.mean(features, axis=0)
        
        # Pad to 512 dimensions
        padded = np.zeros(512)
        padded[:len(avg_features)] = avg_features
        
        return padded
        
    except Exception as e:
        print(f"Error extracting visual from {video_path}: {e}")
        return np.zeros(512)

def prepare_dataset():
    """Prepare the dataset with feature extraction"""
    base_path = Path('/app/backend/dataset/Real-life_Deception_Detection_2016')
    csv_path = base_path / 'Annotation' / 'All_Gestures_Deceptive and Truthful.csv'
    
    # Read CSV
    df = pd.read_csv(csv_path)
    
    video_paths = []
    labels = []
    audio_features = []
    visual_features = []
    
    print("Extracting features from videos...")
    for idx, row in df.iterrows():
        video_id = row['id']
        label = 0 if row['class'] == 'deceptive' else 1  # 0: deceptive, 1: truthful
        
        # Find video path
        if label == 0:
            video_path = base_path / 'Clips' / 'Deceptive' / video_id
        else:
            video_path = base_path / 'Clips' / 'Truthful' / video_id
        
        if not video_path.exists():
            print(f"Video not found: {video_path}")
            continue
        
        print(f"Processing {idx+1}/{len(df)}: {video_id}")
        
        # Extract features
        audio_feat = extract_audio_features(video_path)
        visual_feat = extract_visual_features(video_path)
        
        video_paths.append(str(video_path))
        labels.append(label)
        audio_features.append(audio_feat)
        visual_features.append(visual_feat)
    
    return video_paths, labels, np.array(audio_features), np.array(visual_features)

def train_model():
    """Train the multimodal deception detection model"""
    print("\n=== Starting Deception Detection Model Training ===")
    
    # Prepare dataset
    video_paths, labels, audio_features, visual_features = prepare_dataset()
    
    print(f"\nDataset prepared: {len(video_paths)} videos")
    print(f"Deceptive: {sum(1 for l in labels if l == 0)}")
    print(f"Truthful: {sum(1 for l in labels if l == 1)}")
    
    # Split dataset
    indices = np.arange(len(video_paths))
    train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=42, stratify=labels)
    
    # Create datasets
    train_dataset = DeceptionDataset(
        [video_paths[i] for i in train_idx],
        [labels[i] for i in train_idx],
        audio_features[train_idx],
        visual_features[train_idx]
    )
    
    test_dataset = DeceptionDataset(
        [video_paths[i] for i in test_idx],
        [labels[i] for i in test_idx],
        audio_features[test_idx],
        visual_features[test_idx]
    )
    
    # Normalize features
    audio_mean = np.mean(audio_features[train_idx], axis=0)
    audio_std = np.std(audio_features[train_idx], axis=0) + 1e-8
    visual_mean = np.mean(visual_features[train_idx], axis=0)
    visual_std = np.std(visual_features[train_idx], axis=0) + 1e-8
    
    # Normalize training features
    audio_features[train_idx] = (audio_features[train_idx] - audio_mean) / audio_std
    visual_features[train_idx] = (visual_features[train_idx] - visual_mean) / visual_std
    
    # Normalize test features
    audio_features[test_idx] = (audio_features[test_idx] - audio_mean) / audio_std
    visual_features[test_idx] = (visual_features[test_idx] - visual_mean) / visual_std
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    # Initialize model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    model = MultimodalDeceptionModel()
    model = model.to(device)
    
    # Loss and optimizer with class weighting
    # Calculate class weights based on dataset
    num_deceptive = sum(1 for l in [labels[i] for i in train_idx] if l == 0)
    num_truthful = sum(1 for l in [labels[i] for i in train_idx] if l == 1)
    total = len(train_idx)
    weight_deceptive = total / (2 * num_deceptive)
    weight_truthful = total / (2 * num_truthful)
    class_weights = torch.FloatTensor([weight_deceptive, weight_truthful]).to(device)
    print(f"Class weights - Deceptive: {weight_deceptive:.3f}, Truthful: {weight_truthful:.3f}")
    
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=15, factor=0.5)
    
    # Training loop
    num_epochs = 150
    best_accuracy = 0
    best_balanced_acc = 0
    patience = 30
    patience_counter = 0
    
    print("\nStarting training...")
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        train_preds = []
        train_labels = []
        
        for audio_feat, visual_feat, label, _ in train_loader:
            audio_feat = audio_feat.to(device)
            visual_feat = visual_feat.to(device)
            label = label.to(device)
            
            optimizer.zero_grad()
            outputs = model(audio_feat, visual_feat)
            loss = criterion(outputs, label)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            train_preds.extend(preds.cpu().numpy())
            train_labels.extend(label.cpu().numpy())
        
        # Validation
        model.eval()
        val_preds = []
        val_labels = []
        val_loss = 0
        
        with torch.no_grad():
            for audio_feat, visual_feat, label, _ in test_loader:
                audio_feat = audio_feat.to(device)
                visual_feat = visual_feat.to(device)
                label = label.to(device)
                
                outputs = model(audio_feat, visual_feat)
                loss = criterion(outputs, label)
                val_loss += loss.item()
                
                preds = torch.argmax(outputs, dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(label.cpu().numpy())
        
        train_acc = accuracy_score(train_labels, train_preds)
        val_acc = accuracy_score(val_labels, val_preds)
        
        # Calculate per-class accuracy
        val_deceptive_correct = sum(1 for i, p in enumerate(val_preds) if val_labels[i] == 0 and p == 0)
        val_deceptive_total = sum(1 for l in val_labels if l == 0)
        val_truthful_correct = sum(1 for i, p in enumerate(val_preds) if val_labels[i] == 1 and p == 1)
        val_truthful_total = sum(1 for l in val_labels if l == 1)
        
        deceptive_acc = val_deceptive_correct / val_deceptive_total if val_deceptive_total > 0 else 0
        truthful_acc = val_truthful_correct / val_truthful_total if val_truthful_total > 0 else 0
        balanced_acc = (deceptive_acc + truthful_acc) / 2
        
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(test_loader)
        
        scheduler.step(balanced_acc)  # Step based on balanced accuracy
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}] - Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.4f}, Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.4f}, Balanced Acc: {balanced_acc:.4f}")
        
        # Save best model based on balanced accuracy
        if balanced_acc > best_balanced_acc:
            best_balanced_acc = balanced_acc
            best_accuracy = val_acc
            patience_counter = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'accuracy': val_acc,
                'balanced_accuracy': balanced_acc,
                'epoch': epoch
            }, '/app/backend/deception_model.pth')
            print(f"  ✓ New best model saved! Val Acc: {val_acc:.4f}, Balanced Acc: {balanced_acc:.4f}")
        else:
            patience_counter += 1
        
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break
    
    # Final evaluation
    print("\n=== Final Evaluation ===")
    checkpoint = torch.load('/app/backend/deception_model.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for audio_feat, visual_feat, label, _ in test_loader:
            audio_feat = audio_feat.to(device)
            visual_feat = visual_feat.to(device)
            
            outputs = model(audio_feat, visual_feat)
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(label.cpu().numpy())
    
    print(f"\nBest Validation Accuracy: {best_accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=['Deceptive', 'Truthful']))
    
    # Save feature statistics for inference
    stats = {
        'audio_mean': np.mean(audio_features, axis=0).tolist(),
        'audio_std': np.std(audio_features, axis=0).tolist(),
        'visual_mean': np.mean(visual_features, axis=0).tolist(),
        'visual_std': np.std(visual_features, axis=0).tolist()
    }
    
    with open('/app/backend/feature_stats.json', 'w') as f:
        json.dump(stats, f)
    
    print("\n✓ Model training complete! Model saved to /app/backend/deception_model.pth")

if __name__ == '__main__':
    train_model()
