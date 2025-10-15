#!/usr/bin/env python3
"""
Test script for the Lie Detector system
Tests the model on the full dataset and validates predictions
"""

from inference import DeceptionDetector
import pandas as pd
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

def test_on_dataset():
    """Test the model on the entire dataset"""
    print("=" * 70)
    print("LIE DETECTOR - Full Dataset Testing")
    print("=" * 70)
    
    # Load model
    detector = DeceptionDetector()
    
    # Load CSV
    base_path = Path('/app/backend/dataset/Real-life_Deception_Detection_2016')
    csv_path = base_path / 'Annotation' / 'All_Gestures_Deceptive and Truthful.csv'
    df = pd.read_csv(csv_path)
    
    true_labels = []
    pred_labels = []
    confidences = []
    
    print(f"\nTesting {len(df)} videos...")
    print("-" * 70)
    
    correct_deceptive = 0
    total_deceptive = 0
    correct_truthful = 0
    total_truthful = 0
    
    for idx, row in df.iterrows():
        video_id = row['id']
        true_label = row['class']  # 'deceptive' or 'truthful'
        
        # Find video path
        if true_label == 'deceptive':
            video_path = base_path / 'Clips' / 'Deceptive' / video_id
            true_label_num = 0
            total_deceptive += 1
        else:
            video_path = base_path / 'Clips' / 'Truthful' / video_id
            true_label_num = 1
            total_truthful += 1
        
        if not video_path.exists():
            print(f"Warning: Video not found: {video_path}")
            continue
        
        # Predict
        result = detector.predict(str(video_path))
        pred_label = result['prediction']
        pred_label_num = 0 if pred_label == 'Deceptive' else 1
        
        true_labels.append(true_label_num)
        pred_labels.append(pred_label_num)
        confidences.append(result['confidence'])
        
        # Track per-class accuracy
        if true_label == 'deceptive' and pred_label == 'Deceptive':
            correct_deceptive += 1
        elif true_label == 'truthful' and pred_label == 'Truthful':
            correct_truthful += 1
        
        # Print progress every 20 videos
        if (idx + 1) % 20 == 0:
            print(f"Processed {idx + 1}/{len(df)} videos...")
    
    # Calculate metrics
    true_labels = np.array(true_labels)
    pred_labels = np.array(pred_labels)
    
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    
    # Overall accuracy
    accuracy = np.mean(true_labels == pred_labels)
    print(f"\nOverall Accuracy: {accuracy:.2%}")
    
    # Per-class accuracy
    deceptive_acc = correct_deceptive / total_deceptive if total_deceptive > 0 else 0
    truthful_acc = correct_truthful / total_truthful if total_truthful > 0 else 0
    balanced_acc = (deceptive_acc + truthful_acc) / 2
    
    print(f"\nPer-Class Performance:")
    print(f"  Deceptive: {correct_deceptive}/{total_deceptive} correct ({deceptive_acc:.2%})")
    print(f"  Truthful: {correct_truthful}/{total_truthful} correct ({truthful_acc:.2%})")
    print(f"  Balanced Accuracy: {balanced_acc:.2%}")
    
    # Confusion matrix
    cm = confusion_matrix(true_labels, pred_labels)
    print(f"\nConfusion Matrix:")
    print(f"                Predicted")
    print(f"              Dec    Truth")
    print(f"Actual Dec    {cm[0][0]:3d}    {cm[0][1]:3d}")
    print(f"       Truth  {cm[1][0]:3d}    {cm[1][1]:3d}")
    
    # Classification report
    print(f"\nDetailed Classification Report:")
    print("-" * 70)
    print(classification_report(true_labels, pred_labels, 
                                target_names=['Deceptive', 'Truthful']))
    
    # Average confidence
    avg_conf = np.mean(confidences)
    print(f"Average Confidence: {avg_conf:.2%}")
    
    print("\n" + "=" * 70)
    print("Testing Complete!")
    print("=" * 70)
    
    return {
        'accuracy': accuracy,
        'balanced_accuracy': balanced_acc,
        'deceptive_accuracy': deceptive_acc,
        'truthful_accuracy': truthful_acc
    }

if __name__ == '__main__':
    results = test_on_dataset()
