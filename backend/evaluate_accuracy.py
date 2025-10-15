import torch
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from inference import DeceptionDetector, extract_audio_features, extract_visual_features
import json
import warnings
warnings.filterwarnings('ignore')

def evaluate_model_on_dataset():
    """Evaluate the trained model on the Real-life_Deception_Detection_2016 dataset"""
    print("\n" + "="*80)
    print("EVALUATING LIE DETECTOR MODEL ON REAL-LIFE DECEPTION DETECTION 2016 DATASET")
    print("="*80 + "\n")
    
    # Load the detector
    print("Loading trained model...")
    try:
        detector = DeceptionDetector('/app/backend/deception_model.pth')
        print("✓ Model loaded successfully\n")
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return
    
    # Load dataset
    base_path = Path('/app/backend/dataset/Real-life_Deception_Detection_2016')
    csv_path = base_path / 'Annotation' / 'All_Gestures_Deceptive and Truthful.csv'
    
    print(f"Loading dataset from: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"✓ Dataset loaded: {len(df)} total samples\n")
    
    # Prepare data
    video_paths = []
    true_labels = []
    video_ids = []
    
    print("Preparing dataset...")
    for idx, row in df.iterrows():
        video_id = row['id']
        label = 0 if row['class'] == 'deceptive' else 1  # 0: deceptive, 1: truthful
        
        # Find video path
        if label == 0:
            video_path = base_path / 'Clips' / 'Deceptive' / video_id
        else:
            video_path = base_path / 'Clips' / 'Truthful' / video_id
        
        if video_path.exists():
            video_paths.append(str(video_path))
            true_labels.append(label)
            video_ids.append(video_id)
    
    print(f"✓ Found {len(video_paths)} valid videos")
    print(f"  - Deceptive samples: {sum(1 for l in true_labels if l == 0)}")
    print(f"  - Truthful samples: {sum(1 for l in true_labels if l == 1)}")
    print("\n" + "-"*80)
    
    # Evaluate on all samples
    print("\nRunning predictions on all samples...")
    print("-"*80)
    
    predictions = []
    pred_labels = []
    confidences = []
    
    for idx, (video_path, true_label, video_id) in enumerate(zip(video_paths, true_labels, video_ids)):
        try:
            # Predict
            result = detector.predict(video_path)
            pred_label = 0 if result['prediction'] == 'Deceptive' else 1
            
            predictions.append(result)
            pred_labels.append(pred_label)
            confidences.append(result['confidence'])
            
            # Progress indicator
            if (idx + 1) % 10 == 0:
                print(f"Processed {idx + 1}/{len(video_paths)} videos...")
        
        except Exception as e:
            print(f"Error processing {video_id}: {e}")
            # Use default prediction on error
            pred_labels.append(0)
            confidences.append(0.5)
    
    print(f"✓ Completed predictions for {len(pred_labels)} videos\n")
    print("="*80)
    
    # Calculate metrics
    print("\nCOMPUTING ACCURACY METRICS")
    print("="*80 + "\n")
    
    accuracy = accuracy_score(true_labels, pred_labels)
    precision = precision_score(true_labels, pred_labels, average='binary', pos_label=1)
    recall = recall_score(true_labels, pred_labels, average='binary', pos_label=1)
    f1 = f1_score(true_labels, pred_labels, average='binary', pos_label=1)
    
    # Per-class metrics
    precision_per_class = precision_score(true_labels, pred_labels, average=None, labels=[0, 1])
    recall_per_class = recall_score(true_labels, pred_labels, average=None, labels=[0, 1])
    f1_per_class = f1_score(true_labels, pred_labels, average=None, labels=[0, 1])
    
    # Confusion matrix
    cm = confusion_matrix(true_labels, pred_labels)
    
    # Print results
    print("OVERALL METRICS:")
    print("-"*80)
    print(f"Overall Accuracy:    {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision (Truthful): {precision:.4f}")
    print(f"Recall (Truthful):    {recall:.4f}")
    print(f"F1-Score (Truthful):  {f1:.4f}")
    print(f"Average Confidence:   {np.mean(confidences):.4f}")
    
    print("\n\nPER-CLASS METRICS:")
    print("-"*80)
    print(f"{'Class':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
    print("-"*80)
    print(f"{'Deceptive':<15} {precision_per_class[0]:<12.4f} {recall_per_class[0]:<12.4f} {f1_per_class[0]:<12.4f}")
    print(f"{'Truthful':<15} {precision_per_class[1]:<12.4f} {recall_per_class[1]:<12.4f} {f1_per_class[1]:<12.4f}")
    
    print("\n\nCONFUSION MATRIX:")
    print("-"*80)
    print(f"{'':>15} {'Pred: Deceptive':>18} {'Pred: Truthful':>18}")
    print(f"{'True: Deceptive':<15} {cm[0][0]:>18} {cm[0][1]:>18}")
    print(f"{'True: Truthful':<15} {cm[1][0]:>18} {cm[1][1]:>18}")
    
    print("\n\nDETAILED CLASSIFICATION REPORT:")
    print("-"*80)
    print(classification_report(true_labels, pred_labels, target_names=['Deceptive', 'Truthful'], digits=4))
    
    print("="*80)
    
    # Save results to file
    results_summary = {
        'overall_accuracy': float(accuracy),
        'precision_truthful': float(precision),
        'recall_truthful': float(recall),
        'f1_score_truthful': float(f1),
        'average_confidence': float(np.mean(confidences)),
        'per_class_metrics': {
            'deceptive': {
                'precision': float(precision_per_class[0]),
                'recall': float(recall_per_class[0]),
                'f1_score': float(f1_per_class[0])
            },
            'truthful': {
                'precision': float(precision_per_class[1]),
                'recall': float(recall_per_class[1]),
                'f1_score': float(f1_per_class[1])
            }
        },
        'confusion_matrix': {
            'true_deceptive_pred_deceptive': int(cm[0][0]),
            'true_deceptive_pred_truthful': int(cm[0][1]),
            'true_truthful_pred_deceptive': int(cm[1][0]),
            'true_truthful_pred_truthful': int(cm[1][1])
        },
        'total_samples': len(true_labels),
        'deceptive_samples': int(sum(1 for l in true_labels if l == 0)),
        'truthful_samples': int(sum(1 for l in true_labels if l == 1))
    }
    
    output_file = '/app/backend/accuracy_evaluation_results.json'
    with open(output_file, 'w') as f:
        json.dump(results_summary, f, indent=2)
    
    print(f"\n✓ Results saved to: {output_file}")
    print("\nEvaluation complete!")
    print("="*80 + "\n")
    
    return results_summary

if __name__ == '__main__':
    evaluate_model_on_dataset()
