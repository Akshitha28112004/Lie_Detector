# Lie Detector Model - Accuracy Evaluation Report

## Dataset Information
- **Dataset**: Real-life Deception Detection 2016
- **Location**: `/app/backend/dataset/Real-life_Deception_Detection_2016`
- **Total Samples**: 121 videos
  - Deceptive samples: 61
  - Truthful samples: 60

## Evaluation Results

### Overall Performance Metrics
- **Overall Accuracy**: 48.76%
- **Average Confidence**: 92.28%

### Detailed Metrics

#### Per-Class Performance

| Class | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| **Deceptive** | 0.4954 (49.54%) | 0.8852 (88.52%) | 0.6353 (63.53%) |
| **Truthful** | 0.4167 (41.67%) | 0.0833 (8.33%) | 0.1389 (13.89%) |

#### Confusion Matrix

|                    | Predicted: Deceptive | Predicted: Truthful |
|--------------------|---------------------|---------------------|
| **True: Deceptive** | 54                  | 7                   |
| **True: Truthful**  | 55                  | 5                   |

### Key Observations

1. **Model Bias**: The model shows a strong bias towards predicting "Deceptive" class
   - Correctly identifies 88.52% of deceptive videos (high recall for deceptive)
   - Only correctly identifies 8.33% of truthful videos (very low recall for truthful)

2. **Confidence vs Accuracy**: Despite high average confidence (92.28%), the actual accuracy is moderate (48.76%), suggesting the model is overconfident in its predictions

3. **Class Imbalance Impact**: The model tends to predict "Deceptive" for most samples, resulting in:
   - 54 true positives (deceptive correctly identified)
   - 55 false positives (truthful incorrectly labeled as deceptive)
   - Only 5 true positives for truthful class

### Technical Notes

- **Audio Extraction Issues**: During evaluation, audio extraction errors were encountered for all videos. The model still made predictions using visual features and zero-padded audio features.
- **Feature Extraction**: The model uses multimodal features (audio MFCC + visual features)
- **Normalization**: Features are normalized using pre-computed statistics from training

### Files Generated

- **Evaluation Script**: `/app/backend/evaluate_accuracy.py`
- **Results JSON**: `/app/backend/accuracy_evaluation_results.json`

### Recommendations for Improvement

1. **Address Class Imbalance**: Implement better class balancing techniques during training
2. **Fix Audio Extraction**: Investigate and resolve audio extraction issues for more reliable predictions
3. **Calibrate Confidence Scores**: The model's confidence scores need calibration to match actual accuracy
4. **Retrain with Better Data Augmentation**: Consider data augmentation techniques to improve generalization

---

*Evaluation completed on: 2025*
*Model file: `/app/backend/deception_model.pth`*
