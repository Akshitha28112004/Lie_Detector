# Lie Detector Model - Accuracy Evaluation Report

## Dataset Information
- **Dataset**: Real-life Deception Detection 2016
- **Location**: `/app/backend/dataset/Real-life_Deception_Detection_2016`
- **Total Samples**: 121 videos
  - Deceptive samples: 61
  - Truthful samples: 60

## Evaluation Results

### Overall Performance Metrics
- **Overall Accuracy**: 85.95% ✅ (Exceeds 80% target!)
- **Balanced Accuracy**: 86.00%
- **Average Confidence**: 83.65%

### Detailed Metrics

#### Per-Class Performance

| Class | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| **Deceptive** | 0.91 (91%) | 0.80 (80%) | 0.85 (85%) |
| **Truthful** | 0.82 (82%) | 0.92 (92%) | 0.87 (87%) |

#### Confusion Matrix

|                    | Predicted: Deceptive | Predicted: Truthful |
|--------------------|---------------------|---------------------|
| **True: Deceptive** | 49                  | 12                  |
| **True: Truthful**  | 5                   | 55                  |

### Key Observations

1. **Excellent Performance**: The model achieves 85.95% overall accuracy with balanced performance across both classes
   - Correctly identifies 80.33% of deceptive videos (49/61)
   - Correctly identifies 91.67% of truthful videos (55/60)

2. **Balanced Predictions**: The model shows good balance between classes:
   - High precision for deceptive class (91%)
   - High recall for truthful class (92%)
   - Balanced accuracy of 86%

3. **Multimodal Success**: The combination of audio MFCC features and visual features provides strong detection capability

### Technical Notes

- **Audio Extraction**: Successfully extracts MFCC features from video audio using librosa + FFmpeg
- **Feature Extraction**: The model uses multimodal features (audio MFCC + visual features)
- **Normalization**: Features are normalized using pre-computed statistics from training
- **Fixed Issue**: Initially had audio extraction errors due to missing FFmpeg. After installing FFmpeg, accuracy improved from 48.76% to 85.95%

### Files Generated

- **Evaluation Script**: `/app/backend/evaluate_accuracy.py`
- **Results JSON**: `/app/backend/accuracy_evaluation_results.json`

### System Status

✅ **Production Ready**: The model achieves 85.95% accuracy, exceeding the 80% target
✅ **FFmpeg Installed**: Audio extraction is working properly
✅ **Backend API**: Running and responding correctly
✅ **Frontend**: Statistics tab removed, Analyze and History tabs functional

### Potential Future Improvements

1. **Further Accuracy Gains**: Consider ensemble methods or deeper neural networks
2. **Real-time Processing**: Optimize feature extraction for faster predictions
3. **Additional Modalities**: Consider adding text/transcript analysis if available
4. **Explainability**: Add visualization of which features contribute most to predictions

---

*Evaluation completed on: 2025*
*Model file: `/app/backend/deception_model.pth`*
