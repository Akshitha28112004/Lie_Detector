# Lie Detector - Reasoning Feature

## Overview

The lie detector now provides detailed reasoning for each verdict, analyzing multiple indicators across audio, visual, and behavioral patterns.

## Indicator Categories

### Audio Indicators
- **Pitch Variation**: Analysis of vocal stress and stability
- **Voice Tremor**: Detection of spectral energy variations (jitter/shimmer)
- **Speech Rate**: Evaluation of pauses and hesitation patterns
- **Spectral Features**: MFCC-based analysis of voice characteristics

### Visual Indicators
- **Facial Movement**: Detection of expression changes and micro-expressions
- **Spatial Patterns**: Analysis of facial asymmetry and complexity
- **Gaze & Motion**: Head movement and eye contact patterns
- **Expression Stability**: Consistency of facial features over time

## Example Outputs

### Example 1: Deceptive Behavior (93.5% Confidence)

```json
{
  "prediction": "Deceptive",
  "confidence": 0.935,
  "reasoning": {
    "verdict": "Deceptive",
    "confidence_level": "High",
    "audio_indicators": [
      "High pitch variation detected, suggesting vocal stress",
      "Elevated spectral energy, possible voice tremor",
      "Variable speech rate with noticeable pauses"
    ],
    "visual_indicators": [
      "Significant facial movement and expression changes",
      "Complex facial patterns, possible micro-expressions"
    ],
    "summary": "The analysis indicates deceptive behavior with 93.5% confidence. Key indicators include: High pitch variation detected, suggesting vocal stress, Elevated spectral energy, possible voice tremor, Significant facial movement and expression changes, Complex facial patterns, possible micro-expressions. These patterns are consistent with cognitive load and emotional stress associated with deception."
  }
}
```

### Example 2: Truthful Behavior (86.6% Confidence)

```json
{
  "prediction": "Truthful",
  "confidence": 0.866,
  "reasoning": {
    "verdict": "Truthful",
    "confidence_level": "High",
    "audio_indicators": [
      "Stable pitch patterns, indicating vocal control",
      "Consistent spectral patterns, steady voice quality",
      "Smooth speech flow with minimal hesitation"
    ],
    "visual_indicators": [
      "Consistent facial features, stable expressions",
      "Steady gaze and minimal head movement"
    ],
    "summary": "The analysis indicates truthful behavior with 86.6% confidence. Key indicators include: Stable pitch patterns, indicating vocal control, Consistent spectral patterns, steady voice quality, Consistent facial features, stable expressions, Steady gaze and minimal head movement. These patterns suggest natural, authentic communication without signs of deception."
  }
}
```

## Technical Implementation

### Feature Analysis Pipeline

1. **Raw Feature Extraction**
   - Audio: 26 MFCC coefficients from video audio
   - Visual: 512-dimensional features from sampled video frames

2. **Indicator Analysis**
   - Statistical analysis of feature distributions
   - Pattern detection across temporal sequences
   - Threshold-based indicator generation

3. **Reasoning Generation**
   - Context-aware summary creation
   - Confidence level classification (High/Moderate/Low)
   - Natural language explanation of findings

### Confidence Levels

- **High**: Confidence > 85%
- **Moderate**: Confidence 65-85%
- **Low**: Confidence < 65%

## Frontend Display

The reasoning is displayed in the analysis results with:

1. **Summary Section**: Overall explanation of the verdict
2. **Audio Indicators Panel**: List of detected audio-based patterns
3. **Visual Indicators Panel**: List of detected visual-based patterns
4. **Color-coded Design**: 
   - Green/Emerald for Truthful
   - Red/Rose for Deceptive

## Model Accuracy

- **Overall Accuracy**: 85.95%
- **Balanced Accuracy**: 86.00%
- **Deceptive Detection**: 80.33% recall, 91% precision
- **Truthful Detection**: 91.67% recall, 82% precision

## API Endpoint

**POST** `/api/analyze`

**Request**: Multipart form-data with video file

**Response**: AnalysisResult including reasoning object

```javascript
{
  "id": "uuid",
  "filename": "string",
  "prediction": "Deceptive" | "Truthful",
  "confidence": 0.0-1.0,
  "deceptive_probability": 0.0-1.0,
  "truthful_probability": 0.0-1.0,
  "reasoning": {
    "verdict": "string",
    "confidence_level": "High" | "Moderate" | "Low",
    "audio_indicators": ["string"],
    "visual_indicators": ["string"],
    "summary": "string"
  },
  "timestamp": "ISO-8601 datetime"
}
```

## Usage

1. Upload a video file through the web interface
2. Click "Analyze Video"
3. View the verdict along with detailed reasoning
4. Review audio and visual indicators that contributed to the decision

---

*Note: The reasoning system provides interpretable insights into the model's decision-making process, helping users understand the factors that contribute to deception detection.*
