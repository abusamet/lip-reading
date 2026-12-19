# SPDX-License-Identifier: MIT
"""Lip reading (visual speech) landmark prototype by Abu Samet Ibna Haque."""
from .core import (MouthFeatures, PhraseRecognizer, analyze_ppm_sequence, build_dataset,
 cer, classification_metrics, classify_viseme, demo_recognizer, dtw, extract_features,
 load_landmarks, mouth_points, sequence_features, synthetic_frames, text_to_visemes,
 viseme_sequence, wer, PRIVACY_NOTES, VISEMES)
__version__="0.1.0"
__all__=[n for n in dir() if not n.startswith("_")]
