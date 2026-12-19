# Automation Workflow

1. Export landmarks (MediaPipe 468 or dlib 68) locally.
2. Run features/visemes.
3. Train phrase templates from consented samples.
4. Predict with unknown rejection; confirm before any silent-command action.
5. Evaluate with cross-validation; export model JSON.
