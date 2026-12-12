# Methodology

1. **Landmarks.** MediaPipe Hand Landmarker returns 21 points (x, y, z) per hand, up to two hands (ISL fingerspelling
   uses both hands for many letters). x and z are scaled by image width, y by height so geometry is not stretched.
2. **Features (149).** Per hand slot (72): wrist-relative coordinates divided by the largest in-plane distance from the
   wrist (63), five fingertip-to-wrist distances, four neighbouring-fingertip gaps. Plus two presence flags and the
   wrist-to-wrist offset (3). Hands are ordered by wrist x-position (not handedness, which flips under mirroring); a
   missing hand is zero-filled and flagged. If no valid hand exists, prediction is skipped ("no hand").
3. **Cleaning.** Unreadable files and images with no detected hand are skipped and counted per class. Identical feature
   vectors with the same label are removed (rounded to 4 decimals).
4. **Split.** Stratified 70/15/15 (seed 42); grouped splitting is available when person/session IDs exist. The test
   split is created first and used once.
5. **Models.** Random Forest and SVM (RBF, standardised): 3-fold CV grid search on train, scored by macro-F1. ANN
   (Keras MLP, ReLU, dropout, early stopping): small search scored on validation. Training time includes tuning.
6. **Selection.** Highest *validation* macro-F1; models within 0.005 are tied and the faster at inference wins.
7. **Metrics.** Accuracy, macro precision/recall/F1, weighted F1, confusion matrix, per-class report, mean single-sample
   inference time - all computed on the test split by `src/models/evaluate.py` and saved to `results/metrics.json`.
8. **Live behaviour.** Rolling 7-frame vote requiring 70% agreement and confidence >= threshold (default 0.60). Letters
   are added by the Capture button, or by auto-capture after a steady hold (default 1.2 s) which fires once and then
   needs the hand removed or the sign changed, plus a cooldown.

Threats to validity: dataset bias, signer/background overlap between splits (use groups if available), augmented
duplicates, camera mirroring differences between dataset and webcam.
