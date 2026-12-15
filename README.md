# NeuLife

A research notebook that compares classifiers for Parkinson's disease labels using acoustic features from voice recordings.

## Experiment

The notebook compares random forest, SVM and XGBoost on a stratified 80/20 train–test split. It fits the feature scaler on training data and evaluates recall on the test split.

- The SVM achieved 100% recall on the reported test split.
- A 1,000-iteration benchmark measured 0.196 ms per SVM prediction on a single feature vector.
- SHAP highlighted pitch period entropy (`PPE`) and `spread1` as influential features.

## Microphone demo

The notebook captures browser microphone audio, processes it in memory with NumPy and runs a prediction. The latency figure above covers model inference only.
