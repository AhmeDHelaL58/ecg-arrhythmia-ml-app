# ECG Arrhythmia Classification (ML + Deep Learning)

An interactive web application built with **Streamlit** for classifying **ECG (Electrocardiogram)** heartbeats across five arrhythmia classes using both classical Machine Learning models (**XGBoost**, **RandomForest**, **KNN**) and Deep Learning architectures (**CNN1D**, **BiLSTM**), complete with benchmark comparisons, live beat inspection, and interactive retraining.

## Live Demo & Repository
- **Live Web App (Streamlit Community Cloud):** https://ecg-arrhythmia-ml-app-dswgctc64h8z6rygawdfgh.streamlit.app
- **GitHub Repository:** https://github.com/AhmeDHelalL58/ecg-arrhythmia-ml-app

## Arrhythmia Classes (MIT-BIH Convention)
- `0`: **Normal (N)**
- `1`: **Supraventricular Ectopic (S)**
- `2`: **Ventricular Ectopic (V)**
- `3`: **Fusion (F)**
- `4`: **Unknown / Paced (Q)**

## Application Features
1. **Models Benchmark**: Displays evaluation metrics (`Accuracy`, `Macro_F1`, `Noisy_Macro_F1`, `Train_Sec`, and `Latency_ms_per_beat`) loaded from `benchmark_results.csv`.
2. **Live Beat Prediction**: Allows selecting any model (`XGBoost`, `RandomForest`, `KNN`, `CNN1D`, `BiLSTM`) and sliding across beat indices to plot the waveform and compare **True Class** vs. **Predicted Class**.
   - Reads `mitbih_test.csv` when available locally.
   - Falls back to `sample_retrain.csv` on cloud deployment when the full test file is not stored in the repository, or a temporary synthetic sample if neither file is present.
3. **Retraining on Random / Uploaded Data**: Supports retraining a selected model either from an uploaded CSV file (matching the `mitbih_test.csv` format) or a random sample of current beats, followed by interactive sample-by-sample inspection after retraining without re-running training on every slider move.

## Local Setup & Run
1. Clone or download the repository and open a terminal inside the project directory.
2. Create and activate a virtual environment, then install dependencies:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
