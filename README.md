
# Comparative Study of Respiratory Disease Classification Using Lung Sounds (Streamlit)

This project contains a Streamlit app to explore and compare CNN, LSTM, and CNN-LSTM models for respiratory disease classification using lung sounds.

## How to run (local machine recommended)

1. Create a Python virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate   # macOS / Linux
   venv\Scripts\activate    # Windows (PowerShell)
   ```

2. Upgrade pip and install requirements (this will install large packages like TensorFlow and librosa):
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```

## Notes
- The project requires considerable disk space and time to install TensorFlow and audio libraries. If you only want to preview the UI without ML training, remove `tensorflow`, `librosa`, `soundfile`, `pydub` from `requirements.txt` and comment out training calls in `app.py`.
- The app expects datasets of audio files (e.g., `.wav`) organized in folders per class or provided as a CSV mapping file. Use the **Dataset Upload** section in the app to upload a ZIP of your dataset or individual files.

