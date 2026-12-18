# scam_detector

Enhanced version of the uploaded `cna` project. Existing project files, AASIST model, trained model, training script and test script are retained. The UI and API were extended rather than removing the existing detection pipeline.

## Added
- Automatic microphone start on **Start Recording**.
- Browser voice-activity detection; recording automatically ends after speech followed by silence.
- If no speech is detected within the listening window: **NO VOICE DETECTED**.
- Existing **Stop & Analyze** button is retained.
- Separate `/upload` page with large central **+ Upload your file here** interaction.
- Drag-and-drop upload.
- Upload support is not restricted by an application-level byte limit; actual browser/server/OS resource limits still apply.
- Uploads use the same trained `voice_call_model.joblib` and AASIST pipeline.
- Animated red→yellow→green voice activity bars while listening.
- Typewriter text, cursor effect, glass UI, hover effects and responsive layout.
- Existing HUMAN / AI-SPOOF result information is retained.
- No intentional permanent audio storage.

## Run

```powershell
cd "C:\Users\Amit\OneDrive\Desktop\voice_call\scam_detector"
python -m pip install -r requirements.txt
python app.py
```

Then open `http://127.0.0.1:8000/`.

Upload page: `http://127.0.0.1:8000/upload`

## Important
The detector uses the existing `aasist.onnx` and `trained_model/voice_call_model.joblib` from the uploaded project. The 22-feature inference implementation was aligned to the current `train.py` feature definitions/order.

The displayed classifier percentages are the trained classifier's `predict_proba` output; they should be treated as model scores unless the model has been separately calibrated.
