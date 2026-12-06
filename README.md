# SMS Spam Detection System

A Flask web application that classifies SMS messages as **SPAM** or **HAM** using three TensorFlow deep-learning models.

## Models
1. **Dense Embedding** — word embeddings, global average pooling and dense classification.
2. **Bidirectional LSTM** — contextual sequence learning in both directions.
3. **Universal Sentence Encoder (USE)** — pretrained sentence embeddings with a trainable classification head.

## Features
- Responsive lavender-and-white interface
- SMS text input with Analyze and Clear controls
- Selectable prediction model
- SPAM/HAM result, confidence and spam probability
- Training metrics saved for model comparison
- UCI SMS Spam Collection dataset

## Project structure
```
SMS-Spam-Detection-System/
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── data/                 # downloaded dataset (not committed)
├── models/               # trained model artifacts (not committed)
├── static/
│   └── style.css
└── templates/
    └── index.html
```

## Setup

Python 3.10 or 3.11 is recommended. TensorFlow Hub's Universal Sentence Encoder downloads its pretrained module the first time it is trained, so an internet connection is required.

```bash
python -m venv .venv
# Windows
.venv\\Scripts\\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
python train.py
python app.py
```

Open http://127.0.0.1:5000 in your browser.

Training downloads the SMS Spam Collection from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), creates a stratified train/test split, trains all three models and saves model artifacts and evaluation metrics under `models/`.

## API
`POST /api/predict`

JSON request:
```json
{
  "message": "Congratulations! You have won a prize. Call now!",
  "model": "bilstm"
}
```

Valid model values: `dense_embedding`, `bilstm`, `use`.

Example response:
```json
{
  "label": "SPAM",
  "confidence": 98.4,
  "spam_probability": 98.4,
  "model": "bilstm"
}
```

`GET /api/models` returns evaluation metrics after training.

## Notes
- Trained model files and dataset files are intentionally excluded from Git because they are generated/downloaded locally and can be large.
- A prediction is a machine-learning estimate, not a guarantee. Treat unexpected links and requests for personal information with caution.
- For deployment, use a production WSGI server and disable Flask debug mode.
