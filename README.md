# Email Spam Classifier

A simple web application built around your existing ML notebook (`.ipynb`), dataset (`spam - Copy.csv`), and trained model (`model.pkl`) without modifying any of your ML code.

## Project Files

- `app.py` — Flask server loading `model.pkl` and applying the `transform_text` + `CountVectorizer` pipeline
- `templates/index.html` — Web UI for classifying emails and viewing confidence scores
- `static/style.css` — Styling for the web interface
- `requirements.txt` — Python dependencies

## Run Locally

```bash
python app.py
```

Then open `http://127.0.0.1:5000` in your browser.
