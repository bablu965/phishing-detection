import os
import re
from io import BytesIO

import fitz  # PyMuPDF
import pandas as pd
from docx import Document
from flask import Flask, request, render_template_string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset.csv")
ALLOWED_EXTENSIONS = {"pdf", "docx", "txt"}

# Small fallback examples make the app runnable for a demonstration.
# Replace with a larger, verified dataset before reporting performance.
DEMO_DATA = [
    ("Urgent: verify your account password immediately", "phishing"),
    ("Your bank account is locked. Login to restore access", "phishing"),
    ("Click this link to claim your prize now", "phishing"),
    ("Confirm your banking details to avoid suspension", "phishing"),
    ("Your password expires today. Sign in to continue", "phishing"),
    ("Submit your personal details to receive your reward", "phishing"),
    ("Urgent payment required. Enter your credentials", "phishing"),
    ("Your mailbox will be disabled unless you verify your identity", "phishing"),
    ("Verify your account now to prevent permanent closure", "phishing"),
    ("Send your OTP to complete the account verification", "phishing"),
    ("Your account has unusual activity. Confirm your password now", "phishing"),
    ("Open the link immediately and provide your bank login details", "phishing"),
    ("Please attend the department meeting on Monday", "legitimate"),
    ("The class timetable is attached for your reference", "legitimate"),
    ("Here is the agenda for tomorrow's project review", "legitimate"),
    ("Your appointment is confirmed for next Wednesday", "legitimate"),
    ("Please review the attached assignment instructions", "legitimate"),
    ("The team meeting starts at ten in the conference room", "legitimate"),
    ("Attached is the monthly report for your review", "legitimate"),
    ("Thank you for attending today's training session", "legitimate"),
    ("The library will remain open until six this evening", "legitimate"),
    ("Please submit the project report by Friday afternoon", "legitimate"),
    ("The seminar will take place in the main auditorium", "legitimate"),
    ("Please find the class notes attached to this message", "legitimate"),
]


def load_dataset():
    if os.path.exists(DATASET_PATH):
        df = pd.read_csv(DATASET_PATH)
        if not {"text", "label"}.issubset(df.columns):
            raise ValueError("dataset.csv must contain columns named 'text' and 'label'.")
        source = "dataset.csv"
    else:
        df = pd.DataFrame(DEMO_DATA, columns=["text", "label"])
        source = "built-in demonstration examples"
        print("\nWARNING: Using a tiny demonstration dataset.")
        print("Do not report its evaluation as real-world performance.\n")

    df = df[["text", "label"]].dropna().copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df[(df["text"] != "") & df["label"].isin(["phishing", "legitimate"])]

    if df["label"].nunique() != 2:
        raise ValueError("Training data must contain both phishing and legitimate labels.")
    if df["label"].value_counts().min() < 2:
        raise ValueError("Each class must contain at least two examples.")
    return df, source


def make_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True, ngram_range=(1, 2),
            max_features=20000, sublinear_tf=True
        )),
        ("classifier", LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        )),
    ])


def train_model():
    df, source = load_dataset()

    # Held-out evaluation is performed only when there are enough examples.
    if len(df) >= 20 and df["label"].value_counts().min() >= 4:
        train_df, test_df = train_test_split(
            df, test_size=0.25, random_state=42, stratify=df["label"]
        )
        evaluation_model = make_pipeline()
        evaluation_model.fit(train_df["text"], train_df["label"])
        predictions = evaluation_model.predict(test_df["text"])

        print("\nDataset source:", source)
        print("Total rows:", len(df), "| Held-out rows:", len(test_df))
        print("Held-out accuracy:", round(accuracy_score(test_df["label"], predictions), 3))
        print("Classification report:")
        print(classification_report(
            test_df["label"], predictions,
            labels=["phishing", "legitimate"], zero_division=0
        ))
        print("Confusion matrix (true rows, predicted columns; phishing, legitimate):")
        print(confusion_matrix(
            test_df["label"], predictions,
            labels=["phishing", "legitimate"]
        ))
    else:
        print(f"\nDataset source: {source}; rows: {len(df)}")
        print("Not enough data for a meaningful held-out evaluation.")

    # Train final prediction model using all available labeled examples.
    model = make_pipeline()
    model.fit(df["text"], df["label"])
    return model, len(df), source


MODEL, DATASET_ROWS, DATASET_SOURCE = train_model()


def extract_text(filename, content):
    extension = filename.rsplit(".", 1)[-1].lower()

    if extension == "txt":
        return content.decode("utf-8", errors="replace")

    if extension == "pdf":
        with fitz.open(stream=content, filetype="pdf") as pdf:
            return "\n".join(page.get_text() for page in pdf)

    if extension == "docx":
        document = Document(BytesIO(content))
        parts = [paragraph.text for paragraph in document.paragraphs]
        for table in document.tables:
            for row in table.rows:
                parts.append(" ".join(cell.text for cell in row.cells))
        return "\n".join(parts)

    raise ValueError("Unsupported file type. Use PDF, DOCX, or TXT.")


def find_indicators(text):
    indicators = []
    urls = re.findall(r'https?://[^\s<>"\']+', text, flags=re.I)

    if urls:
        indicators.append(f"Found {len(urls)} HTTP/HTTPS URL(s); inspect before opening.")

    if re.search(
        r"\b(password|passcode|login credentials|bank details|otp|one-time password)\b",
        text, flags=re.I
    ):
        indicators.append("Mentions sensitive login, banking, or OTP information.")

    if re.search(
        r"\b(urgent|immediately|account suspended|verify now|act now|"
        r"limited time|claim your prize|permanently closed)\b",
        text, flags=re.I
    ):
        indicators.append("Contains urgency, pressure, or threat-related language.")

    if any(re.search(r"@|xn--", url, flags=re.I) for url in urls):
        indicators.append("A URL has an unusual pattern that deserves inspection.")

    if not indicators:
        indicators.append(
            "No basic warning indicators were found. This does not prove the document is safe."
        )
    return indicators, len(urls)


HTML = r"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI-Based Phishing Document Detection</title>
<style>
*{box-sizing:border-box}
body{margin:0;font-family:Arial,sans-serif;background:#f2f5fa;color:#182235}
header{background:#102746;color:white;padding:28px 16px;text-align:center}
header h1{margin:0 0 10px;font-size:27px}
header p{margin:0;color:#d7e4f6}
main{max-width:780px;margin:28px auto;padding:0 16px}
.card{background:white;padding:24px;border-radius:14px;box-shadow:0 4px 18px #172b4d12;margin-bottom:18px}
h2{margin-top:0;font-size:20px}
input[type=file]{display:block;width:100%;margin:18px 0;padding:12px;border:1px solid #cbd5e1;border-radius:8px}
button{background:#1764c0;color:white;border:0;border-radius:8px;padding:12px 20px;font-size:16px;cursor:pointer}
button:hover{background:#104d96}
.note{color:#586579;font-size:14px;line-height:1.5}
.error{background:#fff0f0;border-left:4px solid #c62828;padding:12px;border-radius:6px}
.result{border-left:5px solid #1764c0;padding:14px;background:#f7faff;border-radius:8px}
.result.phishing{border-color:#c62828}
.result.legitimate{border-color:#22834b}
.tag{display:inline-block;padding:6px 10px;border-radius:20px;font-weight:bold;background:#e5e7eb}
.tag.phishing{background:#ffe0e0;color:#a11818}
.tag.legitimate{background:#dcfce7;color:#166534}
li{margin:8px 0}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f7fb;padding:12px;border-radius:8px;max-height:260px;overflow:auto}
footer{text-align:center;color:#64748b;font-size:13px;padding:12px 20px 28px}
</style>
</head>
<body>
<header>
<h1>AI-Based Phishing Document Detection</h1>
<p>Document analysis using NLP, TF-IDF and Logistic Regression</p>
</header>
<main>
<section class="card">
<h2>Upload a document</h2>
<p>Supported formats: PDF, DOCX and TXT. Maximum size: 5 MB.</p>
<form method="post" enctype="multipart/form-data">
<input type="file" name="document" accept=".pdf,.docx,.txt" required>
<button type="submit">Analyze Document</button>
</form>
<p class="note">This prototype analyzes extracted text. Scanned PDFs may not contain readable text because OCR is not included. Avoid uploading confidential documents.</p>
</section>
{% if error %}
<section class="card error"><strong>Could not analyze document:</strong> {{ error }}</section>
{% endif %}
{% if result %}
<section class="card">
<h2>Analysis result</h2>
<div class="result {{ result.class_name }}">
<p><strong>File:</strong> {{ result.filename }}</p>
<p><strong>Prediction:</strong> <span class="tag {{ result.class_name }}">{{ result.prediction }}</span></p>
<p><strong>Risk level:</strong> {{ result.risk }}</p>
<p><strong>Model-estimated phishing probability:</strong> {{ result.probability }}%</p>
</div>
<h3>Warning indicators</h3>
<ul>{% for item in result.indicators %}<li>{{ item }}</li>{% endfor %}</ul>
<h3>Extracted text preview</h3>
<pre>{{ result.preview }}</pre>
<p class="note">Probability is an estimate from the trained classifier, not a guarantee of safety or a calibrated real-world risk score. False positives and false negatives are possible.</p>
</section>
{% endif %}
<section class="card">
<h2>About the system</h2>
<p>The text is transformed into TF-IDF features and classified using Logistic Regression. Model evaluation metrics are printed in the terminal when the dataset is large enough.</p>
<p class="note">Training source: {{ dataset_source }} ({{ dataset_rows }} rows). The built-in data is only for demonstrating the workflow, not for claiming reliable accuracy.</p>
</section>
</main>
<footer>Academic prototype — not a malware scanner or a guarantee that files are safe.</footer>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    error = None

    if request.method == "POST":
        uploaded = request.files.get("document")

        if not uploaded or not uploaded.filename:
            error = "Please choose a document."
        else:
            filename = os.path.basename(uploaded.filename)
            extension = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

            if extension not in ALLOWED_EXTENSIONS:
                error = "Unsupported file type. Upload PDF, DOCX, or TXT."
            else:
                content = uploaded.read(app.config["MAX_CONTENT_LENGTH"] + 1)
                if len(content) > app.config["MAX_CONTENT_LENGTH"]:
                    error = "The file is larger than 5 MB."
                elif not content:
                    error = "The uploaded file is empty."
                else:
                    try:
                        text = extract_text(filename, content).strip()
                        if not text:
                            error = (
                                "No readable text found. This may be a scanned or image-only "
                                "document; OCR is not included in this version."
                            )
                        else:
                            prediction = MODEL.predict([text])[0]
                            probabilities = MODEL.predict_proba([text])[0]
                            classes = list(MODEL.classes_)
                            phishing_probability = float(
                                probabilities[classes.index("phishing")]
                            )

                            # Illustrative thresholds; validate them against real data.
                            if phishing_probability >= 0.70:
                                risk = "HIGH"
                            elif phishing_probability >= 0.40:
                                risk = "MEDIUM"
                            else:
                                risk = "LOW"

                            indicators, url_count = find_indicators(text)
                            if url_count == 0:
                                indicators.append(
                                    "No HTTP/HTTPS URLs were detected by the basic URL pattern."
                                )

                            result = {
                                "filename": filename,
                                "prediction": prediction.upper() + " DOCUMENT",
                                "class_name": prediction,
                                "risk": risk,
                                "probability": round(phishing_probability * 100, 1),
                                "indicators": indicators,
                                "preview": text[:5000],
                            }
                    except Exception:
                        app.logger.exception("Document processing failed")
                        error = "The document could not be processed. Check the file and try again."

    return render_template_string(
        HTML, result=result, error=error,
        dataset_rows=DATASET_ROWS, dataset_source=DATASET_SOURCE
    )


@app.errorhandler(413)
def file_too_large(_error):
    return render_template_string(
        HTML, result=None, error="The file is larger than 5 MB.",
        dataset_rows=DATASET_ROWS, dataset_source=DATASET_SOURCE
    ), 413


if __name__ == "__main__":
    # Local run only. On Render/other hosts, gunicorn starts the app instead.
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
