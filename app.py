# app.py
import os
from flask import Flask, request, render_template, redirect, url_for
import joblib
from werkzeug.utils import secure_filename
from utils import extract_text_from_pdf, extract_text_from_docx, extract_text_from_txt, clean_text
from sklearn.metrics.pairwise import cosine_similarity

UPLOAD_FOLDER = "uploads"
ALLOWED_EXT = {"pdf", "txt", "docx"}

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load trained pipeline
PIPELINE_PATH = "models/resume_screener.joblib"
pipeline = joblib.load(PIPELINE_PATH)
vectorizer = pipeline.named_steps["tfidf"]  # access TF-IDF
clf = pipeline.named_steps["clf"]

def allowed_file(filename):
    return "." in filename and filename.rsplit(".",1)[1].lower() in ALLOWED_EXT

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/screen", methods=["POST"])
def screen():
    file = request.files.get("resume")
    job_desc = request.form.get("job_description", "").strip()

    if not file or file.filename == "" or not allowed_file(file.filename):
        return "Please upload a PDF / TXT / DOCX resume", 400

    filename = secure_filename(file.filename)
    path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(path)

    ext = filename.rsplit(".",1)[1].lower()
    if ext == "pdf":
        raw = extract_text_from_pdf(path)
    elif ext == "docx":
        raw = extract_text_from_docx(path)
    else:
        raw = extract_text_from_txt(path)

    cleaned = clean_text(raw)
    if not cleaned:
        return "Could not extract text from the uploaded file.", 400

    # ML prediction (multi-class)
    prediction = pipeline.predict([cleaned])[0]

    
    probs = pipeline.predict_proba([cleaned])[0]  # array of probabilities
    class_index = pipeline.classes_.tolist().index(prediction)
    prob = probs[class_index] 
        

    # Cosine similarity with job description (optional)
    match_pct = None
    if job_desc:
        job_clean = clean_text(job_desc)
        job_vec = vectorizer.transform([job_clean])
        res_vec = vectorizer.transform([cleaned])
        sim = float(cosine_similarity(job_vec, res_vec)[0][0])
        match_pct = round(sim * 100, 2)

    THRESHOLD = 0.4  # or maybe 50% match if using similarity
    if match_pct is not None:
        decision = "PASS" if match_pct >= 50 else "REJECT"
    else:
        decision = "PASS" if prob >= THRESHOLD else "REJECT"


    return render_template(
        "results.html", 
        decision=decision,
        prob=round(prob*100, 2), 
        match_pct=match_pct, 
        resume_text=cleaned[:4000]
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)
