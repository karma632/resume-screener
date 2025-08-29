# utils.py
import re
from PyPDF2 import PdfReader

def extract_text_from_pdf(path):
    try:
        reader = PdfReader(path)
        parts = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                parts.append(text)
        return "\n".join(parts)
    except Exception as e:
        return ""

def extract_text_from_docx(path):
    try:
        from docx import Document
    except ImportError:
        return ""
    try:
        doc = Document(path)
        return "\n".join([p.text for p in doc.paragraphs])
    except Exception:
        return ""

def extract_text_from_txt(path):
    try:
        with open(path, encoding="utf-8", errors="ignore") as f:
            return f.read()
    except Exception:
        return ""

def clean_text(text):
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r'[\r\n]+', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^a-z0-9\s\.,]', ' ', text)
    return text.strip()
