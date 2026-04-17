"""
resume_scanner.py
-----------------
Extracts skills from a PDF resume using pdfplumber (text-based PDFs)
with a pytesseract OCR fallback for scanned/image-based PDFs.

Usage (standalone):
    python resume_scanner.py path/to/resume.pdf

Usage (as module, called from main.py):
    from resume_scanner import scan_resume
    result = scan_resume("path/to/resume.pdf")
"""

import re
import sys
import json
from pathlib import Path

try:
    import pdfplumber
except ImportError:
    raise ImportError("Install pdfplumber:  pip install pdfplumber")

# ── Master skill vocabulary (must stay in sync with ann_model.ipynb) ──────────
ALL_SKILLS = [
    "python", "java", "javascript", "typescript", "c++", "c#", "golang",
    "rust", "swift", "kotlin",
    "react", "angular", "vue", "nodejs", "django", "flask", "spring", "express",
    "sql", "mysql", "postgresql", "mongodb", "redis", "elasticsearch", "cassandra",
    "aws", "azure", "gcp", "docker", "kubernetes", "terraform", "jenkins",
    "ci/cd", "linux", "bash",
    "machine learning", "deep learning", "tensorflow", "pytorch", "scikit-learn",
    "keras", "nlp", "computer vision",
    "data analysis", "pandas", "numpy", "matplotlib", "tableau", "power bi",
    "excel", "r",
    "html", "css", "sass", "webpack", "git", "agile", "scrum",
    "rest api", "graphql",
    "network security", "penetration testing", "firewalls", "cryptography",
    "siem", "vulnerability assessment",
    "figma", "sketch", "user research", "wireframing", "prototyping", "adobe xd",
    "communication", "leadership", "project management", "problem solving", "teamwork",
]


# ── Text extraction ────────────────────────────────────────────────────────────

def extract_text_pdfplumber(pdf_path: str) -> str:
    """Extract text from a text-based PDF using pdfplumber."""
    text_parts = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts)


def extract_text_ocr(pdf_path: str) -> str:
    """
    OCR fallback for scanned/image-based PDFs.
    Requires:  pip install pytesseract pdf2image pillow
               and Tesseract-OCR installed on the system.
    """
    try:
        from pdf2image import convert_from_path
        import pytesseract
    except ImportError:
        raise ImportError(
            "For scanned PDFs install: pip install pytesseract pdf2image pillow\n"
            "and Tesseract-OCR (https://github.com/tesseract-ocr/tesseract)"
        )
    images = convert_from_path(pdf_path, dpi=200)
    return "\n".join(pytesseract.image_to_string(img) for img in images)


def extract_text(pdf_path: str) -> str:
    """
    Try pdfplumber first; fall back to OCR if the PDF appears to be
    image-based (extracted text is shorter than 50 characters).
    """
    text = extract_text_pdfplumber(pdf_path)
    if len(text.strip()) < 50:
        print("[scanner] Text extraction returned little content – trying OCR fallback …")
        text = extract_text_ocr(pdf_path)
    return text


# ── Skill extraction ───────────────────────────────────────────────────────────

def extract_skills(text: str) -> list[str]:
    """
    Match skills from ALL_SKILLS against the resume text.
    Uses word-boundary regex so 'r' does not match inside 'react',
    and multi-word skills like 'machine learning' are matched as phrases.
    """
    lower = text.lower()
    found = []
    for skill in ALL_SKILLS:
        # Escape special regex chars (e.g. 'c++', 'ci/cd')
        escaped = re.escape(skill)
        pattern = rf"(?<![a-z]){escaped}(?![a-z])"
        if re.search(pattern, lower):
            found.append(skill)
    return found


# ── One-hot feature vector ─────────────────────────────────────────────────────

def skills_to_vector(skills: list[str]) -> list[int]:
    """
    Convert a list of skill strings to a binary feature vector
    aligned with ALL_SKILLS.  This vector is the ANN input.
    """
    skill_set = set(s.lower() for s in skills)
    return [1 if s in skill_set else 0 for s in ALL_SKILLS]


# ── Public API ─────────────────────────────────────────────────────────────────

def scan_resume(pdf_path: str) -> dict:
    """
    Full pipeline: PDF → raw text → skill list → feature vector.

    Returns
    -------
    {
        "pdf_path"      : str,
        "raw_text"      : str,          # full extracted text
        "skills"        : list[str],    # matched skill names
        "feature_vector": list[int],    # binary vector for ANN input
        "num_features"  : int,          # == len(ALL_SKILLS)
    }
    """
    pdf_path = str(Path(pdf_path).resolve())
    print(f"[scanner] Reading: {pdf_path}")

    raw_text = extract_text(pdf_path)
    skills   = extract_skills(raw_text)
    vector   = skills_to_vector(skills)

    print(f"[scanner] Extracted {len(skills)} skill(s): {skills}")

    return {
        "pdf_path"      : pdf_path,
        "raw_text"      : raw_text,
        "skills"        : skills,
        "feature_vector": vector,
        "num_features"  : len(ALL_SKILLS),
    }


# ── CLI entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python resume_scanner.py <path_to_resume.pdf>")
        sys.exit(1)

    result = scan_resume(sys.argv[1])

    print("\n─── Scan Result ───────────────────────────────────────")
    print(f"Skills found  : {result['skills']}")
    print(f"Feature vector: {result['feature_vector']}")
    print(f"Vector length : {result['num_features']}")
    print("────────────────────────────────────────────────────────\n")

    out_path = Path(sys.argv[1]).stem + "_scan_result.json"
    with open(out_path, "w") as f:
        json.dump({k: v for k, v in result.items() if k != "raw_text"}, f, indent=2)
    print(f"[scanner] Saved feature vector → {out_path}")
