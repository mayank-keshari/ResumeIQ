# Resume Scanner + ANN Job Recommender

A fully self-contained pipeline that scans a PDF resume, extracts skills,
and recommends a job role using a two-layer ANN trained from scratch with NumPy.

```
resume_scanner.py  →  main.py  ←→  ann_model.ipynb
                            ↓
                  ann_model_weights.npz
```

---

## Project structure

```
resume_project/
├── resume_scanner.py        # PDF → text → skill list → feature vector
├── ann_model.ipynb          # ANN training, evaluation, weight saving
├── main.py                  # CLI connector (scan + predict)
├── requirements.txt
└── README.md
```

---

## Quick start

### 1 · Install dependencies
```bash
pip install -r requirements.txt
```

### 2 · Train the model (two options)

**Option A — Jupyter notebook (recommended for exploration):**
```bash
jupyter notebook ann_model.ipynb
# Run all cells → weights saved to ann_model_weights.npz
```

**Option B — command line:**
```bash
python main.py --train
```

### 3 · Scan a resume and predict
```bash
python main.py --predict path/to/resume.pdf
```

### 4 · Train + predict in one command
```bash
python main.py --train --predict path/to/resume.pdf
```

---

## ANN architecture

| Layer  | Size | Activation |
|--------|------|------------|
| Input  | 70   | —          |
| Hidden | 32   | ReLU       |
| Output | 15   | Softmax    |

- **70 input features** — one binary flag per skill in the vocabulary  
- **32 hidden neurons** — Xavier-initialised, ReLU activation  
- **15 output classes** — one per job role  
- **Training** — SGD with linearly decaying learning rate over 80 epochs  

---

## Supported job roles (15)

Software Engineer, Data Scientist, Web Developer, DevOps Engineer,
Machine Learning Engineer, Data Analyst, Cybersecurity Analyst,
Cloud Architect, Product Manager, UX Designer, Database Administrator,
Network Engineer, AI Researcher, Full Stack Developer, Business Analyst

---

## OCR support (scanned PDFs)

If your resume is a scanned image (not text-based), install the OCR extras:

```bash
pip install pdf2image pytesseract Pillow
# macOS:         brew install tesseract
# Ubuntu/Debian: sudo apt install tesseract-ocr
```

The scanner will automatically fall back to OCR when text extraction fails.
