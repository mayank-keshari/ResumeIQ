"""
main.py
-------
Connector script: ties resume_scanner.py and the trained ANN model together.

Workflow
--------
1.  Scan a PDF resume   →  resume_scanner.scan_resume()
2.  Load trained ANN    →  load from  ann_model_weights.npz  (saved by the notebook)
3.  Predict job role    →  ANN forward pass → softmax → ranked job list
4.  Print / return results

Usage
-----
    # Train the model first (run ann_model.ipynb or the train-only helper):
    python main.py --train

    # Scan a resume and predict (model must already be trained):
    python main.py --predict path/to/resume.pdf

    # Train + predict in one shot:
    python main.py --train --predict path/to/resume.pdf

    # Manually provide skills (comma-separated) for prediction:
    python main.py --skills "python, machine learning, sql, pandas"
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from resume_scanner import scan_resume, ALL_SKILLS

# ── Constants (must stay in sync with ann_model.ipynb) ────────────────────────

JOBS = [
    "Software Engineer", "Data Scientist", "Web Developer", "DevOps Engineer",
    "Machine Learning Engineer", "Data Analyst", "Cybersecurity Analyst",
    "Cloud Architect", "Product Manager", "UX Designer",
    "Database Administrator", "Network Engineer", "AI Researcher",
    "Full Stack Developer", "Business Analyst",
]

WEIGHTS_FILE = Path(__file__).parent / "ann_model_weights.npz"

# Job → core skills mapping (mirrors the notebook's dataset generator)
JOB_SKILLS = {
    "Software Engineer":         ["python","java","c++","golang","rust","git","agile","rest api","sql","linux"],
    "Data Scientist":            ["python","machine learning","deep learning","pandas","numpy","scikit-learn","tensorflow","pytorch","sql","data analysis","matplotlib"],
    "Web Developer":             ["javascript","typescript","react","angular","vue","html","css","nodejs","rest api","git","webpack","sass"],
    "DevOps Engineer":           ["docker","kubernetes","aws","azure","gcp","terraform","jenkins","ci/cd","linux","bash","python","git"],
    "Machine Learning Engineer": ["python","machine learning","deep learning","tensorflow","pytorch","keras","nlp","computer vision","docker","aws"],
    "Data Analyst":              ["sql","python","r","tableau","power bi","excel","pandas","numpy","data analysis","matplotlib","postgresql"],
    "Cybersecurity Analyst":     ["network security","penetration testing","firewalls","cryptography","siem","vulnerability assessment","linux","python","bash"],
    "Cloud Architect":           ["aws","azure","gcp","docker","kubernetes","terraform","linux","ci/cd","bash"],
    "Product Manager":           ["agile","scrum","project management","communication","leadership","user research","rest api","sql","tableau"],
    "UX Designer":               ["figma","sketch","user research","wireframing","prototyping","adobe xd","html","css","communication"],
    "Database Administrator":    ["sql","mysql","postgresql","mongodb","redis","cassandra","python","linux","bash","data analysis"],
    "Network Engineer":          ["network security","firewalls","linux","bash","cryptography","siem","c++","python","communication"],
    "AI Researcher":             ["python","machine learning","deep learning","tensorflow","pytorch","keras","nlp","computer vision","numpy","c++"],
    "Full Stack Developer":      ["javascript","typescript","react","nodejs","python","sql","html","css","rest api","git","mongodb","docker"],
    "Business Analyst":          ["sql","tableau","power bi","excel","data analysis","communication","project management","agile","python","r"],
}


# ── ANN helpers ───────────────────────────────────────────────────────────────

def relu(x):
    return np.maximum(0, x)

def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()

def forward(weights: dict, x: np.ndarray) -> np.ndarray:
    """One forward pass through the two-layer ANN."""
    z1 = weights["W1"] @ x + weights["b1"]
    a1 = relu(z1)
    z2 = weights["W2"] @ a1 + weights["b2"]
    return softmax(z2)


# ── Model persistence ─────────────────────────────────────────────────────────

def load_weights(path: Path = WEIGHTS_FILE) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Model weights not found at '{path}'.\n"
            "Run the notebook (ann_model.ipynb) to train and save the model first,\n"
            "or run:  python main.py --train"
        )
    data = np.load(str(path))
    return {k: data[k] for k in data.files}


# ── Inline training (mirrors notebook logic, no Jupyter required) ─────────────

def train_and_save(epochs: int = 80, lr: float = 0.08, hidden: int = 32,
                   save_path: Path = WEIGHTS_FILE) -> dict:
    """
    Generate the 300-sample dataset, train the ANN with SGD, and save weights.
    This replicates notebook Cell 4 so main.py can train without Jupyter.
    """
    import random

    print("[train] Generating dataset (300 samples) …")
    rng = random.Random(42)

    def _rng():
        return rng.random()

    samples, labels_idx = [], []
    job_idx = {j: i for i, j in enumerate(JOBS)}

    for i in range(300):
        job = JOBS[i % len(JOBS)]
        core = JOB_SKILLS[job]
        n_core = 3 + int(_rng() * 4)
        chosen = random.sample(core, min(n_core, len(core)))
        n_rand = 1 + int(_rng() * 3)
        extra  = random.sample(ALL_SKILLS, n_rand)
        skill_set = list(set(chosen + extra))
        vec = np.array([1 if s in skill_set else 0 for s in ALL_SKILLS], dtype=np.float32)
        samples.append(vec)
        labels_idx.append(job_idx[job])

    n_in, n_h, n_out = len(ALL_SKILLS), hidden, len(JOBS)

    # Xavier initialisation
    np.random.seed(7)
    W1 = np.random.randn(n_h, n_in)  * np.sqrt(2 / n_in)
    b1 = np.zeros(n_h)
    W2 = np.random.randn(n_out, n_h) * np.sqrt(2 / n_h)
    b2 = np.zeros(n_out)

    print(f"[train] Training ANN  ({n_in}→{n_h}→{n_out})  for {epochs} epochs …")
    for ep in range(epochs):
        order = list(range(300))
        random.shuffle(order)
        correct = 0
        ep_lr = lr * (1 - ep / epochs * 0.5)   # linear LR decay

        for idx in order:
            x, y = samples[idx], labels_idx[idx]

            # forward
            z1 = W1 @ x + b1
            a1 = np.maximum(0, z1)
            z2 = W2 @ a1 + b2
            exp_z = np.exp(z2 - z2.max())
            a2 = exp_z / exp_z.sum()

            pred = int(a2.argmax())
            if pred == y:
                correct += 1

            # backward
            dz2 = a2.copy(); dz2[y] -= 1
            dW2 = np.outer(dz2, a1); db2 = dz2
            da1 = W2.T @ dz2
            dz1 = da1 * (z1 > 0).astype(float)
            dW1 = np.outer(dz1, x);  db1 = dz1

            W2 -= ep_lr * dW2; b2 -= ep_lr * db2
            W1 -= ep_lr * dW1; b1 -= ep_lr * db1

        if (ep + 1) % 10 == 0:
            acc = correct / 300
            print(f"  epoch {ep+1:3d}/{epochs}  accuracy={acc*100:.1f}%")

    weights = {"W1": W1, "b1": b1, "W2": W2, "b2": b2}
    np.savez(str(save_path), **weights)
    print(f"[train] Weights saved → {save_path}")
    return weights


# ── Prediction ────────────────────────────────────────────────────────────────

def predict(skills: list[str], weights: dict, top_n: int = 5) -> list[dict]:
    """
    Given a list of skill strings, return the top-N job predictions.
    Each entry: {"job": str, "confidence": float, "matched_skills": list[str]}
    """
    skill_set = set(s.lower() for s in skills)
    x = np.array([1 if s in skill_set else 0 for s in ALL_SKILLS], dtype=np.float32)
    probs = forward(weights, x)

    ranked = sorted(enumerate(probs), key=lambda t: t[1], reverse=True)[:top_n]
    results = []
    for job_i, prob in ranked:
        job = JOBS[job_i]
        matched = [s for s in JOB_SKILLS.get(job, []) if s in skill_set]
        results.append({
            "job"           : job,
            "confidence"    : round(float(prob) * 100, 2),
            "matched_skills": matched,
        })
    return results


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Resume Scanner + ANN Job Recommender")
    parser.add_argument("--train",   action="store_true", help="Train the ANN and save weights")
    parser.add_argument("--predict", metavar="PDF",       help="Path to resume PDF to predict")
    parser.add_argument("--skills",  type=str,            help='Comma-separated skills for manual prediction, e.g. "python, sql, docker"')
    args = parser.parse_args()

    if not args.train and not args.predict and not args.skills:
        parser.print_help()
        sys.exit(0)

    weights = None

    # ── 1. Train ──────────────────────────────────────────────────────────────
    if args.train:
        weights = train_and_save()

    # ── 2. Predict from PDF ────────────────────────────────────────────────────
    if args.predict:
        if weights is None:
            weights = load_weights()

        scan = scan_resume(args.predict)
        if not scan["skills"]:
            print("[main] No skills found in the resume. Exiting.")
            sys.exit(1)

        predictions = predict(scan["skills"], weights)

        print("\n═══════════════════════════════════════════════════════")
        print("  JOB RECOMMENDATION RESULTS")
        print("═══════════════════════════════════════════════════════")
        print(f"  Resume    : {scan['pdf_path']}")
        print(f"  Skills    : {scan['skills']}")
        print("───────────────────────────────────────────────────────")
        for rank, p in enumerate(predictions, 1):
            bar = "█" * int(p["confidence"] / 5)
            print(f"  #{rank}  {p['job']:<30}  {p['confidence']:5.1f}%  {bar}")
            if p["matched_skills"]:
                print(f"      Matched skills: {', '.join(p['matched_skills'])}")
        print("═══════════════════════════════════════════════════════\n")

        out = {
            "pdf": scan["pdf_path"],
            "extracted_skills": scan["skills"],
            "predictions": predictions,
        }
        out_path = Path(args.predict).stem + "_predictions.json"
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)
        print(f"[main] Full results saved → {out_path}")

    # ── 3. Predict from manual skill input ────────────────────────────────────
    if args.skills:
        if weights is None:
            weights = load_weights()

        # Parse comma-separated skills and strip whitespace
        manual_skills = [s.strip().lower() for s in args.skills.split(",") if s.strip()]

        # Validate against known skill vocabulary
        valid   = [s for s in manual_skills if s in ALL_SKILLS]
        unknown = [s for s in manual_skills if s not in ALL_SKILLS]

        if unknown:
            print(f"[main] ⚠ Unknown skills (ignored): {unknown}")
            print(f"[main] Known skill vocabulary ({len(ALL_SKILLS)} skills):")
            print(f"       {', '.join(ALL_SKILLS)}")

        if not valid:
            print("[main] No valid skills provided. Exiting.")
            sys.exit(1)

        predictions = predict(valid, weights)

        print("\n═══════════════════════════════════════════════════════")
        print("  JOB RECOMMENDATION RESULTS  (manual skill input)")
        print("═══════════════════════════════════════════════════════")
        print(f"  Skills    : {valid}")
        print("───────────────────────────────────────────────────────")
        for rank, p in enumerate(predictions, 1):
            bar = "█" * int(p["confidence"] / 5)
            print(f"  #{rank}  {p['job']:<30}  {p['confidence']:5.1f}%  {bar}")
            if p["matched_skills"]:
                print(f"      Matched skills: {', '.join(p['matched_skills'])}")
        print("═══════════════════════════════════════════════════════\n")

        out = {
            "manual_skills": valid,
            "predictions": predictions,
        }
        out_path = "manual_skills_predictions.json"
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)
        print(f"[main] Full results saved → {out_path}")


if __name__ == "__main__":
    main()
