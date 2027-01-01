"""Saves inspections and builds a one-page HTML report."""
import base64
import csv
import html
from datetime import datetime

import cv2
import numpy as np

from .config import CLASSES, LABELS, ROOT

FOLDER = ROOT / "inspections"
HISTORY_FILE = FOLDER / "history.csv"
FIELDS = ["time", "image", "model", "first_prediction", "first_confidence", "questions_asked", "answers",
          "final_prediction", "final_confidence", "decision", "photo", "inspector_label", "note"]


def append_row(path, fields, row):
    path.parent.mkdir(exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if new:
            writer.writeheader()
        writer.writerow({k: safe_cell(v) for k, v in row.items()})


def safe_cell(value):
    """Stops a spreadsheet from running typed text as a formula."""
    text = str(value)
    return "'" + text if text[:1] in ("=", "+", "-", "@") else text


def history_row(name, model, first, final, inspector_label, note):
    return {"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "image": name, "model": model,
            "first_prediction": first.top, "first_confidence": f"{first.probabilities.max():.3f}",
            "questions_asked": len(final.answers), "answers": "; ".join(f"{k}: {v}" for k, v in final.answers.items()),
            "final_prediction": final.top, "final_confidence": f"{final.probabilities.max():.3f}",
            "decision": final.decision, "photo": final.photo_state, "inspector_label": inspector_label, "note": note}


def overlay(image, heatmap, strength=0.45):
    """Heatmap over the photo, as an RGB uint8 array."""
    base = np.repeat((image * 255).astype(np.uint8)[..., None], 3, axis=2)
    colour = cv2.cvtColor(cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    weight = (heatmap * strength)[..., None]
    return (base * (1 - weight) + colour * weight).astype(np.uint8)


def _embed(array):
    if array.ndim == 3:
        array = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", array)[1]).decode()


def build_report(row, image, heatmap, first, final, question_texts):
    e = html.escape
    bars = "".join(
        f"<tr><td>{e(LABELS[c])}</td><td>{first.probabilities[i]:.1%}</td><td>{final.probabilities[i]:.1%}</td>"
        f"<td>{'Yes' if i in final.shortlist else ''}</td></tr>" for i, c in enumerate(CLASSES))
    answers = "".join(f"<li>{e(question_texts[k])} <b>{e(v)}</b></li>" for k, v in final.answers.items()) or "<li>None</li>"
    outcome = {"accept": "One defect type left", "ask": "More than one defect type possible",
               "refer": "Unfamiliar surface: refer to an expert"}[final.decision]
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Inspection report</title>
<style>body{{font:16px/1.5 system-ui,sans-serif;max-width:760px;margin:40px auto;padding:0 20px;color:#191919}}
img{{width:240px;image-rendering:auto;margin-right:16px}}table{{border-collapse:collapse;width:100%}}
td,th{{text-align:left;padding:6px 10px;border-bottom:1px solid #e7e7e7}}small{{color:#666}}</style>
<h1>Surface inspection report</h1><p>{e(row['time'])} &middot; {e(row['image'])} &middot; {e(row['model'])}</p>
<h2>{e(LABELS[final.top])} ({final.probabilities.max():.0%})</h2><p>{e(outcome)}. {e(final.advice)}</p>
<img alt="Inspected photo" src="{_embed((image * 255).astype(np.uint8))}">
<img alt="Photo with heatmap" src="{_embed(overlay(image, heatmap))}">
<h3>Questions and answers</h3><ul>{answers}</ul>
<h3>Probabilities</h3><table><tr><th>Defect</th><th>First look</th><th>After answers</th><th>On shortlist</th></tr>{bars}</table>
<h3>Inspector's decision</h3><p>{e(LABELS.get(row['inspector_label'], row['inspector_label']))}</p><p>{e(row['note'])}</p>
<p><small>Student research prototype. Not validated for production quality control.</small></p></html>"""
