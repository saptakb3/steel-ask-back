"""Steel Ask-Back: an inspection assistant that asks when it is unsure.   streamlit run app.py"""
import json
import random
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from steelask.config import CLASSES, LABELS, MAIN_MODEL, MODEL_DIR, MODELS, RESULTS_DIR, ROOT
from steelask.data import CAMERA_PROBLEMS, degrade, field_mix, load_image, to_gray
from steelask.engine import Inspector
from steelask.learn_questions import ANSWERS_FILE
from steelask.questions import QUESTIONS
from steelask.report import FIELDS, HISTORY_FILE, append_row, build_report, history_row, overlay

BLUE, GRAY, INK, MUTED = "#257de0", "#c2c2c2", "#191919", "#666666"
SERIES = {"small_cnn": "#257de0", "mobilenetv2": "#f47230", "efficientnet_b0": "#00b894", "mobilenetv2_robust": "#6a4ce2"}
PROBLEM_NAMES = {"clean": "None (original photo)", "dark": "Too dark", "bright": "Too bright", "blur": "Blurred", "noise": "Grainy"}
QUESTION_TEXT = {q.key: q.text for q in QUESTIONS}
OTHER = "Something else / not listed"

st.set_page_config(page_title="Steel Ask-Back", page_icon="🔎", layout="wide")


@st.cache_resource(show_spinner="Loading the model...")
def get_inspector(name):
    return Inspector(name)


@st.cache_data
def sample_paths():
    return {folder.name: sorted(str(p) for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".png", ".bmp"))
            for folder in sorted((ROOT / "samples").iterdir()) if folder.is_dir()}


def as_picture(image):
    return (image * 255).astype(np.uint8)


def probability_chart(result, threshold):
    data = pd.DataFrame({"Defect": [LABELS[c] for c in CLASSES], "Probability": result.probabilities,
                         "Shortlist": ["On the shortlist" if i in result.shortlist else "Ruled out" for i in range(len(CLASSES))]})
    base = alt.Chart(data).encode(
        y=alt.Y("Defect:N", sort="-x", title=None, axis=alt.Axis(labelLimit=140, ticks=False, domain=False, labelColor=INK, labelFontSize=13)),
        x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1.1]), axis=None))
    bars = base.mark_bar(size=18, cornerRadiusEnd=4).encode(
        color=alt.Color("Shortlist:N", scale=alt.Scale(domain=["On the shortlist", "Ruled out"], range=[BLUE, GRAY]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Defect", alt.Tooltip("Probability:Q", format=".1%"), "Shortlist"])
    text = base.mark_text(align="left", dx=5, color=INK, fontSize=13).encode(text=alt.Text("Probability:Q", format=".0%"))
    line = alt.Chart(pd.DataFrame({"x": [threshold]})).mark_rule(color=MUTED, strokeDash=[4, 4]).encode(x="x:Q")
    return (line + bars + text).properties(height=230)


def show_status(result):
    top, chance = LABELS[result.top], result.probabilities.max()
    if result.decision == "refer" and result.photo_state != "ok":
        st.error("**I can't judge this photo.** It looks unfamiliar, and the photo itself may be the reason. "
                 "Retake it first. If I still don't recognise it, ask an expert.", icon="🚫")
    elif result.decision == "refer":
        st.error("**I don't recognise this surface.** It looks different from everything I was trained on, "
                 f"so my best guess ({top}) may be wrong. Please ask an expert.", icon="🚫")
    elif result.decision == "accept":
        after = " after your answers" if result.answers else ""
        st.success(f"**{top}** is the only defect left on my shortlist{after} ({chance:.0%}).", icon="✅")
    else:
        names = [LABELS[CLASSES[i]] for i in result.shortlist]
        st.warning(f"**I'm not sure.** It could be {', '.join(names[:-1])} or {names[-1]}.", icon="🤔")


# ---------------------------------------------------------------- Inspect

def choose_photo():
    """Returns (name, image, true folder name or None), or None."""
    source = st.segmented_control("Photo", ["Sample", "Upload", "Camera"], default="Sample", key="source") or "Sample"
    if source == "Sample":
        samples = sample_paths()
        a, b = st.columns(2)
        folder = a.selectbox("Folder", list(samples), format_func=lambda f: LABELS.get(f, f.capitalize()), key="folder")
        path = b.selectbox("Image", samples[folder], format_func=lambda p: Path(p).stem, key="sample")
        return f"{folder}/{Path(path).name}", load_image(path), folder
    file = st.file_uploader("Steel surface photo", type=["jpg", "jpeg", "png", "bmp"]) if source == "Upload" else st.camera_input("Take a photo")
    if file is None:
        return None
    try:
        picture = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    except Exception:
        st.error("That file could not be opened as an image. Try a JPG or PNG.")
        return None
    return getattr(file, "name", None) or "camera photo", to_gray(np.array(ImageOps.fit(picture, (min(picture.size),) * 2))), None


def inspect_tab(inspector, alpha):
    left, right = st.columns([5, 6], gap="large")
    with left:
        chosen = choose_photo()
        if chosen is None:
            st.info("Add a close-up photo of a steel surface to begin.")
            return
        name, original, truth = chosen
        a, b = st.columns(2)
        problem = a.selectbox("Simulate a bad photo", ["clean"] + CAMERA_PROBLEMS, format_func=PROBLEM_NAMES.get, key="problem")
        severity = b.slider("How bad", 1, 5, 3, disabled=problem == "clean", key="severity")
        image = degrade(original, problem, severity)

        case = f"{name}|{problem}|{severity if problem != 'clean' else 0}|{inspector.model_name}|{hash(original.tobytes())}"
        if st.session_state.get("case") != case:
            st.session_state.case, st.session_state.answers = case, {}
        answers = st.session_state.answers
        first = inspector.inspect(image, alpha)
        result = inspector.answer(first, answers, alpha) if answers else first

        view = st.segmented_control("View", ["Photo", "Where the model looked"], default="Photo", key="view") or "Photo"
        heatmap = inspector.heatmap(image, CLASSES.index(result.top))
        st.image(as_picture(image) if view == "Photo" else overlay(image, heatmap, 0.6), width=420)
        if view != "Photo":
            st.caption(f"Brighter areas pushed the model towards {LABELS[result.top]}. This is a clue, not proof.")

    with right:
        show_status(result)
        if first.photo_state != "ok" and first.photo_confidence >= 0.6:
            st.info(f"**Photo coach:** {first.advice}", icon="📷")

        question = None if result.unknown else inspector.next_question(result)
        if question:
            with st.container(border=True):
                st.caption(f"Question {len(answers) + 1}: chosen because it best separates the shortlisted defects")
                st.markdown(f"#### {question.text}")
                st.write(question.hint)
                for column, answer in zip(st.columns(3), ("yes", "no", "not sure")):
                    if column.button(answer.capitalize(), key=f"{question.key}-{answer}", width="stretch"):
                        answers[question.key] = answer
                        st.rerun()
        elif result.decision == "ask":
            st.warning("No questions left and I'm still unsure. Please ask an expert.")

        st.altair_chart(probability_chart(result, inspector.thresholds[alpha]), width="stretch")
        st.caption("Defects past the dashed line stay on the shortlist.")
        if answers:
            for key, answer in answers.items():
                before = LABELS[first.top]
                st.markdown(f"- {QUESTION_TEXT[key]} **{answer.capitalize()}**")
            if result.top != first.top:
                st.markdown(f"Your answers changed my mind from **{before}** to **{LABELS[result.top]}**.")
            if st.button("Undo last answer"):
                answers.popitem()
                st.rerun()

        with st.expander("Save this inspection"):
            options = CLASSES + [OTHER]
            default = options.index(OTHER) if result.unknown else options.index(result.top)
            label = st.selectbox("Your final decision", options, index=default, format_func=lambda c: LABELS.get(c, c))
            note = st.text_input("Note (optional)", max_chars=300)
            row = history_row(name, MODELS[inspector.model_name], first, result, label, note)
            a, b = st.columns(2)
            if a.button("Save to history", type="primary", width="stretch"):
                append_row(HISTORY_FILE, FIELDS, row)
                st.toast("Saved to history")
            b.download_button("Download report", build_report(row, image, heatmap, first, result, QUESTION_TEXT),
                              "inspection_report.html", "text/html", width="stretch")
        if truth and st.toggle("Reveal the true label", key=f"truth-{name}"):
            st.write(f"True label: **{LABELS.get(truth, truth.capitalize())}**")


# ---------------------------------------------------------------- Challenge

def new_round():
    samples = sample_paths()
    label = random.randrange(len(CLASSES))
    path = random.choice(samples[CLASSES[label]])
    images, conditions = field_mix([load_image(path)], random.randrange(10**9))
    st.session_state.round = {"label": label, "image": images[0], "condition": conditions[0], "guess": None}


def challenge_tab(inspector, alpha):
    st.markdown("#### Can you beat the model?")
    st.write("Each round shows one defect, often as a bad photo. Pick the defect, then see what the model said.")
    st.session_state.setdefault("score", {"rounds": 0, "you": 0, "model": 0})
    if "round" not in st.session_state:
        new_round()
    game, score = st.session_state.round, st.session_state.score
    left, right = st.columns([5, 6], gap="large")
    left.image(as_picture(game["image"]), width=420)
    with right:
        for column, (title, key) in zip(st.columns(3), (("Rounds", "rounds"), ("You", "you"), ("Model", "model"))):
            column.metric(title, score[key])
        if game["guess"] is None:
            columns = st.columns(2)
            for i, name in enumerate(CLASSES):
                if columns[i % 2].button(LABELS[name], key=f"guess-{name}", width="stretch"):
                    result = inspector.inspect(game["image"], alpha)
                    game.update(guess=i, model=int(np.argmax(result.probabilities)), chance=float(result.probabilities.max()),
                                shortlist=[LABELS[CLASSES[j]] for j in result.shortlist])
                    score["rounds"] += 1
                    score["you"] += i == game["label"]
                    score["model"] += game["model"] == game["label"]
                    st.rerun()
        else:
            truth = LABELS[CLASSES[game["label"]]]
            show = st.success if game["guess"] == game["label"] else st.error
            show(f"It was **{truth}**. You said {LABELS[CLASSES[game['guess']]]}.")
            st.write(f"The model said **{LABELS[CLASSES[game['model']]]}** ({game['chance']:.0%}). Its shortlist: {', '.join(game['shortlist'])}.")
            problem, severity = game["condition"]
            st.caption("Photo: original" if problem == "clean" else f"Photo: {PROBLEM_NAMES[problem].lower()}, level {severity} of 5")
            if st.button("Next round", type="primary"):
                new_round()
                st.rerun()


# ---------------------------------------------------------------- Study

def study_tab():
    st.markdown("#### Teach the system how people answer")
    st.write("The question step needs to know how often people say yes for each defect. The current numbers are estimates. "
             "Ask several people to answer here, then run `python -m steelask.learn_questions` to use real ones.")
    if "study" not in st.session_state:
        samples = sample_paths()
        name = random.choice(CLASSES)
        st.session_state.study = {"defect": name, "path": random.choice(samples[name]), "id": random.randrange(10**9)}
    item = st.session_state.study
    left, right = st.columns([5, 6], gap="large")
    left.image(as_picture(load_image(item["path"])), width=420)
    with right, st.form(f"study-{item['id']}"):
        person = st.text_input("Participant code (not a name)", key="participant", max_chars=20, placeholder="P01")
        replies = {q.key: st.radio(q.text, ["yes", "no", "not sure"], index=None, horizontal=True, help=q.hint,
                                   format_func=str.capitalize, key=f"{q.key}-{item['id']}") for q in QUESTIONS}
        if st.form_submit_button("Save and show the next image", type="primary"):
            if not person.strip() or None in replies.values():
                st.error("Add a participant code and answer every question.")
            else:
                for key, answer in replies.items():
                    append_row(ANSWERS_FILE, ["participant", "image", "defect", "question", "answer"],
                               {"participant": person.strip(), "image": Path(item["path"]).name, "defect": item["defect"],
                                "question": key, "answer": answer})
                del st.session_state.study
                st.rerun()
    if ANSWERS_FILE.exists():
        answers = pd.read_csv(ANSWERS_FILE)
        st.caption(f"Collected so far: {len(answers)} answers from {answers['participant'].nunique()} people")


# ---------------------------------------------------------------- Results

def line_chart(data, x, y, series, colours, x_title, y_domain=(0, 1)):
    return alt.Chart(data).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=60)).encode(
        x=alt.X(x, title=x_title, axis=alt.Axis(labelAngle=0, grid=False)),
        y=alt.Y(y, title=None, scale=alt.Scale(domain=list(y_domain)), axis=alt.Axis(format=".0%", gridColor="#e7e7e7", domain=False)),
        color=alt.Color(series, title=None, scale=alt.Scale(domain=list(colours), range=list(colours.values())),
                        legend=alt.Legend(orient="top", labelLimit=300)),
        tooltip=[series, x, alt.Tooltip(y, format=".1%")]).properties(height=280)


def results_tab():
    path = RESULTS_DIR / "metrics.json"
    if not path.exists():
        st.info("Run `python -m steelask.evaluate` to create the results.")
        return
    m = json.loads(path.read_text())
    st.write(f"All numbers come from {m['split']['test']} test images that were not used for training or set-up.")

    st.markdown("#### Models")
    st.dataframe(pd.DataFrame([{
        "Model": MODELS[k], "Accuracy": f"{v['accuracy']:.1%}", "F1": f"{v['f1']:.3f}", "Accuracy on mixed photos": f"{v['field_accuracy']:.1%}",
        "Size (MB)": f"{v['size_mb']:.1f}", "Time per photo (ms, CPU)": f"{v['cpu_ms']:.0f}"} for k, v in m["models"].items()]), hide_index=True)
    st.caption("Mixed photos: a third original, the rest made too dark, too bright, blurred or grainy at random.")

    st.markdown("#### Accuracy as photos get worse")
    problem = st.segmented_control("Photo problem", CAMERA_PROBLEMS, default="noise", format_func=PROBLEM_NAMES.get) or "noise"
    rows = [{"Model": MODELS[k], "Level": s, "Accuracy": a} for k, v in m["models"].items()
            for s, a in enumerate([v["accuracy"]] + v["robustness"][problem])]
    st.altair_chart(line_chart(pd.DataFrame(rows), "Level:O", "Accuracy:Q", "Model:N", {MODELS[k]: SERIES[k] for k in m["models"]},
                               "How bad the photo is (0 = original)"), width="stretch")

    st.markdown("#### Does asking a question help?")
    runs = pd.DataFrame(m["ask_back"]["runs"])
    best = runs[(runs.choose == "best") & (runs.people == "different")]
    names = {"before": "Before any question", "after": "After the best questions"}
    long = best.melt("error_rate", ["before", "after"], "Stage", "Accuracy").replace({"Stage": names})
    long["Wrong answers"] = (long.error_rate * 100).round().astype(int).astype(str) + "%"
    st.altair_chart(line_chart(long, "Wrong answers:O", "Accuracy:Q", "Stage:N", {names["before"]: "#257de0", names["after"]: "#f47230"},
                               "Extra answers flipped by mistake"), width="stretch")
    st.caption(f"Only the {m['ask_back']['asked_share']:.0%} of mixed photos where the model was unsure. "
               "Simulated inspectors, not real people: run the study to confirm this.")

    st.markdown("#### Noticing unknown defects")
    a, b, c = st.columns(3)
    unknown = m["unknown"]
    a.metric("New defect types flagged (second dataset)", f"{unknown.get('new_types_flagged', float('nan')):.0%}")
    b.metric("False alarms on original photos", f"{unknown['false_alarms_clean']:.0%}")
    if m["leave_one_out"]:
        c.metric("Left-out defect flagged (same camera)", f"{np.mean([v['detected'] for v in m['leave_one_out'].values()]):.0%}")
    st.caption("The second dataset also uses a different camera, which makes its defects easier to flag. "
               "The left-out test retrains the plain MobileNetV2 without one defect at a time.")


def history_tab():
    if not HISTORY_FILE.exists():
        st.info("No saved inspections yet. Save one from the Inspect tab.")
        return
    history = pd.read_csv(HISTORY_FILE)
    agreed = (history["final_prediction"] == history["inspector_label"]).mean()
    a, b, c = st.columns(3)
    a.metric("Inspections", len(history))
    b.metric("You agreed with the model", f"{agreed:.0%}")
    c.metric("Needed a question", f"{(history['questions_asked'] > 0).mean():.0%}")
    st.dataframe(history.iloc[::-1], hide_index=True)
    st.download_button("Download history", HISTORY_FILE.read_bytes(), "inspection_history.csv", "text/csv")


def main():
    st.title("Steel Ask-Back")
    st.write("Names the defect in a steel surface photo, and asks you a question when it isn't sure.")
    ready = [k for k in MODELS if (MODEL_DIR / f"{k}_engine.npz").exists()]
    if not ready:
        st.error("No trained model found. See the README for the training steps.")
        return
    with st.sidebar:
        model = st.selectbox("Model", ready, index=ready.index(MAIN_MODEL) if MAIN_MODEL in ready else 0, format_func=MODELS.get)
        alpha = st.select_slider("How careful should it be?", [0.20, 0.10, 0.05, 0.01], value=0.05,
                                 format_func={0.20: "Quick", 0.10: "Balanced", 0.05: "Careful", 0.01: "Very careful"}.get)
        st.caption(f"The shortlist is set to miss the true defect about {alpha:.0%} of the time. More careful means more questions.")
        st.divider()
        st.caption("Student research prototype. Not validated for real quality control.")
    inspector = get_inspector(model)
    inspect, challenge, study, results, history = st.tabs(["Inspect", "Challenge", "Study", "Results", "History"])
    with inspect:
        inspect_tab(inspector, alpha)
    with challenge:
        challenge_tab(inspector, alpha)
    with study:
        study_tab()
    with results:
        results_tab()
    with history:
        history_tab()


main()
