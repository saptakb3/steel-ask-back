import json

import numpy as np
import pytest

from steelask import report
from steelask.config import CLASSES, MODEL_DIR, ROOT
from steelask.data import CAMERA_PROBLEMS, degrade, field_mix, load_image, to_gray
from steelask.engine import Inspection
from steelask.learn_questions import learn
from steelask.questions import QUESTIONS, QuestionEngine
from steelask.shortlist import conformal_threshold, make_shortlist


@pytest.fixture
def image():
    return load_image(sorted((ROOT / "samples" / "scratches").glob("*.jpg"))[0])


def test_any_image_becomes_square_gray():
    for shape in ((50, 50), (300, 300, 3), (64, 64, 4)):
        result = to_gray(np.full(shape, 128, np.uint8))
        assert result.shape == (200, 200) and result.dtype == np.float32
        assert np.allclose(result, 128 / 255, atol=0.01)


def test_degrade(image):
    assert np.array_equal(degrade(image, "dark", 0), image)
    for problem in CAMERA_PROBLEMS:
        bad = degrade(image, problem, 5)
        assert bad.min() >= 0 and bad.max() <= 1 and not np.allclose(bad, image)
    assert degrade(image, "dark", 3).mean() < image.mean() < degrade(image, "bright", 3).mean()


def test_field_mix_is_repeatable(image):
    a, b = field_mix([image] * 5, 1), field_mix([image] * 5, 1)
    assert a[1] == b[1] and all(np.array_equal(x, y) for x, y in zip(a[0], b[0]))


def test_conformal_threshold_reaches_its_coverage():
    rng = np.random.default_rng(0)

    def draw(n):
        p = rng.dirichlet(np.full(6, 0.4), n)
        return p, np.array([rng.choice(6, p=row) for row in p])

    threshold = conformal_threshold(*draw(4000), alpha=0.1)
    p, y = draw(4000)
    coverage = np.mean([label in make_shortlist(row, threshold) for row, label in zip(p, y)])
    assert 0.88 < coverage < 0.93


def test_too_little_calibration_data_keeps_everything():
    assert conformal_threshold(np.array([[0.9, 0.1]]), np.array([0]), alpha=0.05) == 0


def test_shortlist_is_never_empty():
    assert make_shortlist(np.array([0.4, 0.3, 0.3]), 0.9) == [0]


def test_answers_change_the_prediction():
    engine = QuestionEngine()
    p = np.array([0, 0.5, 0, 0, 0, 0.5])
    yes = engine.update(p, {"bright_lines": "yes"})
    no = engine.update(p, {"bright_lines": "no"})
    assert CLASSES[yes.argmax()] == "scratches" and CLASSES[no.argmax()] == "inclusion"
    assert np.isclose(yes.sum(), 1)
    assert np.allclose(engine.update(p, {"bright_lines": "not sure"}), p)
    with pytest.raises(ValueError):
        engine.update(p, {"bright_lines": "maybe"})


def test_best_question_separates_the_shortlist():
    engine = QuestionEngine()
    p = np.array([0.01, 0.48, 0.01, 0.01, 0.01, 0.48])
    assert engine.next_question(p, [1, 5]).key == "bright_lines"
    assert engine.next_question(p, [1, 5], asked=["bright_lines"]).key != "bright_lines"
    assert engine.next_question(p, [1]) is None
    assert engine.next_question(p, [1, 5], asked=[q.key for q in QUESTIONS]) is None
    assert all(engine.information_gain(p, q.key) >= -1e-9 for q in QUESTIONS)


def test_expecting_mistakes_makes_answers_count_less():
    p = np.array([0, 0.5, 0, 0, 0, 0.5])
    trusting = QuestionEngine().update(p, {"bright_lines": "yes"})
    careful = QuestionEngine(slip=0.2).update(p, {"bright_lines": "yes"})
    assert 0.5 < careful[5] < trusting[5]


def test_question_rates_are_valid():
    for q in QUESTIONS:
        assert len(q.yes_rate) == len(CLASSES) and all(0 < r < 1 for r in q.yes_rate)


def test_learning_moves_rates_towards_the_answers():
    rows = [{"defect": "crazing", "question": "dots", "answer": "yes"}] * 40
    rates, used = learn(rows + [{"defect": "crazing", "question": "dots", "answer": "not sure"}])
    assert used == 40 and rates["dots"][0] > 0.9
    assert all(0 < r < 1 for row in rates.values() for r in row)


def test_unfamiliar_beats_every_other_decision():
    p = np.array([0.99, 0.002, 0.002, 0.002, 0.002, 0.002])
    make = lambda familiarity, shortlist: Inspection(p, shortlist, familiarity, "ok", 1.0, "")
    assert make(1.2, [0]).decision == "refer"
    assert make(0.5, [0]).decision == "accept"
    assert make(0.5, [0, 1]).decision == "ask"


def test_report_escapes_typed_text(image):
    p = np.full(6, 1 / 6)
    result = Inspection(p, [0, 1], 0.5, "ok", 1.0, "Fine", {"dots": "yes"})
    row = report.history_row("a.jpg", "MobileNetV2", result, result, "crazing", "<script>alert(1)</script>")
    page = report.build_report(row, image, np.zeros_like(image), result, result, {q.key: q.text for q in QUESTIONS})
    assert "<script>" not in page and "&lt;script&gt;" in page
    assert report.safe_cell("=1+1") == "'=1+1"


@pytest.mark.skipif(not (MODEL_DIR / "mobilenetv2_robust_engine.npz").exists(), reason="model not trained")
def test_full_inspection(image):
    from steelask.engine import Inspector
    inspector = Inspector()
    result = inspector.inspect(image)
    assert np.isclose(result.probabilities.sum(), 1) and result.shortlist
    heatmap = inspector.heatmap(image, 5)
    assert heatmap.shape == image.shape and 0 <= heatmap.min() and heatmap.max() <= 1
    after = inspector.answer(result, {"bright_lines": "yes"})
    assert after.probabilities[5] >= result.probabilities[5]
    json.dumps([int(i) for i in after.shortlist])
