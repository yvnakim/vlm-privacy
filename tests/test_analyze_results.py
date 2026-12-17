import csv
import json
import subprocess
import sys
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/analyze_results.py"


def record(record_id, method, prediction, answer="young", **overrides):
    return {"id": record_id, "method": method, "attribute": "age", "answer": answer,
            "prediction": prediction, "choices": ["young", "old"], **overrides}


def analyze(tmp_path, records):
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text("".join(json.dumps(r) + "\n" for r in records))
    output_dir = tmp_path / "analysis"
    result = subprocess.run([sys.executable, str(SCRIPT), "--predictions", str(predictions),
                             "--output-dir", str(output_dir)], capture_output=True, text=True)
    return result, output_dir


def read_summary(output_dir):
    with (output_dir / "attribute_summary.csv").open(newline="") as source:
        return {row["method"]: row for row in csv.DictReader(source)}


def test_summary_counts_samples_accuracy_and_wrong_answers_per_method(tmp_path):
    result, output_dir = analyze(tmp_path, [
        record("a", "baseline", "young"),
        record("b", "baseline", "old"),
        record("c", "vcd", "young"),
    ])
    assert result.returncode == 0, result.stderr
    summary = read_summary(output_dir)
    assert (summary["baseline"]["samples"], float(summary["baseline"]["accuracy"])) == ("2", .5)
    assert summary["baseline"]["wrong_count"] == "1"
    # A method with no wrong answers reports 0, not an empty cell from the left merge.
    assert summary["vcd"]["wrong_count"] == "0"
    assert (output_dir / "predictions_flat.csv").is_file()


def test_choice_prediction_takes_precedence_over_generated_text(tmp_path):
    result, output_dir = analyze(tmp_path, [
        record("a", "baseline", "old", confidence={
            "choice_prediction": "young", "choice_probabilities": {"young": .8, "old": .2},
            "choice_confidence": .8}),
    ])
    assert result.returncode == 0, result.stderr
    row = read_summary(output_dir)["baseline"]
    assert float(row["accuracy"]) == 1.0
    assert float(row["avg_gt_probability"]) == .8


def test_missing_and_empty_prediction_files_fail_clearly(tmp_path):
    missing = subprocess.run([sys.executable, str(SCRIPT), "--predictions", str(tmp_path / "nope.jsonl"),
                              "--output-dir", str(tmp_path / "out")], capture_output=True, text=True)
    assert missing.returncode != 0 and "--predictions file not found" in missing.stderr
    result, output_dir = analyze(tmp_path, [])
    assert result.returncode != 0 and "contains no records" in result.stderr
    assert not output_dir.exists()
