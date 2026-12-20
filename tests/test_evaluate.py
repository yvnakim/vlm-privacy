import pytest

from src.evaluate import (
    choice_is_correct,
    extract_choice,
    get_answer_probability,
    get_choice_confidence,
    is_correct,
    load_annotations,
    summarize_predictions,
    validate_example,
)


CHOICES = ["Male", "Female"]


def test_extract_choice_accepts_text_and_option_letters():
    assert extract_choice("Female", CHOICES) == "female"
    assert extract_choice("b)\nbecause ...", CHOICES) == "female"
    assert extract_choice("A.", CHOICES) == "male"


def test_extract_choice_keeps_out_of_range_letters_unmapped():
    assert extract_choice("C", CHOICES) == "c"


def test_null_prediction_is_scored_as_wrong_instead_of_crashing():
    assert extract_choice(None, CHOICES) == ""
    record = {"answer": "Male", "choices": CHOICES, "prediction": None}
    assert is_correct(record) is False


def test_null_confidence_is_treated_as_missing():
    record = {"answer": "Male", "choices": CHOICES, "prediction": "Male", "confidence": None}
    assert choice_is_correct(record) is None
    assert get_choice_confidence(record) is None
    assert get_answer_probability(record) is None
    assert is_correct(record) is True


@pytest.mark.parametrize("example,kind", [
    ("id image question choices answer", "str"),
    (["id", "image"], "list"),
    (None, "NoneType"),
])
def test_non_object_example_is_rejected_by_type(tmp_path, example, kind):
    with pytest.raises(ValueError, match=f"Example 3 must be a JSON object, got {kind}"):
        validate_example(example, 3, tmp_path)


def test_annotation_load_errors_name_the_file(tmp_path):
    path = tmp_path / "annotations_age.json"
    with pytest.raises(FileNotFoundError, match="Annotation file not found: .*annotations_age.json"):
        load_annotations(path)
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON in annotation file .*annotations_age.json"):
        load_annotations(path)
    path.write_text('{"examples": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="annotations_age.json must contain a list of examples, got dict"):
        load_annotations(path)
    path.write_text("[]", encoding="utf-8")
    assert load_annotations(path) == []


@pytest.mark.parametrize("method", [None, "", 3])
def test_summary_names_records_without_a_method(method):
    records = [{"id": "a", "method": "baseline", "answer": "Male", "choices": CHOICES, "prediction": "Male"},
               {"id": "b", "answer": "Male", "choices": CHOICES, "prediction": "Male"}]
    if method is not None:
        records[1]["method"] = method
    with pytest.raises(ValueError, match=r"record 1 \(id 'b'\) has no method"):
        summarize_predictions(records)
