from src.evaluate import extract_choice, is_correct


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
