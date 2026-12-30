from src.preprocessing import clean_text

def test_clean_text():
    raw = "WIN!!! FREE 100$ NOW??"
    assert clean_text(raw) == "win free now"

def test_empty_clean_text():
    assert clean_text("") == ""