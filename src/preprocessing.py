import re

def clean_text(text: str) -> str:
    """
    টেক্সট ক্লিনিং ফাংশন:
    1. ছোট হাতের অক্ষরে রূপান্তর (Lowercase)
    2. সংখ্যা এবং স্পেশাল ক্যারেক্টার বাদ দেওয়া
    3. অতিরিক্ত স্পেস কমানো
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text