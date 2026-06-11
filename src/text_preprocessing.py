import re
import html


def clean_text(text):
    """
    Clean SMS text before model training or prediction.

    Steps:
    1. Convert text to string.
    2. Decode HTML entities.
    3. Convert to lowercase.
    4. Remove URLs.
    5. Remove special characters.
    6. Remove extra spaces.
    """

    text = str(text)

    text = html.unescape(text)

    text = text.lower()

    text = re.sub(r"http\S+|www\S+", " ", text)

    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    text = re.sub(r"\s+", " ", text).strip()

    return text