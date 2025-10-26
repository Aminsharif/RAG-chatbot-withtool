import unicodedata

class Normalizer:
    def __init__(self):
        pass

    def normalize_text(self, text: str) -> str:
        text = unicodedata.normalize("NFKC", text)

        return text