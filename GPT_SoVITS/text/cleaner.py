import os

from text import symbols2
from text.punctuation import normalize_punctuation

_LANGUAGE_MODULE_MAP = {"ja": "japanese", "en": "english", "ko": "korean"}


def clean_text(text, language, version=None):
    if version is None:
        version = os.environ.get("version", "v2")
    symbols = symbols2.symbols

    if language not in _LANGUAGE_MODULE_MAP:
        language = "en"
        text = " "
    language_module = __import__("text." + _LANGUAGE_MODULE_MAP[language], fromlist=[_LANGUAGE_MODULE_MAP[language]])
    if hasattr(language_module, "text_normalize"):
        norm_text = language_module.text_normalize(text)
    else:
        norm_text = normalize_punctuation(text)
    word2ph = None
    if language == "ko":
        phones, word2ph, norm_text = language_module.g2p_with_alignment(norm_text)
    elif language == "en":
        phones = language_module.g2p(norm_text)
        if len(phones) < 4:
            phones = [","] + phones
    else:
        phones = language_module.g2p(norm_text)
    phones = ["UNK" if ph not in symbols else ph for ph in phones]
    return phones, word2ph, norm_text
