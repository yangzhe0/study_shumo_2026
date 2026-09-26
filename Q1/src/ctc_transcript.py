"""CTC targets only: preserve the supplied transcript and all whitespace positions.

Numeric pronunciations are explicit hypotheses for the seven observed numeric
forms. They must be checked against audio; they do not replace the BERT input.
Standalone punctuation and bracketed speaker metadata have no speech interval.
"""
import re

NUMBER_READINGS = {
    "2008": "TWO THOUSAND EIGHT",
    "10TH": "TENTH",
    "1,500": "FIFTEEN HUNDRED",
    "100,000": "ONE HUNDRED THOUSAND",
    "20,000": "TWENTY THOUSAND",
    "50": "FIFTY",
    "1989": "NINETEEN EIGHTY NINE",
}


def prepare_words(transcript):
    annotations = [m.span() for m in re.finditer(r"\[[^\]]*\]", transcript)]
    words = []
    for i, match in enumerate(re.finditer(r"\S+", transcript)):
        raw = match.group()
        upper = raw.replace("’", "'").upper()
        kind = "spoken"
        if any(a <= match.start() < b for a, b in annotations):
            normalized, kind = "", "transcript_annotation"
        elif any(c.isdigit() for c in raw):
            numeric = upper.strip('.,;:!?()[]"')
            if numeric not in NUMBER_READINGS:
                raise ValueError(f"Unspecified numeric pronunciation: {raw!r}")
            normalized, kind = NUMBER_READINGS[numeric], "number_expansion"
        else:
            normalized = re.sub("[^A-Z']", "", upper)
            if not re.search("[A-Z]", normalized):
                normalized, kind = "", "punctuation_only"
        words.append(dict(word_index=i, word=raw, normalized=normalized,
                          char_start=match.start(), char_end=match.end(),
                          alignment_kind=kind, alignment_valid=bool(normalized)))
    if not any(w["alignment_valid"] for w in words):
        raise ValueError("Transcript has no spoken CTC target.")
    return words
