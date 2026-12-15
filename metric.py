"""
Shared edit-level F1 implementation for local scoring and Kaggle.

Source: https://www.kaggle.com/code/robinhad/gec-edit-f1
"""

import re
import unicodedata
from difflib import SequenceMatcher

TOKEN = re.compile("[^\\W_]+(?:['’][^\\W_]+)*|[^\\s]")


def normalize(text):
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n")).strip()


def replacement_edits(source, revised, start, end, revised_start, revised_end):
    """Split word and punctuation changes when the two spans have the same word count."""
    source_words = [i for i in range(start, end) if source[i][0].isalnum()]
    revised_words = [i for i in range(revised_start, revised_end) if revised[i][0].isalnum()]
    if len(source_words) != len(revised_words):
        yield start, end, tuple(revised[revised_start:revised_end])
        return
    for position, revised_position in zip([*source_words, end], [*revised_words, revised_end]):
        before = source[start:position]
        after = revised[revised_start:revised_position]
        if before != after:
            yield start, position, tuple(after)
        if position < end and source[position] != revised[revised_position]:
            yield position, position + 1, (revised[revised_position],)
        start = position + 1
        revised_start = revised_position + 1


def extract_edits(source_tokens, revised_tokens):
    """Return edits as (source start, source end, replacement tokens)."""
    if source_tokens == revised_tokens:
        return set()
    edits = set()
    alignment = SequenceMatcher(None, source_tokens, revised_tokens, autojunk=False)
    for operation, start, end, revised_start, revised_end in alignment.get_opcodes():
        if operation == "equal":
            continue
        if operation == "replace":
            edits.update(replacement_edits(source_tokens, revised_tokens, start, end, revised_start, revised_end))
        else:
            edits.add((start, end, tuple(revised_tokens[revised_start:revised_end])))
    return edits


def edit_counts(source, reference, prediction):
    """Count matching, extra, and missed edits against one referenced document."""
    original = TOKEN.findall(normalize(source))
    gold = extract_edits(original, TOKEN.findall(normalize(reference)))
    proposed = extract_edits(original, TOKEN.findall(normalize(prediction)))
    matched = len(gold & proposed)
    return matched, len(proposed) - matched, len(gold) - matched


def edit_metrics(counts):
    """Micro-average over the supplied documents."""
    matched = extra = missed = 0
    for true_positive, false_positive, false_negative in counts:
        matched += true_positive
        extra += false_positive
        missed += false_negative
    if matched == extra == missed == 0:
        precision = recall = f1 = 1.0
    else:
        precision = matched / (matched + extra) if matched + extra else 0.0
        recall = matched / (matched + missed) if matched + missed else 0.0
        f1 = 2 * matched / (2 * matched + extra + missed)
    return {"f1": f1, "precision": precision, "recall": recall,
            "tp": matched, "fp": extra, "fn": missed}
