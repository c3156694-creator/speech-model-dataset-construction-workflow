#!/usr/bin/env python3
"""
Merge Whisper and Doubao ASR transcripts for "what you hear is what you get"
annotation drafts.

Whisper is treated as the source of truth for content words. Doubao is used only
to recover oral fragments that Whisper often omits: fillers, discourse particles,
short repetitions, and interruption/overlap markers.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


FILLER_WORDS = {
    "uh",
    "um",
    "er",
    "ah",
    "eh",
    "mm",
    "hmm",
    "uh-huh",
    "mm-hm",
    "mhm",
    "uhhh",
    "umm",
    "hmmm",
    "ahhh",
    "mmmkay",
    "huh",
    "ehm",
    "erm",
}

UNAMBIGUOUS_DISCOURSE_MARKERS = {
    "you know",
    "i mean",
    "kind of",
    "sort of",
    "let's see",
    "let me think",
    "how do i put this",
    "what's the word",
    "i guess",
    "so yeah",
    "in any case",
}

AMBIGUOUS_DISCOURSE_MARKERS = {
    "like",
    "well",
    "so",
    "actually",
    "basically",
    "literally",
    "okay",
    "right",
    "maybe",
    "alright",
    "now",
    "anyway",
    "though",
    "still",
}

FALSE_START_MARKERS = {
    "what i mean is",
    "or rather",
    "no wait",
    "sorry",
    "actually no",
    "let me rephrase that",
}

BACKCHANNELS = {
    "yeah",
    "yep",
    "yup",
    "mhm",
    "mm-hm",
    "gotcha",
    "sure",
    "exactly",
    "totally",
    "uh-huh",
}

EMOTIONAL_INTERJECTIONS = {
    "oh",
    "wow",
    "gosh",
    "damn",
    "geez",
    "hey",
    "whoa",
    "oops",
    "yay",
    "ugh",
}

SHORT_FUNCTION_WORDS = {
    "a",
    "an",
    "the",
    "to",
    "of",
    "in",
    "on",
    "at",
    "for",
    "and",
    "or",
    "but",
    "so",
    "if",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "do",
    "did",
    "it",
    "that",
    "this",
}

REVIEW_FUNCTION_WORDS = {
    "as",
    "at",
    "by",
    "for",
    "from",
    "in",
    "of",
    "on",
    "to",
    "with",
}

LEADING_REVIEW_ANCHOR_WORDS = {
    "am",
    "are",
    "can",
    "could",
    "did",
    "do",
    "does",
    "is",
    "may",
    "might",
    "must",
    "shall",
    "should",
    "was",
    "were",
    "will",
    "would",
}

NON_SPEECH_MARKERS = {
    "noise",
    "background noise",
    "laugh",
    "laughter",
    "music",
    "silence",
    "cough",
    "breath",
    "sigh",
    "applause",
    "sound",
    "blank audio",
    "inaudible",
}

TOKEN_RE = re.compile(
    r"[A-Za-z0-9]+(?:[-_'][A-Za-z0-9]+)*|[\u4e00-\u9fff]|[^\s]",
    re.UNICODE,
)

PUNCT_RE = re.compile(r"^[，。！？、,.!?;；:：…~\-—（）()\[\]【】《》\"'“”‘’]+$")
SENTENCE_END_PUNCTUATION = {".", "?", "!", "。", "？", "！"}
STRUCTURAL_LINE_RE = re.compile(
    r"^\s*(?:音频时长:.*|\[Speaker [^\]]+\]|\[\d+(?:\.\d+)?s-\d+(?:\.\d+)?s\])\s*$"
)
LEADING_MARKER_RE = re.compile(
    r"^\s*(?:\[[^\]]*(?:Speaker|speaker|说话人)[^\]]*\]\s*)?"
    r"(?:\[\d+(?:\.\d+)?s-\d+(?:\.\d+)?s\]\s*)?"
)
LEADING_LINE_NUMBER_RE = re.compile(r"^\s*\d{1,6}\s*\t+\s*")


@dataclass(frozen=True)
class Token:
    text: str
    comparable: str
    index: int


@dataclass
class MergeDecision:
    position: int
    text: str
    reason: str
    operation: str = "insert"
    original_text: str = ""


@dataclass
class LexicalCandidate:
    position: int
    whisper_token_position: int
    whisper_text: str
    doubao_text: str
    judgment: str
    confidence: float
    operation: str = "replace"
    highlight_full_span: bool = False


def normalize_volcengine_transcript(text: str) -> str:
    """Extract utterance text from the formatted Volcengine/Doubao transcript."""
    utterances: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("音频时长:"):
            continue
        if re.fullmatch(r"\[Speaker [^\]]+\]", line):
            continue

        match = re.match(r"^\[\d+(?:\.\d+)?s-\d+(?:\.\d+)?s\]\s*(.*)$", line)
        if match:
            utterance = match.group(1).strip()
            if utterance:
                utterances.append(utterance)
            continue

        utterances.append(line)
    return "\n".join(utterances)


def normalize_doubao_text(text: str, transcript_format: str) -> str:
    if transcript_format == "plain":
        return text
    if transcript_format == "volc":
        return normalize_volcengine_transcript(text)
    if re.search(r"(?m)^\s*\[\d+(?:\.\d+)?s-\d+(?:\.\d+)?s\]\s+", text):
        return normalize_volcengine_transcript(text)
    return text


def strip_structural_markers(text: str) -> str:
    """Remove speaker/timestamp/section scaffolding from ASR transcripts."""
    lines: list[str] = []
    for raw_line in text.splitlines():
        if STRUCTURAL_LINE_RE.match(raw_line):
            continue
        line = LEADING_MARKER_RE.sub("", raw_line).strip()
        while True:
            stripped = LEADING_LINE_NUMBER_RE.sub("", line).strip()
            if stripped == line:
                break
            line = stripped
        if line:
            lines.append(line)
    return "\n".join(lines)


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text)


def comparable(token: str) -> str:
    if PUNCT_RE.match(token):
        return ""
    return token.lower()


def comparable_tokens(tokens: Iterable[str]) -> list[Token]:
    out: list[Token] = []
    for index, token in enumerate(tokens):
        comp = comparable(token)
        if comp:
            out.append(Token(token, comp, index))
    return out


def line_for_token_position(lines: list[str], token_position: int) -> int:
    """Map a token offset to a one-based transcript line number.

    Args:
        lines: Review lines in the same order as the Whisper transcript.
        token_position: Zero-based token offset in the stripped Whisper text.

    Returns:
        One-based line number, or 0 for empty input.
    """
    seen = 0
    for index, line in enumerate(lines, 1):
        next_seen = seen + len(tokenize(line))
        if token_position < next_seen or (index == 1 and token_position == 0):
            return index
        seen = next_seen
    return len(lines) if lines else 0


def default_review_lines(text: str) -> list[str]:
    """Build fallback review lines from non-empty source lines.

    Args:
        text: Source transcript text.

    Returns:
        Non-empty lines used only when the caller does not pass structured lines.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines or ([text.strip()] if text.strip() else [])


def tokens_for_comparable_span(tokens: list[str], comparable_items: list[Token], start: int, end: int) -> list[str]:
    """Return original tokens covered by a comparable-token span.

    Args:
        tokens: Original token list with punctuation.
        comparable_items: Comparable token metadata for tokens.
        start: Inclusive comparable-token start index.
        end: Exclusive comparable-token end index.

    Returns:
        Original tokens from the first comparable token through the last.
    """
    if start >= end:
        return []
    token_start = comparable_items[start].index
    token_end = comparable_items[end - 1].index + 1
    return tokens[token_start:token_end]


def detokenize(tokens: list[str]) -> str:
    out: list[str] = []
    for token in tokens:
        if not out:
            out.append(token)
            continue
        if PUNCT_RE.match(token):
            out.append(token)
        elif re.match(r"^[A-Za-z0-9]", token) and out[-1] in {".", "?", "!", ",", ";", ":"}:
            out.append(" " + token)
        elif re.match(r"^[A-Za-z0-9]", token) and re.match(r".*[A-Za-z0-9]$", out[-1]):
            out.append(" " + token)
        else:
            out.append(token)
    return "".join(out)


def compact_text(tokens: list[str]) -> str:
    if any(re.search(r"[A-Za-z0-9]", token) for token in tokens):
        parts = [t.lower() for t in tokens if not PUNCT_RE.match(t)]
        return " ".join(parts).strip()
    return "".join(t for t in tokens if not PUNCT_RE.match(t)).strip()


def normalized_phrase(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().strip())


def is_non_speech_marker(text: str) -> bool:
    phrase = normalized_phrase(text)
    bracketless = phrase.strip("[](){}")
    return any(marker in bracketless for marker in NON_SPEECH_MARKERS)


def strip_non_speech_tokens(tokens: list[str]) -> list[str]:
    cleaned: list[str] = []
    i = 0
    while i < len(tokens):
        if tokens[i] in {"[", "(", "{"}:
            close = { "[": "]", "(": ")", "{": "}" }[tokens[i]]
            j = i + 1
            while j < len(tokens) and tokens[j] != close:
                j += 1
            if j < len(tokens):
                bracket_text = compact_text(tokens[i + 1 : j])
                if is_non_speech_marker(bracket_text):
                    i = j + 1
                    continue
        if is_non_speech_marker(tokens[i]):
            i += 1
            continue
        cleaned.append(tokens[i])
        i += 1
    return cleaned


def has_oral_marker(text: str) -> bool:
    phrase = normalized_phrase(text)
    if not phrase or is_non_speech_marker(phrase):
        return False
    marker_sets = (
        FILLER_WORDS,
        UNAMBIGUOUS_DISCOURSE_MARKERS,
        FALSE_START_MARKERS,
        BACKCHANNELS,
        EMOTIONAL_INTERJECTIONS,
    )
    if any(phrase == marker for markers in marker_sets for marker in markers):
        return True
    if re.fullmatch(r"(u+h+|u+m+|h+m+|a+h+|e+r+|e+h+|m+m+)", phrase):
        return True
    return False


def starts_with_oral_marker(text: str) -> bool:
    phrase = normalized_phrase(text)
    if not phrase or is_non_speech_marker(phrase):
        return False
    starters = (
        FILLER_WORDS
        | UNAMBIGUOUS_DISCOURSE_MARKERS
        | FALSE_START_MARKERS
        | BACKCHANNELS
        | EMOTIONAL_INTERJECTIONS
    )
    return any(phrase == marker or phrase.startswith(marker + " ") for marker in starters)


def words_from_tokens(tokens: list[str]) -> list[str]:
    """Return comparable words from original transcript tokens.

    Args:
        tokens: Original tokens that may include punctuation.

    Returns:
        Comparable non-punctuation words.
    """
    return [comparable(token) for token in tokens if comparable(token)]


def marker_words(marker: str) -> list[str]:
    """Tokenize an oral marker into comparable words.

    Args:
        marker: Oral marker phrase.

    Returns:
        Comparable marker words.
    """
    return words_from_tokens(tokenize(marker))


def oral_prefix_remainder_words(tokens: list[str]) -> list[str] | None:
    """Find words after an oral marker at the start of a fragment.

    Args:
        tokens: Candidate fragment tokens.

    Returns:
        Remaining comparable words after the oral prefix, or None when the
        fragment does not start with a known oral marker.
    """
    words = words_from_tokens(tokens)
    starters = sorted(
        FILLER_WORDS
        | UNAMBIGUOUS_DISCOURSE_MARKERS
        | FALSE_START_MARKERS
        | BACKCHANNELS
        | EMOTIONAL_INTERJECTIONS,
        key=lambda marker: len(marker_words(marker)),
        reverse=True,
    )
    for marker in starters:
        prefix = marker_words(marker)
        if prefix and words[: len(prefix)] == prefix:
            return words[len(prefix) :]
    return None


def is_safe_oral_prefixed_fragment(tokens: list[str]) -> bool:
    """Decide whether an oral-prefixed fragment can be inserted directly.

    Args:
        tokens: Candidate Doubao insertion tokens.

    Returns:
        True for pure oral/function fragments such as "yeah, and", and False
        for filler-prefixed content fragments such as "yeah, appoint".
    """
    remainder = oral_prefix_remainder_words(tokens)
    if remainder is None:
        return False
    return all(word in SHORT_FUNCTION_WORDS for word in remainder)


def is_short_function_fragment(text: str) -> bool:
    phrase = normalized_phrase(text)
    if phrase in SHORT_FUNCTION_WORDS:
        return True
    return len(phrase) <= 3 and phrase in SHORT_FUNCTION_WORDS


def is_repetition_fragment(insert_tokens: list[str], left: str, right: str) -> bool:
    text = compact_text(insert_tokens)
    if not text:
        return False
    if left and text == left:
        return True
    if right and text == right:
        return True
    if len(text) == 1 and (text == left[:1] or text == right[:1]):
        return True
    if len(text) == 2 and text[0] == text[1]:
        return True
    return False


def is_aggressive_review_fragment(insert_tokens: list[str]) -> bool:
    text = compact_text(insert_tokens)
    if not text or is_non_speech_marker(text):
        return False
    words = [token for token in insert_tokens if re.search(r"[A-Za-z0-9]", token)]
    if not words:
        return False
    if len(words) > 5:
        return False
    if len(text) > 50:
        return False
    return True


def insertion_reason(
    insert_tokens: list[str],
    left_anchor: str,
    right_anchor: str,
    aggressive: bool,
) -> str | None:
    text = compact_text(insert_tokens)
    if not text:
        return None
    if is_non_speech_marker(text):
        return None
    if has_oral_marker(text):
        return "oral_marker"
    if starts_with_oral_marker(text) and is_safe_oral_prefixed_fragment(insert_tokens):
        return "oral_prefixed_fragment"
    if is_repetition_fragment(insert_tokens, left_anchor, right_anchor):
        return "repetition"
    if (
        not any(re.search(r"[A-Za-z]", token) for token in insert_tokens)
        and is_short_function_fragment(text)
    ):
        return "short_function_word"
    if aggressive and is_aggressive_review_fragment(insert_tokens):
        return "aggressive_review_fragment"
    return None


def split_fragment_units(tokens: list[str]) -> list[list[str]]:
    units: list[list[str]] = []
    current: list[str] = []
    for token in tokens:
        current.append(token)
        if token in {".", "?", "!", "。", "？", "！"}:
            units.append(current)
            current = []
    if current:
        units.append(current)
    return units


def accepted_fragment_units(
    tokens: list[str],
    left_anchor: str,
    right_anchor: str,
    aggressive: bool,
) -> list[tuple[list[str], str]]:
    accepted: list[tuple[list[str], str]] = []
    for unit in split_fragment_units(tokens):
        cleaned = strip_non_speech_tokens(unit)
        while cleaned and PUNCT_RE.match(cleaned[0]):
            cleaned = cleaned[1:]
        while cleaned and PUNCT_RE.match(cleaned[-1]) and compact_text(cleaned[:-1]) == "":
            cleaned = cleaned[:-1]
        if not cleaned:
            continue
        reason = insertion_reason(cleaned, left_anchor, right_anchor, aggressive)
        if reason is not None:
            if reason == "repetition" and has_sentence_boundary_punctuation(tokens):
                continue
            accepted.append((cleaned, reason))
    return accepted


def repeated_right_anchor_replacement(fragment: list[str], doubao_right_anchor: str) -> list[str] | None:
    """Build a replacement when Doubao repeats the next matched Whisper token.

    Args:
        fragment: Unmatched Doubao tokens immediately before the next matched token.
        doubao_right_anchor: The next matched Doubao token.

    Returns:
        Replacement tokens including the repeated fragment and the Doubao anchor,
        or None when the fragment is not a repeated-anchor pattern.
    """
    anchor = comparable(doubao_right_anchor)
    if not anchor:
        return None

    cleaned = strip_non_speech_tokens(fragment)
    while cleaned and cleaned[0] in SENTENCE_END_PUNCTUATION:
        cleaned = cleaned[1:]
    if not cleaned:
        return None
    if has_sentence_boundary_punctuation(cleaned):
        return None

    comparable_fragment = [comparable(token) for token in cleaned if comparable(token)]
    if anchor not in comparable_fragment:
        return None

    return cleaned + [doubao_right_anchor]


def repeated_left_context_prefix(
    doubao_fragment: list[str],
    whisper_comp: list[Token],
    w_start: int,
    max_words: int = 4,
) -> list[str] | None:
    """Return a repeated prefix from Doubao that repeats the left matched context."""
    doubao_words = [comparable(token) for token in doubao_fragment if comparable(token)]
    if not doubao_words:
        return None

    max_prefix = min(max_words, len(doubao_words), w_start)
    prefix_len = 0
    for length in range(max_prefix, 0, -1):
        left_words = [token.comparable for token in whisper_comp[w_start - length : w_start]]
        if left_words == doubao_words[:length]:
            prefix_len = length
            break
    if prefix_len == 0:
        return None
    if prefix_len == 1 and doubao_words[0] not in FILLER_WORDS | BACKCHANNELS | EMOTIONAL_INTERJECTIONS:
        return None

    prefix_tokens: list[str] = []
    seen_words = 0
    for token in doubao_fragment:
        prefix_tokens.append(token)
        if comparable(token):
            seen_words += 1
            if seen_words == prefix_len:
                break
    if has_sentence_boundary_punctuation(prefix_tokens):
        return None
    return prefix_tokens


def has_lexical_content(tokens: list[str]) -> bool:
    """Check whether tokens contain review-worthy content words.

    Args:
        tokens: Token sequence to classify.

    Returns:
        True when at least one token is likely to be lexical content.
    """
    for token in tokens:
        word = comparable(token)
        if not word:
            continue
        if word in SHORT_FUNCTION_WORDS:
            continue
        if word in FILLER_WORDS or word in BACKCHANNELS or word in EMOTIONAL_INTERJECTIONS:
            continue
        if is_non_speech_marker(word):
            continue
        return True
    return False


def has_sentence_boundary_punctuation(tokens: list[str]) -> bool:
    """Check whether a candidate crosses a sentence punctuation boundary.

    Args:
        tokens: Candidate tokens.

    Returns:
        True if sentence-ending punctuation appears in the candidate.
    """
    return any(token in SENTENCE_END_PUNCTUATION for token in tokens)


def has_oral_marker_after_sentence_boundary(tokens: list[str]) -> bool:
    """Check for noisy cross-sentence fragments ending in oral markers."""
    for index, token in enumerate(tokens):
        if token not in SENTENCE_END_PUNCTUATION:
            continue
        remainder = tokens[index + 1 :]
        if not remainder:
            continue
        if starts_with_oral_marker(detokenize(remainder)):
            return True
    return False


def is_review_function_difference(whisper_tokens: list[str], doubao_tokens: list[str]) -> bool:
    """Allow short but meaning-bearing function word differences for review."""
    whisper_words = words_from_tokens(whisper_tokens)
    doubao_words = words_from_tokens(doubao_tokens)
    return (
        len(whisper_words) == 1
        and len(doubao_words) == 1
        and whisper_words[0] != doubao_words[0]
        and whisper_words[0] in REVIEW_FUNCTION_WORDS
        and doubao_words[0] in REVIEW_FUNCTION_WORDS
    )


def light_morphology_base(word: str) -> str:
    """Normalize light spoken morphology for candidate filtering.

    Args:
        word: Comparable lowercase word.

    Returns:
        A conservative base form for plural or third-person endings.
    """
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 5 and word.endswith("ied"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("ed"):
        if word.endswith("eed"):
            return word
        if word[-2] == "e":
            return word[:-1]
        return word[:-2]
    if len(word) > 5 and word.endswith(("sses", "ches", "shes", "xes", "zes")):
        return word[:-2]
    if word.endswith(("ss", "us")):
        return word
    if len(word) > 3 and word.endswith("s"):
        return word[:-1]
    return word


NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
NUMBER_SCALE_WORDS = {"hundred": 100, "thousand": 1000}
SYMBOL_WORD_EQUIVALENTS = {
    "+": ("plus",),
    "=": ("equals",),
    "%": ("percent",),
    "&": ("and",),
    "@": ("at",),
}
SPOKEN_VARIANT_EQUIVALENTS = {
    "cuz": ("because",),
    "cause": ("because",),
    "gonna": ("going", "to"),
    "wanna": ("want", "to"),
    "gotta": ("got", "to"),
}
ABBREVIATION_EQUIVALENTS = {
    "ok": ("okay",),
    "okay": ("okay",),
    "no": ("number",),
    "num": ("number",),
    "number": ("number",),
}
SPACING_VARIANTS = {
    ("any", "time"): ("anytime",),
    ("every", "day"): ("everyday",),
    ("some", "time"): ("sometime",),
    ("can", "not"): ("cannot",),
    ("all", "right"): ("alright",),
}

CONTRACTION_EQUIVALENTS = {
    "i'm": ("i", "am"),
    "you're": ("you", "are"),
    "we're": ("we", "are"),
    "they're": ("they", "are"),
    "it's": ("it", "is"),
    "that's": ("that", "is"),
    "there's": ("there", "is"),
    "what's": ("what", "is"),
    "you've": ("you", "have"),
    "we've": ("we", "have"),
    "they've": ("they", "have"),
    "i've": ("i", "have"),
    "don't": ("do", "not"),
    "doesn't": ("does", "not"),
    "didn't": ("did", "not"),
    "can't": ("can", "not"),
    "won't": ("will", "not"),
    "gonna": ("going", "to"),
    "alright": ("all", "right"),
    "cuz": ("because",),
    "cause": ("because",),
    "ok": ("okay",),
    "no": ("number",),
}


def plain_words(tokens: list[str]) -> list[str]:
    """Return lowercase non-punctuation words and symbol tokens.

    Args:
        tokens: Original transcript tokens.

    Returns:
        Comparable words and supported symbols for variant checks.
    """
    return [word for token in tokens if (word := comparable(token))]


def parse_number_words(words: list[str]) -> int | None:
    """Parse a conservative English integer phrase.

    Args:
        words: Lowercase number words.

    Returns:
        Integer value, or None when the words are not a number phrase.
    """
    if not words:
        return None
    total = 0
    current = 0
    saw_number = False
    for word in words:
        if word == "and":
            continue
        if word in NUMBER_WORDS:
            current += NUMBER_WORDS[word]
            saw_number = True
            continue
        if word == "hundred" and current:
            current *= 100
            saw_number = True
            continue
        if word == "thousand" and current:
            total += current * 1000
            current = 0
            saw_number = True
            continue
        return None
    if not saw_number:
        return None
    return total + current


def parse_numeric_value(tokens: list[str]) -> int | float | None:
    """Parse Arabic or English-spelled numbers from one fragment.

    Args:
        tokens: Candidate fragment tokens.

    Returns:
        Numeric value, or None when the fragment is not purely numeric.
    """
    words = plain_words(tokens)
    if not words:
        return None
    if len(words) == 1:
        normalized = words[0].replace(",", "")
        if re.fullmatch(r"\d+(?:\.\d+)?", normalized):
            return float(normalized) if "." in normalized else int(normalized)
    return parse_number_words(words)


def expand_equivalent_word(word: str) -> tuple[str, ...]:
    """Expand one word or symbol into review-equivalent words.

    Args:
        word: Comparable lowercase word or supported symbol.

    Returns:
        Canonical equivalent words.
    """
    if word in SYMBOL_WORD_EQUIVALENTS:
        return SYMBOL_WORD_EQUIVALENTS[word]
    if word in SPOKEN_VARIANT_EQUIVALENTS:
        return SPOKEN_VARIANT_EQUIVALENTS[word]
    if word in ABBREVIATION_EQUIVALENTS:
        return ABBREVIATION_EQUIVALENTS[word]
    if word in CONTRACTION_EQUIVALENTS:
        return CONTRACTION_EQUIVALENTS[word]
    return (word,)


def equivalent_words(tokens: list[str]) -> list[str]:
    """Build canonical words for non-review variant filtering.

    Args:
        tokens: Fragment tokens.

    Returns:
        Canonical words with symbols, abbreviations, and oral variants expanded.
    """
    words: list[str] = []
    for word in plain_words(tokens):
        expanded = expand_equivalent_word(word)
        for part in expanded:
            for subpart in part.split("-"):
                if not subpart:
                    continue
                if subpart.endswith("'s") and len(subpart) > 2:
                    subpart = subpart[:-2]
                words.append(light_morphology_base(subpart))
    return words


def compact_variant_key(tokens: list[str]) -> tuple[str, ...]:
    """Return words compacted for spacing-variant comparison.

    Args:
        tokens: Fragment tokens.

    Returns:
        Words with known two-word spacing variants compacted.
    """
    words = equivalent_words(tokens)
    out: list[str] = []
    index = 0
    while index < len(words):
        pair = tuple(words[index : index + 2])
        if pair in SPACING_VARIANTS:
            out.extend(SPACING_VARIANTS[pair])
            index += 2
            continue
        out.append(words[index])
        index += 1
    return tuple(out)


def is_non_review_lexical_difference(whisper_tokens: list[str], doubao_tokens: list[str]) -> bool:
    """Decide whether a lexical difference should be kept out of candidates.

    Args:
        whisper_tokens: Whisper-side original tokens.
        doubao_tokens: Doubao-side original tokens.

    Returns:
        True for numeric, case, abbreviation, morphology, contraction, oral
        spelling, or spacing variants that do not need manual review.
    """
    whisper_number = parse_numeric_value(whisper_tokens)
    doubao_number = parse_numeric_value(doubao_tokens)
    if whisper_number is not None and doubao_number is not None:
        return whisper_number == doubao_number
    whisper_words = equivalent_words(whisper_tokens)
    doubao_words = equivalent_words(doubao_tokens)
    if whisper_words and whisper_words == doubao_words:
        return True
    if whisper_words and doubao_words and "".join(whisper_words) == "".join(doubao_words):
        return True
    return bool(whisper_words) and compact_variant_key(whisper_tokens) == compact_variant_key(doubao_tokens)


def is_variant_plus_repeated_anchor(
    whisper_tokens: list[str],
    doubao_tokens: list[str],
    left_anchor: str,
    right_anchor: str,
) -> bool:
    """Skip oral/equivalent variants that swallowed a repeated neighbor word."""
    whisper_words = equivalent_words(whisper_tokens)
    doubao_words = equivalent_words(doubao_tokens)
    if not whisper_words or not doubao_words or whisper_words == doubao_words:
        return False
    if len(whisper_words) < len(doubao_words) and doubao_words[: len(whisper_words)] == whisper_words:
        extra = doubao_words[len(whisper_words) :]
    elif len(doubao_words) < len(whisper_words) and whisper_words[: len(doubao_words)] == doubao_words:
        extra = whisper_words[len(doubao_words) :]
    else:
        return False
    anchors = {anchor for anchor in (left_anchor, right_anchor) if anchor}
    return bool(extra) and all(word in anchors for word in extra)


def has_whisper_system_marker(tokens: list[str]) -> bool:
    """Check whether tokens contain a Whisper square-bracket system marker.

    Args:
        tokens: Token sequence to inspect.

    Returns:
        True when a complete square-bracket marker is present.
    """
    return "[" in tokens and "]" in tokens and tokens.index("[") < tokens.index("]")


def strip_whisper_system_markers(tokens: list[str]) -> tuple[list[str], list[MergeDecision]]:
    """Remove Whisper square-bracket markers and record deletion decisions.

    Args:
        tokens: Whisper token stream.

    Returns:
        Cleaned tokens and delete decisions for removed system markers.
    """
    cleaned: list[str] = []
    decisions: list[MergeDecision] = []
    index = 0
    while index < len(tokens):
        if tokens[index] == "[":
            end = index + 1
            while end < len(tokens) and tokens[end] != "]":
                end += 1
            if end < len(tokens):
                marker_tokens = tokens[index : end + 1]
                decisions.append(
                    MergeDecision(
                        position=len(cleaned),
                        text="",
                        reason="whisper_system_marker",
                        operation="delete",
                        original_text=detokenize(marker_tokens),
                    )
                )
                index = end + 1
                continue
        cleaned.append(tokens[index])
        index += 1
    return cleaned, decisions


def symbol_word_replacement(whisper_tokens: list[str], doubao_tokens: list[str]) -> list[str] | None:
    """Choose English word spelling for symbol/word equivalents.

    Args:
        whisper_tokens: Whisper-side replacement fragment.
        doubao_tokens: Doubao-side replacement fragment.

    Returns:
        Replacement tokens, or None when the fragments are not symbol variants.
    """
    whisper_words = plain_words(whisper_tokens)
    doubao_words = plain_words(doubao_tokens)
    if not whisper_words or not doubao_words:
        return None
    whisper_expanded = equivalent_words(whisper_tokens)
    doubao_expanded = equivalent_words(doubao_tokens)
    if whisper_expanded != doubao_expanded:
        return None
    whisper_has_symbol = any(word in SYMBOL_WORD_EQUIVALENTS for word in whisper_words)
    doubao_has_symbol = any(word in SYMBOL_WORD_EQUIVALENTS for word in doubao_words)
    if whisper_has_symbol == doubao_has_symbol:
        return None
    return doubao_tokens if whisper_has_symbol else whisper_tokens


def spoken_variant_replacement(whisper_tokens: list[str], doubao_tokens: list[str]) -> list[str] | None:
    """Prefer actually spoken oral variants such as gonna or cuz.

    Args:
        whisper_tokens: Whisper-side replacement fragment.
        doubao_tokens: Doubao-side replacement fragment.

    Returns:
        Replacement tokens containing the oral variant, or None.
    """
    whisper_words = set(plain_words(whisper_tokens))
    doubao_words = set(plain_words(doubao_tokens))
    oral_words = set(SPOKEN_VARIANT_EQUIVALENTS)
    if equivalent_words(whisper_tokens) != equivalent_words(doubao_tokens):
        return None
    if doubao_words & oral_words:
        return doubao_tokens
    if whisper_words & oral_words:
        return whisper_tokens
    return None


def spacing_variant_replacement(
    whisper_tokens: list[str],
    doubao_tokens: list[str],
    left_context: str,
    right_context: str,
) -> list[str] | None:
    """Choose a grammatical spelling for known spacing variants.

    Args:
        whisper_tokens: Whisper-side replacement fragment.
        doubao_tokens: Doubao-side replacement fragment.
        left_context: Comparable word immediately before the fragment.
        right_context: Comparable word immediately after the fragment.

    Returns:
        Replacement tokens, or None when no conservative grammar choice applies.
    """
    whisper_key = tuple(plain_words(whisper_tokens))
    doubao_key = tuple(plain_words(doubao_tokens))
    compact_whisper = compact_variant_key(whisper_tokens)
    compact_doubao = compact_variant_key(doubao_tokens)
    if not compact_whisper or compact_whisper != compact_doubao:
        return None
    variants = {whisper_key: whisper_tokens, doubao_key: doubao_tokens}
    if ("any", "time") in variants and ("anytime",) in variants:
        return variants[("any", "time")] if left_context in {"at", "for"} else variants[("anytime",)]
    if ("every", "day") in variants and ("everyday",) in variants:
        return variants[("everyday",)] if right_context in {"life", "use", "thing", "things"} else variants[("every", "day")]
    if ("can", "not") in variants and ("cannot",) in variants:
        return variants[("cannot",)]
    return None


def automatic_replacement(
    whisper_tokens: list[str],
    doubao_tokens: list[str],
    left_context: str,
    right_context: str,
) -> tuple[list[str], str] | None:
    """Choose a direct replacement for safe non-review differences.

    Args:
        whisper_tokens: Whisper-side replacement fragment.
        doubao_tokens: Doubao-side replacement fragment.
        left_context: Comparable word immediately before the fragment.
        right_context: Comparable word immediately after the fragment.

    Returns:
        Replacement tokens and reason, or None when human review is required.
    """
    replacement = symbol_word_replacement(whisper_tokens, doubao_tokens)
    if replacement is not None:
        return replacement, "symbol_word"
    replacement = spoken_variant_replacement(whisper_tokens, doubao_tokens)
    if replacement is not None:
        return replacement, "spoken_variant"
    replacement = spacing_variant_replacement(whisper_tokens, doubao_tokens, left_context, right_context)
    if replacement is not None:
        return replacement, "spacing_variant"
    return None


def canonical_variant_words(tokens: list[str]) -> list[str]:
    """Normalize oral spelling and morphology variants for filtering.

    Args:
        tokens: Original tokens from one side of a candidate.

    Returns:
        Canonical word sequence used only to suppress non-error variants.
    """
    return equivalent_words(tokens)


def is_light_morphology_difference(whisper_tokens: list[str], doubao_tokens: list[str]) -> bool:
    """Check whether a difference is only plural or light morphology.

    Args:
        whisper_tokens: Whisper-side original tokens.
        doubao_tokens: Doubao-side original tokens.

    Returns:
        True when both sides contain the same words after conservative
        plural/third-person normalization.
    """
    whisper_words = canonical_variant_words(whisper_tokens)
    doubao_words = canonical_variant_words(doubao_tokens)
    return bool(whisper_words) and whisper_words == doubao_words


def lexical_judgment(whisper_text: str, doubao_text: str) -> tuple[str, float]:
    """Create a conservative local judgment for a lexical difference.

    Args:
        whisper_text: Whisper-side phrase.
        doubao_text: Doubao-side phrase.

    Returns:
        A judgment string and a heuristic confidence score.
    """
    similarity = difflib.SequenceMatcher(
        None,
        normalized_phrase(whisper_text),
        normalized_phrase(doubao_text),
        autojunk=False,
    ).ratio()
    if similarity >= 0.75:
        return "可能是同一词组的识别差异，建议人工核对后决定是否替换", 0.65
    if similarity >= 0.45:
        return "存在实词差异，默认保留 Whisper，建议人工核对豆包版本", 0.55
    return "差异较大，默认保留 Whisper", 0.40


def find_lexical_candidates(
    whisper_text: str,
    doubao_text: str,
    whisper_lines: list[str] | None = None,
) -> list[LexicalCandidate]:
    """Find real-word transcript differences that need human review.

    Args:
        whisper_text: Whisper transcript treated as the default source.
        doubao_text: Doubao transcript used for comparison.
        whisper_lines: Optional structured Whisper lines used for candidate
            display positions.

    Returns:
        Candidate lexical differences; these are not applied to merged text.
    """
    whisper_tokens, _ = strip_whisper_system_markers(tokenize(whisper_text))
    doubao_tokens = tokenize(doubao_text)
    whisper_comp = comparable_tokens(whisper_tokens)
    doubao_comp = comparable_tokens(doubao_tokens)
    review_lines = whisper_lines or default_review_lines(whisper_text)
    matcher = difflib.SequenceMatcher(
        None,
        [token.comparable for token in whisper_comp],
        [token.comparable for token in doubao_comp],
        autojunk=False,
    )
    opcodes = matcher.get_opcodes()

    candidates: list[LexicalCandidate] = []
    for opcode_index, (tag, w_start, w_end, d_start, d_end) in enumerate(opcodes):
        if tag != "replace":
            continue
        highlight_full_span = False
        if opcode_index >= 2:
            prev_tag, prev_w_start, prev_w_end, prev_d_start, prev_d_end = opcodes[opcode_index - 1]
            preprev_tag, preprev_w_start, preprev_w_end, preprev_d_start, preprev_d_end = opcodes[opcode_index - 2]
            prev_anchor_words = [token.comparable for token in whisper_comp[prev_w_start:prev_w_end]]
            if (
                preprev_tag == "insert"
                and prev_tag == "equal"
                and preprev_w_start == prev_w_start
                and preprev_w_end == prev_w_start
                and prev_w_end == w_start
                and preprev_d_end == prev_d_start
                and prev_d_end == d_start
                and len(prev_anchor_words) == 1
                and prev_anchor_words[0] in LEADING_REVIEW_ANCHOR_WORDS
            ):
                w_start = prev_w_start
                d_start = preprev_d_start
                highlight_full_span = True
        whisper_fragment = tokens_for_comparable_span(whisper_tokens, whisper_comp, w_start, w_end)
        doubao_fragment = tokens_for_comparable_span(doubao_tokens, doubao_comp, d_start, d_end)
        if not (
            (has_lexical_content(whisper_fragment) and has_lexical_content(doubao_fragment))
            or is_review_function_difference(whisper_fragment, doubao_fragment)
        ):
            continue
        if has_oral_marker_after_sentence_boundary(whisper_fragment) or has_oral_marker_after_sentence_boundary(doubao_fragment):
            continue
        if oral_prefix_remainder_words(doubao_fragment) is not None:
            continue
        if is_non_review_lexical_difference(whisper_fragment, doubao_fragment):
            continue
        left_anchor = whisper_comp[w_start - 1].comparable if w_start > 0 else ""
        right_anchor = whisper_comp[w_end].comparable if w_end < len(whisper_comp) else ""
        if is_variant_plus_repeated_anchor(whisper_fragment, doubao_fragment, left_anchor, right_anchor):
            continue

        whisper_candidate = detokenize(whisper_fragment)
        doubao_candidate = detokenize(doubao_fragment)
        judgment, confidence = lexical_judgment(whisper_candidate, doubao_candidate)
        token_position = whisper_comp[w_start].index
        candidates.append(
            LexicalCandidate(
                position=line_for_token_position(review_lines, token_position),
                whisper_token_position=token_position,
                whisper_text=whisper_candidate,
                doubao_text=doubao_candidate,
                judgment=judgment,
                confidence=confidence,
                highlight_full_span=highlight_full_span,
            )
        )
    return candidates


def build_anchor_map(whisper_tokens: list[str], doubao_tokens: list[str]) -> tuple[dict[int, int], list[tuple[int, int, int, int]]]:
    whisper_comp = comparable_tokens(whisper_tokens)
    doubao_comp = comparable_tokens(doubao_tokens)
    matcher = difflib.SequenceMatcher(
        None,
        [t.comparable for t in whisper_comp],
        [t.comparable for t in doubao_comp],
        autojunk=False,
    )

    anchor_map: dict[int, int] = {}
    blocks: list[tuple[int, int, int, int]] = []
    for block in matcher.get_matching_blocks():
        if block.size == 0:
            continue
        w_start = whisper_comp[block.a].index
        w_end = whisper_comp[block.a + block.size - 1].index + 1
        d_start = doubao_comp[block.b].index
        d_end = doubao_comp[block.b + block.size - 1].index + 1
        blocks.append((w_start, w_end, d_start, d_end))
        for offset in range(block.size):
            anchor_map[doubao_comp[block.b + offset].index] = whisper_comp[block.a + offset].index
    return anchor_map, blocks


def merge(whisper_text: str, doubao_text: str, aggressive: bool = False) -> tuple[str, list[MergeDecision]]:
    """Merge Doubao oral details into a Whisper transcript.

    Args:
        whisper_text: Whisper transcript treated as the content-word baseline.
        doubao_text: Doubao transcript used for oral markers and repeated speech.
        aggressive: Whether to include low-confidence short language fragments.

    Returns:
        A tuple of merged transcript text and merge decisions.
    """
    original_whisper_tokens = tokenize(whisper_text)
    whisper_tokens, marker_decisions = strip_whisper_system_markers(original_whisper_tokens)
    doubao_tokens = tokenize(doubao_text)
    anchor_map, _ = build_anchor_map(whisper_tokens, doubao_tokens)
    whisper_comp = comparable_tokens(whisper_tokens)
    doubao_comp = comparable_tokens(doubao_tokens)

    insertions: dict[int, list[str]] = {}
    replacements: dict[int, tuple[int, list[str]]] = {}
    decisions: list[MergeDecision] = list(marker_decisions)

    matcher = difflib.SequenceMatcher(
        None,
        [token.comparable for token in whisper_comp],
        [token.comparable for token in doubao_comp],
        autojunk=False,
    )
    for tag, w_start, w_end, d_start, d_end in matcher.get_opcodes():
        if tag != "replace":
            continue
        whisper_fragment = tokens_for_comparable_span(whisper_tokens, whisper_comp, w_start, w_end)
        doubao_fragment = tokens_for_comparable_span(doubao_tokens, doubao_comp, d_start, d_end)
        left_context = whisper_comp[w_start - 1].comparable if w_start > 0 else ""
        right_context = whisper_comp[w_end].comparable if w_end < len(whisper_comp) else ""
        token_start = whisper_comp[w_start].index
        repeated_prefix = repeated_left_context_prefix(doubao_fragment, whisper_comp, w_start)
        if repeated_prefix is not None:
            insertions.setdefault(token_start, []).extend(repeated_prefix)
            decisions.append(
                MergeDecision(
                    position=token_start,
                    text=detokenize(repeated_prefix),
                    reason="repetition",
                    operation="insert",
                )
            )
        replacement = automatic_replacement(whisper_fragment, doubao_fragment, left_context, right_context)
        if replacement is None:
            continue
        replacement_tokens, reason = replacement
        token_end = whisper_comp[w_end - 1].index + 1
        original_text = detokenize(whisper_tokens[token_start:token_end])
        replacement_text = detokenize(replacement_tokens)
        if normalized_phrase(original_text) == normalized_phrase(replacement_text):
            continue
        replacements[token_start] = (token_end, replacement_tokens)
        decisions.append(
            MergeDecision(
                position=token_start,
                text=replacement_text,
                reason=reason,
                operation="replace",
                original_text=original_text,
            )
        )
    i = 0
    while i < len(doubao_tokens):
        if i in anchor_map:
            i += 1
            continue

        start = i
        while i < len(doubao_tokens) and i not in anchor_map:
            i += 1
        end = i
        fragment = doubao_tokens[start:end]

        left_d = start - 1
        while left_d >= 0 and left_d not in anchor_map:
            left_d -= 1
        right_d = end
        while right_d < len(doubao_tokens) and right_d not in anchor_map:
            right_d += 1

        left_w = anchor_map[left_d] if left_d in anchor_map else -1
        right_w = anchor_map[right_d] if right_d in anchor_map else len(whisper_tokens)

        left_anchor = compact_text([whisper_tokens[left_w]]) if 0 <= left_w < len(whisper_tokens) else ""
        right_anchor = compact_text([whisper_tokens[right_w]]) if 0 <= right_w < len(whisper_tokens) else ""
        position = right_w if right_w <= len(whisper_tokens) else len(whisper_tokens)

        if 0 <= right_w < len(whisper_tokens) and right_d < len(doubao_tokens):
            replacement = repeated_right_anchor_replacement(fragment, doubao_tokens[right_d])
            if replacement is not None and right_w not in replacements:
                replacements[right_w] = (right_w + 1, replacement)
                decisions.append(
                    MergeDecision(
                        position=right_w,
                        text=detokenize(replacement),
                        reason="repetition",
                        operation="replace",
                        original_text=detokenize(whisper_tokens[right_w : right_w + 1]),
                    )
                )
                continue

        for accepted_fragment, reason in accepted_fragment_units(
            fragment,
            left_anchor,
            right_anchor,
            aggressive,
        ):
            insertions.setdefault(position, []).extend(accepted_fragment)
            decisions.append(
                MergeDecision(
                    position=position,
                    text=detokenize(accepted_fragment),
                    reason=reason,
                    operation="insert",
                )
            )

    merged_tokens: list[str] = []
    index = 0
    while index <= len(whisper_tokens):
        if index in insertions:
            merged_tokens.extend(insertions[index])
        if index in replacements:
            end, replacement = replacements[index]
            merged_tokens.extend(replacement)
            index = end
            continue
        if index >= len(whisper_tokens):
            break
        merged_tokens.append(whisper_tokens[index])
        index += 1

    return detokenize(merged_tokens), decisions


def read_text(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def write_text(path: str, text: str) -> None:
    Path(path).write_text(text, encoding="utf-8")


def build_review_output(
    merged_text: str,
    whisper_raw: str,
    doubao_raw: str,
    decisions: list[MergeDecision],
) -> str:
    inserted = "\n".join(
        f"- {decision.original_text} -> {decision.text} [{decision.reason}]"
        if decision.operation == "replace"
        else f"- {decision.text} [{decision.reason}]"
        for decision in decisions
    )
    if not inserted:
        inserted = "- None"

    sections = [
        "[MERGED DRAFT - PLAIN TEXT]",
        merged_text.strip(),
        "",
        "[INSERTED DOUBAO FRAGMENTS]",
        inserted,
        "",
        "[WHISPER SOURCE]",
        whisper_raw.strip(),
        "",
        "[DOUBAO SOURCE WITH STRUCTURAL MARKERS]",
        doubao_raw.strip(),
    ]
    return "\n".join(sections).strip()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Conservatively merge Doubao oral fragments into a Whisper transcript."
    )
    parser.add_argument("--whisper", required=True, help="Path to Whisper transcript text.")
    parser.add_argument("--doubao", required=True, help="Path to Doubao transcript text.")
    parser.add_argument("--output", required=True, help="Path for merged transcript text.")
    parser.add_argument(
        "--doubao-format",
        choices=("auto", "plain", "volc"),
        default="auto",
        help="Doubao transcript format. 'volc' strips Speaker/time metadata.",
    )
    parser.add_argument(
        "--keep-structural-markers",
        action="store_true",
        help="Write a review draft that includes source structural markers. Do not use for final annotation text.",
    )
    parser.add_argument(
        "--report",
        help="Optional JSON report listing inserted Doubao fragments and reasons.",
    )
    parser.add_argument(
        "--aggressive",
        action="store_true",
        help="Also insert short unmatched Doubao language fragments for human review drafts.",
    )
    args = parser.parse_args()

    whisper_raw = read_text(args.whisper)
    doubao_raw = read_text(args.doubao)
    whisper_text = strip_structural_markers(whisper_raw)
    doubao_text = strip_structural_markers(normalize_doubao_text(doubao_raw, args.doubao_format))

    merged, decisions = merge(whisper_text, doubao_text, args.aggressive)
    if args.keep_structural_markers:
        output_text = build_review_output(merged, whisper_raw, doubao_raw, decisions)
    else:
        output_text = merged
    write_text(args.output, output_text + ("\n" if output_text and not output_text.endswith("\n") else ""))

    if args.report:
        payload = [decision.__dict__ for decision in decisions]
        write_text(args.report, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
