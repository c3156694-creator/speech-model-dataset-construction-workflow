#!/usr/bin/env python3
"""Review and apply lexical candidates selected by a human annotator."""

from __future__ import annotations

import argparse
import html
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from merge_transcripts import comparable, detokenize, tokenize

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s+")
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8766
DEFAULT_OUTPUT_ROOT = "runs"
NUMBERED_LINE_RE = re.compile(r"^\s*\d+\t(.*)$")
REVIEW_TIME_BUTTON_RE = re.compile(
    r'<button(?P<attrs>[^>]*class="[^"]*\btime-jump\b[^"]*"[^>]*)>\s*'
    r"(?P<line>\d+)\s*<span>(?P<label>[^<]+)</span>",
    re.IGNORECASE,
)
HTML_ATTR_RE = re.compile(r'([A-Za-z_:][-A-Za-z0-9_:.]*)="([^"]*)"')
GLOBAL_TRAINING_JSONL = "review_training.jsonl"
GLOBAL_TRAINING_SUMMARY = "review_training_summary.json"


def structured_lines(text: str) -> list[str]:
    """Split transcript text into reviewable sentence lines.

    Args:
        text: Plain transcript text.

    Returns:
        Non-empty sentence-like lines.
    """
    lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [part.strip() for part in SENTENCE_SPLIT_RE.split(line) if part.strip()]
        lines.extend(parts or [line])
    return lines


def numbered_text(lines: list[str]) -> str:
    """Format structured lines with stable one-based line numbers.

    Args:
        lines: Structured sentence lines.

    Returns:
        Numbered text payload.
    """
    width = max(4, len(str(len(lines))))
    return "\n".join(f"{index:0{width}d}\t{line}" for index, line in enumerate(lines, 1))



def load_numbered_lines(path: Path) -> list[str]:
    """Load a numbered structured transcript file.

    Args:
        path: Structured text path whose rows are formatted as number-tab-text.

    Returns:
        Text rows without the leading number column, or an empty list when the
        file does not exist.
    """
    if not path.exists():
        return []
    lines: list[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        match = NUMBERED_LINE_RE.match(raw_line)
        lines.append(match.group(1) if match else raw_line.strip())
    return lines


def aligned_context_lines(output_dir: Path, stem: str, merged_text: str) -> dict[str, list[str]]:
    """Load the latest three-column aligned context rows.

    Args:
        output_dir: Workflow output directory.
        stem: Transcript stem.
        merged_text: Fallback merged transcript text.

    Returns:
        Mapping with whisper, merged, and doubao aligned row lists.
    """
    whisper_lines = load_numbered_lines(output_path(output_dir, stem, ".whisper.structured.txt"))
    merged_lines = load_numbered_lines(output_path(output_dir, stem, ".merged_draft.structured.txt"))
    doubao_lines = load_numbered_lines(output_path(output_dir, stem, ".doubao.structured.txt"))
    if not merged_lines:
        merged_lines = structured_lines(merged_text)
    row_count = max(len(whisper_lines), len(merged_lines), len(doubao_lines))
    if not whisper_lines:
        whisper_lines = ["" for _ in range(row_count)]
    if not doubao_lines:
        doubao_lines = ["" for _ in range(row_count)]
    if len(merged_lines) < row_count:
        merged_lines.extend(["" for _ in range(row_count - len(merged_lines))])
    if len(whisper_lines) < row_count:
        whisper_lines.extend(["" for _ in range(row_count - len(whisper_lines))])
    if len(doubao_lines) < row_count:
        doubao_lines.extend(["" for _ in range(row_count - len(doubao_lines))])
    return {"whisper": whisper_lines, "merged": merged_lines, "doubao": doubao_lines}


def line_at(lines: list[str], line_number: int) -> str:
    """Return a one-based line safely.

    Args:
        lines: Structured rows.
        line_number: One-based line number.

    Returns:
        Row text or an empty string.
    """
    return lines[line_number - 1] if 1 <= line_number <= len(lines) else ""


def load_review_time_links(output_dir: Path, stem: str) -> dict[int, dict[str, str]]:
    """Load per-line media jump links from the generated three-column HTML."""
    path = output_path(output_dir, stem, ".three_column_review.html")
    if not path.exists():
        return {}
    links: dict[int, dict[str, str]] = {}
    html_text = path.read_text(encoding="utf-8")
    for match in REVIEW_TIME_BUTTON_RE.finditer(html_text):
        attrs = {
            name.lower(): html.unescape(value)
            for name, value in HTML_ATTR_RE.findall(match.group("attrs"))
        }
        time_value = attrs.get("data-time")
        if not time_value:
            continue
        index = int(match.group("line"))
        links.setdefault(
            index,
            {
                "time": time_value,
                "href": attrs.get("data-href", ""),
                "label": html.unescape(match.group("label")),
            },
        )
    return links


def line_for_token_position(lines: list[str], token_position: int) -> int:
    """Map a token offset to a structured line number.

    Args:
        lines: Structured sentence lines.
        token_position: Zero-based token offset in the full transcript.

    Returns:
        One-based line number.
    """
    seen = 0
    for index, line in enumerate(lines, 1):
        next_seen = seen + len(tokenize(line))
        if token_position < next_seen or (index == 1 and token_position == 0):
            return index
        seen = next_seen
    return len(lines) if lines else 0


def output_path(output_dir: Path, stem: str, suffix: str) -> Path:
    """Build a workflow output path for one generated artifact.

    Args:
        output_dir: Workflow output directory.
        stem: Audio/transcript stem.
        suffix: Artifact suffix including leading dot.

    Returns:
        Full artifact path.
    """
    return output_dir / f"{stem}{suffix}"


def load_json(path: Path) -> Any:
    """Load a JSON document with contextual errors.

    Args:
        path: JSON path to read.

    Returns:
        Parsed JSON value.
    """
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON: {path}") from exc


def safe_run_dir_name(name: str) -> str:
    """Return a filesystem-safe run folder name while preserving readable text."""
    cleaned = re.sub(r"[\\/:*?\"<>|]+", "_", name).strip().strip(".")
    return cleaned or "untitled_run"


def resolve_output_dir(output_dir: Path, stem: str, run_name: str | None, flat_output: bool) -> Path:
    """Resolve either an output root or an explicit per-run directory."""
    if flat_output:
        return output_dir
    run_dir_name = safe_run_dir_name(run_name or stem)
    if output_dir.name == run_dir_name:
        return output_dir
    if (output_dir / f"{stem}.lexical_candidates.json").exists():
        return output_dir
    return output_dir / run_dir_name


def load_candidates(output_dir: Path, stem: str) -> list[dict[str, Any]]:
    """Load lexical candidates and attach one-based ids.

    Args:
        output_dir: Workflow output directory.
        stem: Transcript stem.

    Returns:
        Candidate dictionaries with an id field.
    """
    path = output_path(output_dir, stem, ".lexical_candidates.json")
    items = load_json(path)
    if not isinstance(items, list):
        raise RuntimeError(f"Expected a list of candidates in {path}.")
    candidates: list[dict[str, Any]] = []
    for index, item in enumerate(items, 1):
        if not isinstance(item, dict):
            raise RuntimeError(f"Candidate {index} is not an object in {path}.")
        candidate = dict(item)
        candidate["id"] = index
        candidates.append(candidate)
    return candidates


def decisions_path(output_dir: Path, stem: str) -> Path:
    """Return the saved candidate decision JSON path.

    Args:
        output_dir: Workflow output directory.
        stem: Transcript stem.

    Returns:
        Decision JSON path.
    """
    return output_path(output_dir, stem, ".candidate_decisions.json")


def load_saved_decisions(output_dir: Path, stem: str) -> tuple[set[int], dict[int, str], dict[int, str]]:
    """Load saved accepted ids and manual replacement text.

    Args:
        output_dir: Workflow output directory.
        stem: Transcript stem.

    Returns:
        Accepted one-based candidate ids, manual fragment replacements by id,
        and manual full-line replacements by id.
    """
    path = decisions_path(output_dir, stem)
    if not path.exists():
        return set(), {}, {}
    payload = load_json(path)
    if not isinstance(payload, dict):
        return set(), {}, {}
    accepted = {int(item) for item in payload.get("accepted", [])}
    raw_replacements = payload.get("replacements", {})
    replacements: dict[int, str] = {}
    if isinstance(raw_replacements, dict):
        for key, value in raw_replacements.items():
            replacement = str(value).strip()
            if replacement:
                replacements[int(key)] = replacement
    raw_line_replacements = payload.get("line_replacements", {})
    line_replacements: dict[int, str] = {}
    if isinstance(raw_line_replacements, dict):
        for key, value in raw_line_replacements.items():
            replacement = str(value).strip()
            if replacement:
                line_replacements[int(key)] = replacement
    return accepted, replacements, line_replacements


def load_saved_accepts(output_dir: Path, stem: str) -> set[int]:
    """Load previously saved accepted candidate ids.

    Args:
        output_dir: Workflow output directory.
        stem: Transcript stem.

    Returns:
        Accepted one-based candidate ids.
    """
    accepted, _, _ = load_saved_decisions(output_dir, stem)
    return accepted


def save_decisions(
    output_dir: Path,
    stem: str,
    accepted: set[int],
    replacements: dict[int, str] | None = None,
    line_replacements: dict[int, str] | None = None,
) -> Path:
    """Persist accepted candidate ids and manual replacements.

    Args:
        output_dir: Workflow output directory.
        stem: Transcript stem.
        accepted: Accepted one-based candidate ids.
        replacements: Manual fragment replacement text keyed by candidate id.
        line_replacements: Manual full-line replacement text keyed by candidate id.

    Returns:
        Written decision JSON path.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    path = decisions_path(output_dir, stem)
    clean_replacements = {
        str(candidate_id): replacement.strip()
        for candidate_id, replacement in sorted((replacements or {}).items())
        if replacement.strip()
    }
    clean_line_replacements = {
        str(candidate_id): replacement.strip()
        for candidate_id, replacement in sorted((line_replacements or {}).items())
        if replacement.strip()
    }
    payload = {
        "stem": stem,
        "accepted": sorted(accepted),
        "replacements": clean_replacements,
        "line_replacements": clean_line_replacements,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def comparable_sequence(tokens: list[str]) -> list[str]:
    """Build comparable non-punctuation token sequence.

    Args:
        tokens: Original tokens.

    Returns:
        Comparable token strings.
    """
    return [value for token in tokens if (value := comparable(token))]


def comparable_items(tokens: list[str]) -> list[tuple[int, str]]:
    """Build comparable token metadata for span search.

    Args:
        tokens: Full token stream.

    Returns:
        Pairs of original token index and comparable token string.
    """
    return [(index, value) for index, token in enumerate(tokens) if (value := comparable(token))]


def find_candidate_span(tokens: list[str], candidate: dict[str, Any], estimated_position: int, min_start: int) -> tuple[int, int] | None:
    """Find the current token span for a candidate's Whisper text.

    Args:
        tokens: Current final-draft tokens.
        candidate: Candidate dictionary.
        estimated_position: Approximate token position after previous edits.
        min_start: Preferred lower bound to avoid matching earlier duplicates.

    Returns:
        Token span, or None if not found.
    """
    needle = comparable_sequence(tokenize(str(candidate.get("whisper_text", ""))))
    if not needle:
        return None
    items = comparable_items(tokens)
    matches: list[tuple[int, int]] = []
    size = len(needle)
    for index in range(0, len(items) - size + 1):
        if [value for _, value in items[index:index + size]] != needle:
            continue
        start = items[index][0]
        end = items[index + size - 1][0] + 1
        if start >= min_start:
            matches.append((start, end))
    if not matches:
        for index in range(0, len(items) - size + 1):
            if [value for _, value in items[index:index + size]] == needle:
                start = items[index][0]
                end = items[index + size - 1][0] + 1
                matches.append((start, end))
    if not matches:
        return None
    return min(matches, key=lambda span: abs(span[0] - estimated_position))


def find_line_span(tokens: list[str], line_text: str, estimated_position: int, min_start: int) -> tuple[int, int] | None:
    """Find the current token span for a full structured line."""
    needle = comparable_sequence(tokenize(line_text))
    if not needle:
        return None
    items = comparable_items(tokens)
    matches: list[tuple[int, int]] = []
    size = len(needle)
    for index in range(0, len(items) - size + 1):
        if [value for _, value in items[index:index + size]] != needle:
            continue
        start = items[index][0]
        end = items[index + size - 1][0] + 1
        while end < len(tokens) and not comparable(tokens[end]):
            end += 1
        if start >= min_start:
            matches.append((start, end))
    if not matches:
        for index in range(0, len(items) - size + 1):
            if [value for _, value in items[index:index + size]] == needle:
                start = items[index][0]
                end = items[index + size - 1][0] + 1
                while end < len(tokens) and not comparable(tokens[end]):
                    end += 1
                matches.append((start, end))
    if not matches:
        return None
    return min(matches, key=lambda span: abs(span[0] - estimated_position))


def apply_candidate_decisions(
    merged_text: str,
    candidates: list[dict[str, Any]],
    accepted: set[int],
    replacements: dict[int, str] | None = None,
    line_replacements: dict[int, str] | None = None,
    merged_lines: list[str] | None = None,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Apply accepted lexical replacements to the merged draft.

    Args:
        merged_text: Base merged draft text before manual candidate choices.
        candidates: Candidate dictionaries with one-based ids and positions.
        accepted: Accepted one-based candidate ids.
        replacements: Manual fragment replacement text keyed by candidate id. Non-empty
            manual text takes precedence over the Doubao candidate text.
        line_replacements: Manual full-line replacement text keyed by candidate
            id. Non-empty full-line text takes precedence over fragment
            replacement and replaces the candidate's entire merged line.
        merged_lines: Optional aligned structured merged rows used as the
            candidate line-number coordinate system.

    Returns:
        Final text, applied replacement records, and failed replacement records.
    """
    if merged_lines is not None:
        merged_lines = [line.strip() for line in merged_lines if line.strip()]
        merged_text = "\n".join(merged_lines)
    else:
        merged_lines = structured_lines(merged_text)
    tokens = tokenize(merged_text)
    applied: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    token_delta = 0
    min_start = 0
    candidate_by_id = {int(candidate["id"]): candidate for candidate in candidates}
    replacements = replacements or {}
    line_replacements = line_replacements or {}
    line_start_positions: dict[int, int] = {}
    seen_tokens = 0
    for index, line in enumerate(merged_lines, 1):
        line_start_positions[index] = seen_tokens
        seen_tokens += len(tokenize(line))
    replaced_line_starts: dict[int, int] = {}
    for candidate_id in sorted(accepted):
        candidate = candidate_by_id.get(candidate_id)
        if candidate is None:
            failed.append({"id": candidate_id, "error": "missing candidate"})
            continue
        manual_replacement = replacements.get(candidate_id, "").strip()
        manual_line_replacement = line_replacements.get(candidate_id, "").strip()
        replacement_text = manual_replacement or str(candidate.get("doubao_text", ""))
        replacement_tokens = tokenize(replacement_text)
        estimated = int(candidate.get("whisper_token_position", candidate.get("token_position", candidate.get("position", 0)))) + token_delta
        operation = str(candidate.get("operation", "replace"))
        line_number = int(candidate.get("position", 0))
        if line_number in replaced_line_starts:
            record = dict(candidate)
            record.update({
                "applied_position": replaced_line_starts.get(line_number, line_start_positions.get(line_number, estimated)),
                "applied_original_text": str(candidate.get("whisper_text", "")),
                "applied_replacement_text": manual_line_replacement or replacement_text,
                "manual_replacement_text": manual_replacement,
                "manual_line_replacement_text": manual_line_replacement,
                "covered_by_line_replacement": True,
            })
            applied.append(record)
            continue
        if manual_line_replacement:
            if not (1 <= line_number <= len(merged_lines)):
                failed.append({"id": candidate_id, "error": "line not found", "candidate": candidate})
                continue
            line_span = find_line_span(tokens, merged_lines[line_number - 1], estimated, min_start)
            if line_span is None:
                failed.append({"id": candidate_id, "error": "line text not found", "candidate": candidate})
                continue
            start, end = line_span
            original_tokens = tokens[start:end]
            replacement_tokens = tokenize(manual_line_replacement)
            tokens[start:end] = replacement_tokens
            token_delta += len(replacement_tokens) - (end - start)
            min_start = start + len(replacement_tokens)
            replaced_line_starts[line_number] = start
            record = dict(candidate)
            record.update({
                "applied_position": start,
                "applied_original_text": detokenize(original_tokens),
                "applied_replacement_text": detokenize(replacement_tokens),
                "manual_replacement_text": "",
                "manual_line_replacement_text": manual_line_replacement,
            })
            applied.append(record)
            continue
        if operation in {"insert_after", "insert_at"}:
            insert_at = min(max(estimated, min_start), len(tokens))
            tokens[insert_at:insert_at] = replacement_tokens
            token_delta += len(replacement_tokens)
            min_start = insert_at + len(replacement_tokens)
            record = dict(candidate)
            record.update({
                "applied_position": insert_at,
                "applied_original_text": "",
                "applied_replacement_text": detokenize(replacement_tokens),
                "manual_replacement_text": manual_replacement,
                "manual_line_replacement_text": "",
            })
            applied.append(record)
            continue
        span = find_candidate_span(tokens, candidate, estimated, min_start)
        if span is None:
            failed.append({"id": candidate_id, "error": "original text not found", "candidate": candidate})
            continue
        start, end = span
        original_tokens = tokens[start:end]
        tokens[start:end] = replacement_tokens
        token_delta += len(replacement_tokens) - (end - start)
        min_start = start + len(replacement_tokens)
        record = dict(candidate)
        record.update({
            "applied_position": start,
            "applied_original_text": detokenize(original_tokens),
            "applied_replacement_text": detokenize(replacement_tokens),
            "manual_replacement_text": manual_replacement,
            "manual_line_replacement_text": "",
        })
        applied.append(record)
    return detokenize(tokens), applied, failed


def build_final_report(stem: str, final_lines: list[str], candidates: list[dict[str, Any]], accepted: set[int], applied: list[dict[str, Any]], failed: list[dict[str, Any]]) -> str:
    """Build the final manual-candidate application report.

    Args:
        stem: Transcript stem.
        final_lines: Structured final transcript lines.
        candidates: All candidate dictionaries.
        accepted: Accepted one-based candidate ids.
        applied: Successfully applied records.
        failed: Failed records.

    Returns:
        Human-readable final report text.
    """
    width = max(4, len(str(len(final_lines))))
    lines = [f"最终实词复核报告：{stem}", f"候选总数：{len(candidates)}", f"采纳数量：{len(accepted)}", f"成功应用：{len(applied)}", f"未应用：{len(failed)}", "", "采纳明细："]
    if not applied:
        lines.append("- 无")
    for index, record in enumerate(applied, 1):
        line_number = line_for_token_position(final_lines, int(record.get("applied_position", 0)))
        if record.get("covered_by_line_replacement"):
            lines.append(
                f"{index}. {line_number:0{width}d}行：采纳第{record['id']}条，"
                f"已由同一行人工整句替换覆盖；Whisper“{record.get('applied_original_text', record.get('whisper_text', ''))}”；"
                f"豆包“{record.get('applied_replacement_text', record.get('doubao_text', ''))}”"
            )
            continue
        source_label = "人工整句" if record.get("manual_line_replacement_text") else ("人工" if record.get("manual_replacement_text") else "豆包")
        lines.append(f"{index}. {line_number:0{width}d}行：采纳第{record['id']}条，Whisper“{record.get('applied_original_text', record.get('whisper_text', ''))}”改为{source_label}“{record.get('applied_replacement_text', record.get('doubao_text', ''))}”")
    if failed:
        lines.extend(["", "未应用明细："])
        for record in failed:
            candidate = record.get("candidate", {})
            lines.append(f"- 第{record.get('id')}条未应用：{record.get('error')}；Whisper“{candidate.get('whisper_text', '')}”；豆包“{candidate.get('doubao_text', '')}”")
    return "\n".join(lines) + "\n"


def review_decision_kind(candidate_id: int, accepted: set[int], replacements: dict[int, str], line_replacements: dict[int, str]) -> str:
    """Classify one human review decision for training data."""
    if candidate_id not in accepted:
        return "reject"
    if line_replacements.get(candidate_id, "").strip():
        return "manual_line"
    if replacements.get(candidate_id, "").strip():
        return "manual_fragment"
    return "accept_doubao"


def build_training_examples(
    stem: str,
    candidates: list[dict[str, Any]],
    accepted: set[int],
    replacements: dict[int, str],
    line_replacements: dict[int, str],
    applied: list[dict[str, Any]],
    failed: list[dict[str, Any]],
    contexts: dict[str, list[str]],
) -> list[dict[str, Any]]:
    """Build per-candidate training examples from a completed review."""
    applied_by_id = {int(record["id"]): record for record in applied if "id" in record}
    failed_by_id = {int(record["id"]): record for record in failed if "id" in record}
    examples: list[dict[str, Any]] = []
    for candidate in candidates:
        candidate_id = int(candidate["id"])
        line_number = int(candidate.get("position", 0))
        decision = review_decision_kind(candidate_id, accepted, replacements, line_replacements)
        if decision == "accept_doubao" and not str(candidate.get("doubao_text", "")).strip():
            decision = "accept_empty"
        applied_record = applied_by_id.get(candidate_id, {})
        failed_record = failed_by_id.get(candidate_id, {})
        examples.append(
            {
                "stem": stem,
                "candidate_id": candidate_id,
                "line_number": line_number,
                "accepted": candidate_id in accepted,
                "decision": decision,
                "operation": str(candidate.get("operation", "replace")),
                "confidence": float(candidate.get("confidence", 0.0)),
                "judgment": str(candidate.get("judgment", "")),
                "whisper_text": str(candidate.get("whisper_text", "")),
                "doubao_text": str(candidate.get("doubao_text", "")),
                "manual_replacement": replacements.get(candidate_id, ""),
                "manual_line_replacement": line_replacements.get(candidate_id, ""),
                "applied_original_text": str(applied_record.get("applied_original_text", "")),
                "applied_replacement_text": str(applied_record.get("applied_replacement_text", "")),
                "apply_error": str(failed_record.get("error", "")),
                "context": {
                    "whisper": line_at(contexts.get("whisper", []), line_number),
                    "merged": line_at(contexts.get("merged", []), line_number),
                    "doubao": line_at(contexts.get("doubao", []), line_number),
                },
            }
        )
    return examples


def build_training_summary(examples: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize review outcomes for confidence calibration."""
    def add_bucket(bucket: dict[str, dict[str, Any]], key: str, example: dict[str, Any]) -> None:
        item = bucket.setdefault(key, {"total": 0, "accepted": 0, "manual": 0, "rejected": 0})
        item["total"] += 1
        if example["accepted"]:
            item["accepted"] += 1
        if str(example["decision"]).startswith("manual_"):
            item["manual"] += 1
        if example["decision"] == "reject":
            item["rejected"] += 1

    by_confidence: dict[str, dict[str, Any]] = {}
    by_judgment: dict[str, dict[str, Any]] = {}
    by_operation: dict[str, dict[str, Any]] = {}
    for example in examples:
        add_bucket(by_confidence, f"{float(example['confidence']):.2f}", example)
        add_bucket(by_judgment, str(example["judgment"]), example)
        add_bucket(by_operation, str(example["operation"]), example)
    for bucket in (by_confidence, by_judgment, by_operation):
        for item in bucket.values():
            item["accept_rate"] = round(item["accepted"] / item["total"], 4) if item["total"] else 0.0
            item["manual_rate"] = round(item["manual"] / item["total"], 4) if item["total"] else 0.0
    return {
        "total": len(examples),
        "accepted": sum(1 for example in examples if example["accepted"]),
        "manual": sum(1 for example in examples if str(example["decision"]).startswith("manual_")),
        "rejected": sum(1 for example in examples if example["decision"] == "reject"),
        "by_confidence": by_confidence,
        "by_judgment": by_judgment,
        "by_operation": by_operation,
    }


def write_training_outputs(
    output_dir: Path,
    stem: str,
    candidates: list[dict[str, Any]],
    accepted: set[int],
    replacements: dict[int, str],
    line_replacements: dict[int, str],
    applied: list[dict[str, Any]],
    failed: list[dict[str, Any]],
    merged_text: str,
) -> dict[str, str]:
    """Write review training JSONL and a calibration summary."""
    contexts = aligned_context_lines(output_dir, stem, merged_text)
    examples = build_training_examples(stem, candidates, accepted, replacements, line_replacements, applied, failed, contexts)
    jsonl_path = output_path(output_dir, stem, ".review_training.jsonl")
    summary_path = output_path(output_dir, stem, ".review_training_summary.json")
    jsonl_path.write_text(
        "".join(json.dumps(example, ensure_ascii=False, sort_keys=True) + "\n" for example in examples),
        encoding="utf-8",
    )
    summary_path.write_text(json.dumps(build_training_summary(examples), ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    global_paths = write_global_training_outputs(training_root(output_dir), stem, examples)
    return {
        "training_jsonl": str(jsonl_path),
        "training_summary": str(summary_path),
        **global_paths,
    }


def load_training_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load existing training examples from JSONL, skipping invalid rows."""
    if not path.exists():
        return []
    examples: list[dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        try:
            item = json.loads(raw_line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            examples.append(item)
    return examples


def training_root(output_dir: Path) -> Path:
    """Return the shared training dataset directory for this output folder."""
    return output_dir.parent if output_dir.name.startswith("outputs") else output_dir


def write_global_training_outputs(root_dir: Path, stem: str, examples: list[dict[str, Any]]) -> dict[str, str]:
    """Upsert one document's examples into the shared training dataset."""
    jsonl_path = root_dir / GLOBAL_TRAINING_JSONL
    summary_path = root_dir / GLOBAL_TRAINING_SUMMARY
    existing = [example for example in load_training_jsonl(jsonl_path) if example.get("stem") != stem]
    combined = existing + examples
    jsonl_path.write_text(
        "".join(json.dumps(example, ensure_ascii=False, sort_keys=True) + "\n" for example in combined),
        encoding="utf-8",
    )
    summary_path.write_text(json.dumps(build_training_summary(combined), ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"global_training_jsonl": str(jsonl_path), "global_training_summary": str(summary_path)}


def apply_and_write_outputs(
    output_dir: Path,
    stem: str,
    accepted: set[int],
    replacements: dict[int, str] | None = None,
    line_replacements: dict[int, str] | None = None,
) -> dict[str, str | int]:
    """Apply accepted candidates and write final artifacts.

    Args:
        output_dir: Workflow output directory.
        stem: Transcript stem.
        accepted: Accepted one-based candidate ids.
        replacements: Manual fragment replacement text keyed by candidate id.
        line_replacements: Manual full-line replacement text keyed by candidate id.

    Returns:
        Summary with output paths and counts.
    """
    candidates = load_candidates(output_dir, stem)
    merged_text = output_path(output_dir, stem, ".merged_draft.txt").read_text(encoding="utf-8")
    merged_lines = load_numbered_lines(output_path(output_dir, stem, ".merged_draft.structured.txt"))
    final_text, applied, failed = apply_candidate_decisions(
        merged_text,
        candidates,
        accepted,
        replacements,
        line_replacements,
        merged_lines=merged_lines or None,
    )
    final_lines = structured_lines(final_text)
    final_path = output_path(output_dir, stem, ".final_draft.txt")
    final_structured_path = output_path(output_dir, stem, ".final_draft.structured.txt")
    final_report_path = output_path(output_dir, stem, ".final_report.txt")
    decisions_json_path = save_decisions(output_dir, stem, accepted, replacements, line_replacements)
    final_path.write_text(final_text + ("\n" if final_text and not final_text.endswith("\n") else ""), encoding="utf-8")
    final_structured_path.write_text(numbered_text(final_lines) + "\n", encoding="utf-8")
    final_report_path.write_text(build_final_report(stem, final_lines, candidates, accepted, applied, failed), encoding="utf-8")
    training_paths = write_training_outputs(
        output_dir,
        stem,
        candidates,
        accepted,
        replacements or {},
        line_replacements or {},
        applied,
        failed,
        merged_text,
    )
    return {
        "accepted": len(accepted),
        "applied": len(applied),
        "failed": len(failed),
        "decisions_json": str(decisions_json_path),
        "final_draft": str(final_path),
        "final_structured": str(final_structured_path),
        "final_report": str(final_report_path),
        **training_paths,
    }


def write_training_outputs_from_saved_decisions(output_dir: Path, stem: str) -> dict[str, str | int]:
    """Create training data from saved decisions without rewriting final text."""
    candidates = load_candidates(output_dir, stem)
    accepted, replacements, line_replacements = load_saved_decisions(output_dir, stem)
    merged_text = output_path(output_dir, stem, ".merged_draft.txt").read_text(encoding="utf-8")
    merged_lines = load_numbered_lines(output_path(output_dir, stem, ".merged_draft.structured.txt"))
    _final_text, applied, failed = apply_candidate_decisions(
        merged_text,
        candidates,
        accepted,
        replacements,
        line_replacements,
        merged_lines=merged_lines or None,
    )
    paths = write_training_outputs(output_dir, stem, candidates, accepted, replacements, line_replacements, applied, failed, merged_text)
    return {"examples": len(candidates), "accepted": len(accepted), "applied": len(applied), "failed": len(failed), **paths}


def candidate_context(lines: list[str], candidate: dict[str, Any]) -> tuple[int, str]:
    """Find display context for a candidate by Whisper line number.

    Args:
        lines: Structured merged draft lines aligned to Whisper rows.
        candidate: Candidate dictionary.

    Returns:
        One-based line number and line text.
    """
    line_number = int(candidate.get("position", 0))
    if 1 <= line_number <= len(lines):
        return line_number, lines[line_number - 1]
    token_position = int(candidate.get("whisper_token_position", candidate.get("token_position", 0)))
    line_number = line_for_token_position(lines, token_position)
    if 1 <= line_number <= len(lines):
        return line_number, lines[line_number - 1]
    return 0, ""


def review_line_label(line_number: int, time_links: dict[int, dict[str, str]]) -> str:
    """Render a candidate context line number, with media jump when available."""
    line_text = f"{line_number:04d}"
    link = time_links.get(line_number)
    if not link:
        return f'<span class="context-line-number">{line_text}</span>'
    label = html.escape(link["label"])
    if not link.get("href"):
        return f'<span class="context-line-number time-link">{line_text}<span>{label}</span></span>'
    href = html.escape(link["href"], quote=True)
    return (
        f'<a class="context-line-number time-link" href="{href}" target="_blank" rel="noopener" '
        f'title="打开视频 {label}">{line_text}<span>{label}</span></a>'
    )


def context_cell(label: str, line_number: int, text: str, time_links: dict[int, dict[str, str]]) -> str:
    """Render one candidate aligned-context cell.

    Args:
        label: Column label.
        line_number: Whisper line number.
        text: Context row text.
        time_links: Per-line media jump links.

    Returns:
        Escaped HTML context cell.
    """
    plain = html.escape(f"{line_number:04d}\t{text}", quote=True)
    return (
        f'<div class="context-cell" data-plain="{plain}"><b>{html.escape(label)}</b>'
        f'<p>{review_line_label(line_number, time_links)}\t{html.escape(text)}</p></div>'
    )


def build_candidate_review_html(output_dir: Path, stem: str, served: bool = True) -> str:
    """Build the candidate review webpage.

    Args:
        output_dir: Workflow output directory.
        stem: Transcript stem.
        served: Whether API-backed apply controls should be enabled.

    Returns:
        Complete HTML document.
    """
    candidates = load_candidates(output_dir, stem)
    accepted, saved_replacements, saved_line_replacements = load_saved_decisions(output_dir, stem)
    merged_text = output_path(output_dir, stem, ".merged_draft.txt").read_text(encoding="utf-8")
    contexts = aligned_context_lines(output_dir, stem, merged_text)
    time_links = load_review_time_links(output_dir, stem)
    merged_lines = contexts["merged"]
    whisper_lines = contexts["whisper"]
    doubao_lines = contexts["doubao"]
    rows: list[str] = []
    for candidate in candidates:
        candidate_id = int(candidate["id"])
        line_number, context = candidate_context(merged_lines, candidate)
        checked = " checked" if candidate_id in accepted else ""
        confidence = float(candidate.get("confidence", 0.0))
        whisper_line = int(candidate.get("position", line_number))
        manual_value = html.escape(saved_replacements.get(candidate_id, ""), quote=True)
        line_manual_value = html.escape(saved_line_replacements.get(candidate_id, ""))
        merged_context = html.escape(context, quote=True)
        search_text = html.escape(str(candidate.get("whisper_text", "") + " " + candidate.get("doubao_text", "")).lower())
        whisper_candidate_text = str(candidate.get("whisper_text", ""))
        if str(candidate.get("operation", "replace")) in {"insert_after", "insert_at"} and not whisper_candidate_text:
            whisper_candidate_text = "（Whisper/Merged 缺失）"
        context_html = "".join(
            [
                context_cell("Whisper", line_number, line_at(whisper_lines, line_number), time_links),
                context_cell("Merged", line_number, context, time_links),
                context_cell("Doubao", line_number, line_at(doubao_lines, line_number), time_links),
            ]
        )
        rows.append(f'<article class="candidate" data-id="{candidate_id}" data-text="{search_text}"><label class="choice"><input type="checkbox" class="accept" value="{candidate_id}"{checked}>采纳此条</label><div class="meta">#{candidate_id} · Whisper 第 {whisper_line:04d} 行 · 三栏上下文第 {line_number:04d} 行 · 置信度 {confidence:.2f}</div><div class="pair"><div><b>Whisper 候选</b><p>{html.escape(whisper_candidate_text)}</p></div><div><b>豆包候选</b><p>{html.escape(str(candidate.get("doubao_text", "")))}</p></div></div><label class="manual-label">人工填写候选替换文本<input class="manual" data-id="{candidate_id}" value="{manual_value}" placeholder="留空则采用豆包候选"></label><label class="manual-label">人工填写整句替换<textarea class="line-manual" data-id="{candidate_id}" placeholder="{merged_context}">{line_manual_value}</textarea></label><p class="judgment">{html.escape(str(candidate.get("judgment", "")))}</p><div class="context-grid">{context_html}</div></article>')
    disabled = ""
    apply_label = "生成最终报告" if served else "复制 JSON 后生成最终报告"
    apply_command = f"python3 candidate_review.py --output-dir {output_dir} --stem {stem} --apply-decisions {output_path(output_dir, stem, '.candidate_decisions.json')}"
    three_column_href = "/three-column" if served else output_path(output_dir, stem, ".three_column_review.html").name
    api_notice = "" if served else f'<p class="notice">当前是静态文件模式：选择会实时保存在本浏览器，但不会自动写回磁盘。请点“复制 JSON 后生成最终报告”，再把 JSON 交给 Codex，或保存为 <code>{html.escape(str(output_path(output_dir, stem, ".candidate_decisions.json")))}</code> 后运行：<code>{html.escape(apply_command)}</code></p>'
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(stem)} 实词复核</title>
  <style>
    :root {{ font-family: Arial, Helvetica, sans-serif; color: #202124; background: #f6f7f9; }}
    body {{ margin: 0; padding: 16px; }}
    h1 {{ margin: 0 0 6px; font-size: 18px; }}
    .subtle {{ color: #5f6368; font-size: 13px; }}
    .toolbar {{ position: sticky; top: 0; z-index: 2; display: flex; flex-wrap: wrap; gap: 8px; align-items: center; padding: 10px; margin-bottom: 12px; background: #fff; border: 1px solid #d7dbe2; border-radius: 6px; }}
    button, .toolbar-link {{ border: 1px solid #c5cad3; background: #fff; border-radius: 5px; padding: 7px 10px; font-size: 13px; cursor: pointer; color: #202124; text-decoration: none; }}
    button.primary {{ background: #1a73e8; border-color: #1a73e8; color: white; }}
    button:disabled {{ opacity: .5; cursor: not-allowed; }}
    input[type="search"] {{ min-width: 240px; padding: 7px 9px; border: 1px solid #c5cad3; border-radius: 5px; font-size: 13px; }}
    .notice, #status {{ margin: 0 0 10px; color: #5f6368; font-size: 13px; }}
    .candidate {{ display: grid; gap: 8px; padding: 12px; margin-bottom: 10px; background: #fff; border: 1px solid #d7dbe2; border-radius: 6px; }}
    .candidate.accepted {{ border-color: #58b36f; box-shadow: inset 4px 0 0 #58b36f; }}
    .choice {{ font-weight: 700; }}
    .choice input {{ margin-right: 8px; }}
    .meta {{ color: #5f6368; font-size: 12px; }}
    .pair, .context-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }}
    .context-grid {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
    .pair div, .context-cell {{ background: #f8fafc; border: 1px solid #e5e7eb; border-radius: 5px; padding: 8px; }}
    .pair b, .context-cell b {{ display: block; margin-bottom: 4px; font-size: 12px; color: #374151; }}
    .pair p, .context-cell p, .judgment, .context {{ margin: 0; font-size: 13px; line-height: 1.45; overflow-wrap: anywhere; }}
    .context-line-number {{ display: inline-grid; grid-template-columns: auto auto; gap: 4px; align-items: baseline; margin-right: 4px; color: #6b7280; font-family: Menlo, Consolas, monospace; font-size: 12px; text-decoration: none; }}
    .context-line-number span {{ color: #1f5fbf; font-size: 11px; }}
    .time-link:hover span {{ text-decoration: underline; }}
    .manual-label {{ display: grid; gap: 5px; font-size: 12px; font-weight: 700; color: #374151; }}
    .manual, .line-manual {{ width: min(980px, 100%); box-sizing: border-box; padding: 7px 9px; border: 1px solid #c5cad3; border-radius: 5px; font-size: 13px; }}
    .line-manual {{ min-height: 58px; font-family: Arial, Helvetica, sans-serif; line-height: 1.4; resize: vertical; }}
    .judgment {{ color: #374151; }}
    .context {{ padding: 8px; background: #fffdf2; border-left: 3px solid #e3b341; }}
    .context-grid {{ padding: 8px; background: #fffdf2; border-left: 3px solid #e3b341; }}
    textarea {{ width: 100%; min-height: 110px; margin-top: 8px; font-family: Menlo, Consolas, monospace; font-size: 12px; }}
  </style>
</head>
<body>
  <header><h1>{html.escape(stem)} 实词候选复核</h1><div class="subtle">共 {len(candidates)} 条候选；勾选表示采用豆包文本替换 Whisper 文本。</div></header>
  <section class="toolbar">
    <input id="search" type="search" placeholder="搜索候选文本">
    <button id="selectAll">全选可见</button>
    <button id="clearAll">清空可见</button>
    <button id="download">下载选择 JSON</button>
    <button id="copyJson">复制选择 JSON</button>
    <a class="toolbar-link" href="{html.escape(three_column_href, quote=True)}" target="_blank" rel="noopener">三栏审阅</a>
    <button id="apply" class="primary" {disabled}>{apply_label}</button>
    <span id="summary"></span>
  </section>
  {api_notice}
  <main id="list">{''.join(rows)}</main>
  <textarea id="jsonOut" aria-label="selection json"></textarea>
  <p id="status"></p>
  <script>
    const served = {str(served).lower()};
    const stem = {json.dumps(stem, ensure_ascii=False)};
    const applyCommand = {json.dumps(apply_command, ensure_ascii=False)};
    const boxes = Array.from(document.querySelectorAll('.accept'));
    const manualInputs = Array.from(document.querySelectorAll('.manual'));
    const lineManualInputs = Array.from(document.querySelectorAll('.line-manual'));
    const search = document.getElementById('search');
    const summary = document.getElementById('summary');
    const jsonOut = document.getElementById('jsonOut');
    const statusEl = document.getElementById('status');
    const storageKey = `candidate-review:${{stem}}`;
    function acceptedIds() {{ return boxes.filter(box => box.checked).map(box => Number(box.value)); }}
    function manualReplacements() {{
      const out = {{}};
      manualInputs.forEach(input => {{
        const value = input.value.trim();
        const id = Number(input.dataset.id);
        const box = boxes.find(item => Number(item.value) === id);
        if (box && box.checked && value) out[id] = value;
      }});
      return out;
    }}
    function manualLineReplacements() {{
      const out = {{}};
      lineManualInputs.forEach(input => {{
        const value = input.value.trim();
        const id = Number(input.dataset.id);
        const box = boxes.find(item => Number(item.value) === id);
        if (box && box.checked && value) out[id] = value;
      }});
      return out;
    }}
    function selectionPayload() {{ return {{ stem, accepted: acceptedIds(), replacements: manualReplacements(), line_replacements: manualLineReplacements() }}; }}
    function applySelectionPayload(payload) {{
      if (!payload || payload.stem !== stem) return;
      const accepted = new Set((payload.accepted || []).map(Number));
      boxes.forEach(box => {{ box.checked = accepted.has(Number(box.value)); }});
      manualInputs.forEach(input => {{
        const value = (payload.replacements || {{}})[input.dataset.id] || "";
        input.value = value;
      }});
      lineManualInputs.forEach(input => {{
        const value = (payload.line_replacements || {{}})[input.dataset.id] || "";
        input.value = value;
      }});
    }}
    function loadSavedSelection() {{
      try {{
        const raw = localStorage.getItem(storageKey);
        if (raw) applySelectionPayload(JSON.parse(raw));
      }} catch (error) {{
        statusEl.textContent = '读取本地保存失败，请使用页面底部 JSON 文本恢复。';
      }}
    }}
    function saveSelection(payload) {{
      try {{
        localStorage.setItem(storageKey, JSON.stringify(payload));
      }} catch (error) {{
        statusEl.textContent = '浏览器本地保存失败，请复制页面底部 JSON。';
      }}
    }}
    function refresh() {{
      const payload = selectionPayload();
      summary.textContent = `已采纳 ${{acceptedIds().length}} / ${{boxes.length}}`;
      jsonOut.value = JSON.stringify(payload, null, 2);
      boxes.forEach(box => box.closest('.candidate').classList.toggle('accepted', box.checked));
      saveSelection(payload);
    }}
    function visibleBoxes() {{ return boxes.filter(box => box.closest('.candidate').style.display !== 'none'); }}
    boxes.forEach(box => box.addEventListener('change', refresh));
    manualInputs.forEach(input => input.addEventListener('input', () => {{
      const box = boxes.find(item => item.value === input.dataset.id);
      if (box && input.value.trim()) box.checked = true;
      refresh();
    }}));
    lineManualInputs.forEach(input => input.addEventListener('input', () => {{
      const box = boxes.find(item => item.value === input.dataset.id);
      if (box && input.value.trim()) box.checked = true;
      refresh();
    }}));
    search.addEventListener('input', () => {{
      const q = search.value.trim().toLowerCase();
      document.querySelectorAll('.candidate').forEach(card => {{ card.style.display = !q || card.dataset.text.includes(q) ? '' : 'none'; }});
    }});
    document.getElementById('selectAll').addEventListener('click', () => {{ visibleBoxes().forEach(box => box.checked = true); refresh(); }});
    document.getElementById('clearAll').addEventListener('click', () => {{ visibleBoxes().forEach(box => box.checked = false); refresh(); }});
    function downloadSelectionJson() {{
      const blob = new Blob([JSON.stringify(selectionPayload(), null, 2) + '\\n'], {{type: 'application/json'}});
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${{stem}}.candidate_decisions.json`;
      a.click();
      URL.revokeObjectURL(url);
    }}
    document.getElementById('download').addEventListener('click', downloadSelectionJson);
    async function copySelectionJson(statusText) {{
      const text = JSON.stringify(selectionPayload(), null, 2) + '\\n';
      jsonOut.value = text;
      jsonOut.focus();
      jsonOut.select();
      try {{
        await navigator.clipboard.writeText(text);
        statusEl.textContent = statusText || '选择 JSON 已复制。';
      }} catch (error) {{
        document.execCommand('copy');
        statusEl.textContent = statusText || '选择 JSON 已选中并尝试复制；如剪贴板受限，可直接复制页面底部文本。';
      }}
    }}
    document.getElementById('copyJson').addEventListener('click', () => copySelectionJson('选择 JSON 已复制。'));
    document.getElementById('apply').addEventListener('click', async () => {{
      if (!served) {{
        await copySelectionJson(`静态文件不能直接写最终报告；选择 JSON 已复制/显示在页面底部。把 JSON 交给 Codex，或保存到 candidate_decisions.json 后运行：${{applyCommand}}`);
        return;
      }}
      statusEl.textContent = '正在生成最终报告...';
      const response = await fetch('/api/apply', {{ method: 'POST', headers: {{'Content-Type': 'application/json'}}, body: JSON.stringify(selectionPayload()) }});
      const data = await response.json();
      if (!response.ok) {{ statusEl.textContent = data.error || '生成失败'; return; }}
      statusEl.textContent = `已生成：${{data.final_report}}；成功应用 ${{data.applied}} 条，失败 ${{data.failed}} 条。`;
    }});
    loadSavedSelection();
    refresh();
  </script>
</body>
</html>
"""


def write_candidate_review_html(output_dir: Path, stem: str, served: bool = False) -> Path:
    """Write the standalone candidate review HTML file.

    Args:
        output_dir: Workflow output directory.
        stem: Transcript stem.
        served: Whether the page is expected to use API-backed apply controls.

    Returns:
        Written HTML path.
    """
    path = output_path(output_dir, stem, ".candidate_review.html")
    path.write_text(build_candidate_review_html(output_dir, stem, served=served), encoding="utf-8")
    return path


class CandidateReviewHandler(BaseHTTPRequestHandler):
    """HTTP handler for candidate review and final report generation."""

    output_dir: Path
    stem: str

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        """Send one HTTP response.

        Args:
            status: HTTP status code.
            body: Encoded response body.
            content_type: Response content type.
        """
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        """Serve the review page or saved state."""
        parsed = urlparse(self.path)
        if parsed.path in {"/", "/review"}:
            self._send(200, build_candidate_review_html(self.output_dir, self.stem, served=True).encode("utf-8"), "text/html; charset=utf-8")
            return
        if parsed.path in {"/three-column", "/three_column"}:
            path = output_path(self.output_dir, self.stem, ".three_column_review.html")
            if path.exists():
                self._send(200, path.read_bytes(), "text/html; charset=utf-8")
            else:
                self._send(404, b"three-column review not found", "text/plain; charset=utf-8")
            return
        if parsed.path == "/api/state":
            accepted, replacements, line_replacements = load_saved_decisions(self.output_dir, self.stem)
            body = json.dumps(
                {
                    "stem": self.stem,
                    "accepted": sorted(accepted),
                    "replacements": replacements,
                    "line_replacements": line_replacements,
                },
                ensure_ascii=False,
            ).encode("utf-8")
            self._send(200, body, "application/json; charset=utf-8")
            return
        self._send(404, b"not found", "text/plain; charset=utf-8")

    def do_POST(self) -> None:
        """Apply selected candidates from JSON or form payload."""
        parsed = urlparse(self.path)
        if parsed.path != "/api/apply":
            self._send(404, b"not found", "text/plain; charset=utf-8")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            if self.headers.get("Content-Type", "").startswith("application/json"):
                payload = json.loads(raw or "{}")
            else:
                form = parse_qs(raw)
                payload = {"accepted": form.get("accepted", [])}
            accepted = {int(item) for item in payload.get("accepted", [])}
            raw_replacements = payload.get("replacements", {})
            replacements = {
                int(key): str(value).strip()
                for key, value in raw_replacements.items()
                if str(value).strip()
            } if isinstance(raw_replacements, dict) else {}
            raw_line_replacements = payload.get("line_replacements", {})
            line_replacements = {
                int(key): str(value).strip()
                for key, value in raw_line_replacements.items()
                if str(value).strip()
            } if isinstance(raw_line_replacements, dict) else {}
            result = apply_and_write_outputs(self.output_dir, self.stem, accepted, replacements, line_replacements)
            self._send(200, json.dumps(result, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
        except Exception as exc:
            self._send(500, json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")


def run_server(output_dir: Path, stem: str, host: str, port: int) -> None:
    """Run the candidate review HTTP server.

    Args:
        output_dir: Workflow output directory.
        stem: Transcript stem.
        host: Bind host.
        port: Bind port.
    """
    CandidateReviewHandler.output_dir = output_dir.resolve()
    CandidateReviewHandler.stem = stem
    server = ThreadingHTTPServer((host, port), CandidateReviewHandler)
    print(f"Candidate review server: http://{host}:{port}/review", flush=True)
    server.serve_forever()


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="Build or serve lexical candidate review UI.")
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_ROOT,
        help="Workflow output root or an explicit per-run output directory.",
    )
    parser.add_argument(
        "--run-name",
        help="Optional run subfolder name when --output-dir points at the output root.",
    )
    parser.add_argument(
        "--flat-output",
        action="store_true",
        help="Treat --output-dir as the exact workflow output directory.",
    )
    parser.add_argument("--stem", default="sample-session-001", help="Transcript stem.")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Host for --serve.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Port for --serve.")
    parser.add_argument("--serve", action="store_true", help="Run a review server that can write final outputs.")
    parser.add_argument("--apply-decisions", help="Apply a candidate_decisions JSON file and exit.")
    parser.add_argument("--write-training", action="store_true", help="Write review training data from saved decisions and exit.")
    return parser.parse_args()


def main() -> int:
    """Run the command-line interface.

    Returns:
        Process exit code.
    """
    args = parse_args()
    output_dir = resolve_output_dir(Path(args.output_dir), args.stem, args.run_name, args.flat_output)
    if args.apply_decisions:
        payload = load_json(Path(args.apply_decisions))
        accepted = {int(item) for item in payload.get("accepted", [])}
        raw_replacements = payload.get("replacements", {})
        replacements = {
            int(key): str(value).strip()
            for key, value in raw_replacements.items()
            if str(value).strip()
        } if isinstance(raw_replacements, dict) else {}
        raw_line_replacements = payload.get("line_replacements", {})
        line_replacements = {
            int(key): str(value).strip()
            for key, value in raw_line_replacements.items()
            if str(value).strip()
        } if isinstance(raw_line_replacements, dict) else {}
        print(json.dumps(apply_and_write_outputs(output_dir, args.stem, accepted, replacements, line_replacements), ensure_ascii=False, indent=2))
        return 0
    if args.write_training:
        print(json.dumps(write_training_outputs_from_saved_decisions(output_dir, args.stem), ensure_ascii=False, indent=2))
        return 0
    html_path = write_candidate_review_html(output_dir, args.stem, served=args.serve)
    print(f"[OK] Candidate review HTML: {html_path}")
    if args.serve:
        run_server(output_dir, args.stem, args.host, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
