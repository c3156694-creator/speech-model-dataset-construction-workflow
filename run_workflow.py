#!/usr/bin/env python3
"""
Run the ASR merge workflow for one audio/transcript pair.

The script can optionally expose a local audio file through localhost.run,
submit it to Volcengine/Doubao ASR, then merge the Doubao transcript into a
Whisper transcript as a plain-text annotation draft.
"""

from __future__ import annotations

import argparse
import audioop
import difflib
import html
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import wave
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import parse_qsl, quote, urlencode, urlparse, urlunparse
from urllib import request as urlrequest

from github_git_storage import (
    GitHubGitConfig,
    delete_remote_branch,
    repo_slug,
    repo_ssh_url,
    upload_audio_files as upload_audio_files_to_github_branch,
)
from github_release_storage import (
    GitHubReleaseConfig,
    delete_asset,
    get_or_create_release,
    release_asset_name,
    upload_asset,
)
from merge_transcripts import (
    LexicalCandidate,
    TOKEN_RE as TRANSCRIPT_TOKEN_RE,
    comparable,
    detokenize,
    find_lexical_candidates,
    merge,
    normalize_doubao_text,
    strip_structural_markers,
    strip_whisper_system_markers,
    tokenize,
    write_text,
)
from r2_storage import R2Config, delete_object, object_key, presigned_get_url, upload_file
from volcengine_asr import format_transcript, infer_audio_format, poll_result, submit_task

try:
    from local_config import VOLCENGINE_API_KEY as LOCAL_VOLCENGINE_API_KEY
except ImportError:
    LOCAL_VOLCENGINE_API_KEY = None

try:
    from local_config import WHISPER_TRANSCRIPT_DIR as LOCAL_WHISPER_TRANSCRIPT_DIR
except ImportError:
    LOCAL_WHISPER_TRANSCRIPT_DIR = None

try:
    import local_config as LOCAL_CONFIG
except ImportError:
    LOCAL_CONFIG = None


URL_RE = re.compile(r"https://[^\s,\])]+")
TUNNEL_HOST_SUFFIXES = ("lhr.life", "localhost.run", "trycloudflare.com")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s+")
LEADING_LINE_PUNCT_RE = re.compile(r"^([,.;:!?，。；：！？]+)\s*")
LEADING_SOURCE_ONLY_RE = re.compile(r"^\s*(right)\b\??", re.IGNORECASE)
INAUDIBLE_QUESTION_RE = re.compile(r"\[[^\]]*question[^\]]*\]", re.IGNORECASE)
AFINFO_DURATION_RE = re.compile(r"estimated duration:\s*([0-9.]+)\s+sec")
DEFAULT_MAX_AUDIO_BYTES = 19_500_000
DEFAULT_CHUNK_DURATION_SECONDS = 3_600.0
DEFAULT_ASR_CONCURRENCY = 2
DEFAULT_CHUNK_RETRIES = 2
DEFAULT_R2_PREFIX = "speech-dataset-workflow"
DEFAULT_R2_PRESIGNED_URL_EXPIRES = 86_400
DEFAULT_GITHUB_RELEASE_TAG = "workflow-audio-temp"
DEFAULT_GITHUB_RELEASE_ASSET_PREFIX = "speech-dataset-workflow"
DEFAULT_GITHUB_GIT_BRANCH_PREFIX = "workflow-audio"
DEFAULT_GITHUB_GIT_ASSET_PREFIX = "speech-dataset-workflow"
DEFAULT_GITHUB_GIT_REPO_NAMES = ("workflow-temp-audio", "audio-temp")
MIN_CHUNK_DURATION_SECONDS = 30.0
DEFAULT_ENCODE_PROBE_SECONDS = 60.0
DEFAULT_CHUNK_SIZE_SAFETY = 0.96
DIRECT_ASR_AUDIO_SUFFIXES = {"mp3", "wav", "ogg", "raw"}
ASR_WAV_SAMPLE_RATE = 16000
WAV_COPY_SECONDS_PER_READ = 30
DEFAULT_SILENCE_SEARCH_WINDOW_SECONDS = 75.0
DEFAULT_SILENCE_MIN_DURATION_SECONDS = 0.35
DEFAULT_SILENCE_RMS_THRESHOLD = 300
SILENCE_ANALYSIS_SAMPLE_RATE = ASR_WAV_SAMPLE_RATE
SILENCE_ANALYSIS_WINDOW_SECONDS = 0.1
REVIEW_MEDIA_SUFFIXES = {
    ".aac",
    ".aif",
    ".aiff",
    ".flac",
    ".m4a",
    ".m4v",
    ".mp3",
    ".mp4",
    ".ogg",
    ".oga",
    ".ogv",
    ".opus",
    ".wav",
    ".webm",
}


def is_tunnel_url(url: str) -> bool:
    host = urlparse(url).hostname or ""
    if host == "api.trycloudflare.com":
        return False
    if host in {"admin.localhost.run", "localhost.run"}:
        return False
    return any(host == suffix or host.endswith(f".{suffix}") for suffix in TUNNEL_HOST_SUFFIXES)


def find_cloudflared() -> str | None:
    """Find the cloudflared binary.

    Returns:
        Executable path from PATH or the user-local install location.
    """
    path = shutil.which("cloudflared")
    if path:
        return path
    user_local = Path.home() / ".local" / "bin" / "cloudflared"
    if user_local.exists() and os.access(user_local, os.X_OK):
        return str(user_local)
    return None


def stream_lines(proc: subprocess.Popen[str], out: queue.Queue[str]) -> None:
    assert proc.stdout is not None
    for line in proc.stdout:
        out.put(line)


def wait_for_tunnel_url(proc: subprocess.Popen[str], timeout: int) -> str:
    lines: queue.Queue[str] = queue.Queue()
    thread = threading.Thread(target=stream_lines, args=(proc, lines), daemon=True)
    thread.start()

    deadline = time.time() + timeout
    seen: list[str] = []
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("localhost.run tunnel exited before returning a URL:\n" + "".join(seen))
        try:
            line = lines.get(timeout=0.5)
        except queue.Empty:
            continue
        seen.append(line)
        for match in URL_RE.finditer(line):
            url = match.group(0).rstrip('/"\'')
            if is_tunnel_url(url):
                return url

    raise TimeoutError("Timed out waiting for localhost.run public URL:\n" + "".join(seen))


def start_public_directory_url(directory: Path, port: int, tunnel_timeout: int) -> tuple[str, list[subprocess.Popen[str]]]:
    """Expose a local directory through localhost.run.

    Args:
        directory: Directory served by Python's local HTTP server.
        port: Local HTTP server port.
        tunnel_timeout: Seconds to wait for localhost.run to print a URL.

    Returns:
        A public base URL and the server/tunnel processes to stop later.
    """
    directory = directory.resolve()
    if not directory.exists():
        raise FileNotFoundError(directory)

    server = subprocess.Popen(
        [sys.executable, "-m", "http.server", str(port)],
        cwd=directory,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
        text=True,
    )

    tunnel = subprocess.Popen(
        [
            "ssh",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "ServerAliveInterval=30",
            "-R",
            f"80:localhost:{port}",
            "nokey@localhost.run",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    try:
        base_url = wait_for_tunnel_url(tunnel, tunnel_timeout)
        return base_url, [server, tunnel]
    except Exception:
        stop_processes([server, tunnel])
        raise


def start_cloudflare_quick_tunnel_url(
    directory: Path,
    port: int,
    tunnel_timeout: int,
) -> tuple[str, list[subprocess.Popen[str]]]:
    """Expose a local directory through a Cloudflare Quick Tunnel.

    Args:
        directory: Directory served by Python's local HTTP server.
        port: Local HTTP server port.
        tunnel_timeout: Seconds to wait for cloudflared to print a URL.

    Returns:
        A public trycloudflare.com base URL and the server/tunnel processes.
    """
    cloudflared = find_cloudflared()
    if cloudflared is None:
        raise RuntimeError(
            "Missing cloudflared. Install it or choose --storage-backend tunnel "
            "to use localhost.run."
        )

    directory = directory.resolve()
    if not directory.exists():
        raise FileNotFoundError(directory)

    server = subprocess.Popen(
        [sys.executable, "-m", "http.server", str(port)],
        cwd=directory,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
        text=True,
    )

    tunnel = subprocess.Popen(
        [
            cloudflared,
            "tunnel",
            "--url",
            f"http://localhost:{port}",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    try:
        base_url = wait_for_tunnel_url(tunnel, tunnel_timeout)
        return base_url, [server, tunnel]
    except Exception:
        stop_processes([server, tunnel])
        raise


def audio_url_from_base(base_url: str, audio_file: Path) -> str:
    """Build a public URL for one file served by start_public_directory_url.

    Args:
        base_url: Public base URL returned by localhost.run.
        audio_file: Audio file inside the served directory.

    Returns:
        URL with the audio filename quoted safely.
    """
    return f"{base_url}/{quote(audio_file.name)}"


def stop_processes(processes: list[subprocess.Popen[str]]) -> None:
    for proc in reversed(processes):
        if proc.poll() is None:
            proc.terminate()
    for proc in reversed(processes):
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def safe_run_dir_name(name: str) -> str:
    """Return a filesystem-safe run folder name while preserving readable text."""
    cleaned = re.sub(r"[\\/:*?\"<>|]+", "_", name).strip().strip(".")
    return cleaned or "untitled_run"


def resolve_output_dir(output_root: Path, stem: str, run_name: str | None, flat_output: bool) -> Path:
    """Resolve the folder that holds one workflow run's artifacts."""
    if flat_output:
        return output_root
    return output_root / safe_run_dir_name(run_name or stem)


def output_paths(output_dir: Path, stem: str) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    return {
        "doubao": output_dir / f"{stem}.doubao.txt",
        "doubao_json": output_dir / f"{stem}.doubao.json",
        "asr_cache": output_dir / f"{stem}.asr_cache",
        "merged": output_dir / f"{stem}.merged_draft.txt",
        "report": output_dir / f"{stem}.merge_report.txt",
        "doubao_structured": output_dir / f"{stem}.doubao.structured.txt",
        "whisper_structured": output_dir / f"{stem}.whisper.structured.txt",
        "merged_structured": output_dir / f"{stem}.merged_draft.structured.txt",
        "review_html": output_dir / f"{stem}.three_column_review.html",
        "lexical_report": output_dir / f"{stem}.lexical_candidates.txt",
        "lexical_json": output_dir / f"{stem}.lexical_candidates.json",
    }


def structured_lines(text: str) -> list[str]:
    lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [part.strip() for part in SENTENCE_SPLIT_RE.split(line) if part.strip()]
        lines.extend(parts or [line])
    return normalize_leading_line_punctuation(lines)


def normalize_leading_line_punctuation(lines: list[str]) -> list[str]:
    """Move leading sentence punctuation to the previous structured line."""
    normalized: list[str] = []
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        match = LEADING_LINE_PUNCT_RE.match(line)
        if match:
            punctuation = match.group(1)
            line = line[match.end() :].lstrip()
            if normalized:
                previous = normalized[-1].rstrip()
                if not previous.endswith(punctuation):
                    previous = f"{previous}{punctuation}"
                normalized[-1] = previous
        if line:
            normalized.append(line)
    return normalized


def normalize_leading_line_punctuation_preserve_empty(lines: list[str]) -> list[str]:
    """Move leading sentence punctuation while preserving aligned empty rows."""
    normalized = list(lines)
    for index, raw_line in enumerate(normalized):
        line = raw_line.strip()
        if not line:
            normalized[index] = ""
            continue
        match = LEADING_LINE_PUNCT_RE.match(line)
        if match:
            punctuation = match.group(1)
            line = line[match.end() :].lstrip()
            previous_index = index - 1
            while previous_index >= 0 and not normalized[previous_index].strip():
                previous_index -= 1
            if previous_index >= 0:
                previous = normalized[previous_index].rstrip()
                if not previous.endswith(punctuation):
                    previous = f"{previous}{punctuation}"
                normalized[previous_index] = previous
        normalized[index] = line
    return normalized


def numbered_text(lines: list[str], preserve_empty: bool = False) -> str:
    lines = (
        normalize_leading_line_punctuation_preserve_empty(lines)
        if preserve_empty
        else normalize_leading_line_punctuation(lines)
    )
    width = max(4, len(str(len(lines))))
    return "\n".join(f"{index:0{width}d}\t{line}" for index, line in enumerate(lines, 1))


def write_numbered_lines(path: Path, lines: list[str], preserve_empty: bool = False) -> list[str]:
    """Write already structured lines with one-based line numbers.

    Args:
        path: Destination text file.
        lines: Structured transcript lines to write.

    Returns:
        The same structured lines for call-site convenience.
    """
    lines = (
        normalize_leading_line_punctuation_preserve_empty(lines)
        if preserve_empty
        else normalize_leading_line_punctuation(lines)
    )
    payload = numbered_text(lines, preserve_empty=preserve_empty)
    path.write_text(payload + ("\n" if payload else ""), encoding="utf-8")
    return lines


def write_structured_text(path: Path, text: str) -> list[str]:
    """Split text into structured lines and write a numbered copy.

    Args:
        path: Destination text file.
        text: Transcript text to structure.

    Returns:
        Structured sentence lines.
    """
    return write_numbered_lines(path, structured_lines(text))

def line_for_token_position(lines: list[str], token_position: int) -> int:
    seen = 0
    for index, line in enumerate(lines, 1):
        line_tokens = tokenize(line)
        next_seen = seen + len(line_tokens)
        if token_position < next_seen or (index == 1 and token_position == 0):
            return index
        seen = next_seen
    return len(lines) if lines else 0


def token_line_numbers(lines: list[str]) -> list[int]:
    """Build a token-index to one-based line-number map.

    Args:
        lines: Structured reference lines.

    Returns:
        One-based line number for each token in the joined line stream.
    """
    line_numbers: list[int] = []
    for index, line in enumerate(lines, 1):
        line_numbers.extend([index] * len(tokenize(line)))
    return line_numbers


def comparable_token_items(tokens: list[str]) -> list[tuple[int, str]]:
    """Return comparable token metadata for alignment.

    Args:
        tokens: Original token stream.

    Returns:
        Pairs of original token index and comparable token text.
    """
    return [(index, value) for index, token in enumerate(tokens) if (value := comparable(token))]


def nearest_anchor_line(anchor_items: list[tuple[int, int]], token_index: int) -> int:
    """Choose the reference line for one unanchored target token.

    Args:
        anchor_items: Sorted pairs of target token index and reference line.
        token_index: Target token index to classify.

    Returns:
        One-based reference line number.
    """
    if not anchor_items:
        return 1
    anchor_positions = [item[0] for item in anchor_items]
    insert_at = bisect_left(anchor_positions, token_index)
    if insert_at == 0:
        return anchor_items[0][1]
    if insert_at >= len(anchor_items):
        return anchor_items[-1][1]
    left_position, left_line = anchor_items[insert_at - 1]
    right_position, right_line = anchor_items[insert_at]
    if left_line == right_line:
        return left_line
    return left_line if token_index - left_position <= right_position - token_index else right_line


def align_text_to_reference_lines(reference_text: str, target_text: str, reference_lines: list[str]) -> list[str]:
    """Project target text onto Whisper/reference line numbers.

    Args:
        reference_text: Full stripped Whisper/reference transcript.
        target_text: Full target transcript, such as Doubao or merged text.
        reference_lines: Structured Whisper/reference lines.

    Returns:
        Target lines with the same length and line numbers as reference_lines.
    """
    if not reference_lines:
        return []
    reference_tokens = tokenize(reference_text)
    target_tokens = tokenize(target_text)
    if not target_tokens:
        return ["" for _ in reference_lines]

    reference_line_numbers = token_line_numbers(reference_lines)
    reference_items = comparable_token_items(reference_tokens)
    target_items = comparable_token_items(target_tokens)
    matcher = difflib.SequenceMatcher(
        None,
        [value for _, value in reference_items],
        [value for _, value in target_items],
        autojunk=False,
    )

    token_to_line: dict[int, int] = {}
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            reference_token_index = reference_items[block.a + offset][0]
            target_token_index = target_items[block.b + offset][0]
            if reference_token_index < len(reference_line_numbers):
                token_to_line[target_token_index] = reference_line_numbers[reference_token_index]

    anchor_items = sorted(token_to_line.items())
    grouped_tokens: list[list[str]] = [[] for _ in reference_lines]
    for token_index, token in enumerate(target_tokens):
        line_number = token_to_line.get(token_index)
        if line_number is None:
            line_number = nearest_anchor_line(anchor_items, token_index)
        line_number = min(max(line_number, 1), len(reference_lines))
        grouped_tokens[line_number - 1].append(token)

    return normalize_leading_line_punctuation_preserve_empty(
        [detokenize(tokens).strip() for tokens in grouped_tokens]
    )


def sorted_decisions(decisions) -> list:
    """Return merge decisions in deterministic transcript order.

    Args:
        decisions: Merge decisions from merge_transcripts.merge.

    Returns:
        Decisions sorted by original token position and operation type.
    """
    priority = {"delete": 0, "replace": 1, "insert": 2}
    return sorted(decisions, key=lambda item: (item.position, priority.get(getattr(item, "operation", "insert"), 9)))


def build_merge_report(decisions, whisper_lines: list[str]) -> str:
    """Build the Chinese merge report with Whisper line numbers.

    Args:
        decisions: Merge decisions returned by merge_transcripts.merge.
        whisper_lines: Structured Whisper transcript lines used as the line
            number coordinate system.

    Returns:
        A Chinese text report using only insert/delete/change wording.
    """
    if not decisions:
        return "共修改0处\n"

    width = max(4, len(str(len(whisper_lines))))
    lines = [f"共修改{len(decisions)}处"]

    for index, decision in enumerate(sorted_decisions(decisions), 1):
        line_number = line_for_token_position(whisper_lines, decision.position)
        operation = getattr(decision, "operation", "insert")
        if operation == "replace":
            original_text = getattr(decision, "original_text", "")
            lines.append(
                f"{index}. {line_number:0{width}d}行：“{original_text}”"
                f"改为“{decision.text}”"
            )
        elif operation == "delete":
            original_text = getattr(decision, "original_text", "")
            lines.append(f"{index}. {line_number:0{width}d}行：删除“{original_text}”")
        else:
            lines.append(f"{index}. {line_number:0{width}d}行：插入“{decision.text}”")

    return "\n".join(lines) + "\n"

def adjusted_token_position(position: int, decisions) -> int:
    """Adjust an original Whisper token position into merged-token space.

    Args:
        position: Token index in the stripped Whisper transcript.
        decisions: Merge decisions applied before or at that position.

    Returns:
        Approximate token index in the merged transcript.
    """
    delta = 0
    for decision in sorted_decisions(decisions):
        if decision.position >= position:
            break
        operation = getattr(decision, "operation", "insert")
        if operation == "replace":
            original_text = getattr(decision, "original_text", "")
            delta += len(tokenize(decision.text)) - len(tokenize(original_text))
        elif operation == "delete":
            original_text = getattr(decision, "original_text", "")
            delta -= len(tokenize(original_text))
        else:
            delta += len(tokenize(decision.text))
    return max(0, position + delta)


def candidate_value(candidate, name: str, default=None):
    """Read one candidate field from a dataclass-like object or dict.

    Args:
        candidate: Candidate object or dictionary.
        name: Field name to read.
        default: Fallback value when the field is absent.

    Returns:
        Field value or default.
    """
    if isinstance(candidate, dict):
        return candidate.get(name, default)
    return getattr(candidate, name, default)


def candidate_token_position(candidate) -> int:
    """Return the original Whisper token offset for a candidate.

    Args:
        candidate: Candidate object or dictionary.

    Returns:
        Zero-based Whisper token position, falling back to the legacy position.
    """
    return int(
        candidate_value(
            candidate,
            "whisper_token_position",
            candidate_value(candidate, "token_position", candidate_value(candidate, "position", 0)),
        )
    )


def find_aligned_lexical_candidates(whisper_lines: list[str], doubao_lines: list[str]):
    """Find lexical candidates row-by-row in the Whisper line coordinate system."""
    candidates = []
    stripped_token_offset = 0
    row_count = max(len(whisper_lines), len(doubao_lines))
    for index in range(1, row_count + 1):
        whisper_line = whisper_lines[index - 1] if index <= len(whisper_lines) else ""
        doubao_line = doubao_lines[index - 1] if index <= len(doubao_lines) else ""
        row_candidates = find_lexical_candidates(whisper_line, doubao_line, whisper_lines=[whisper_line])
        for candidate in row_candidates:
            candidate.position = index
            candidate.whisper_token_position += stripped_token_offset
            candidates.append(candidate)
        stripped_tokens, _ = strip_whisper_system_markers(tokenize(whisper_line))
        stripped_token_offset += len(stripped_tokens)
    return candidates


def find_source_only_candidates(whisper_lines: list[str], merged_lines: list[str], doubao_lines: list[str]):
    """Find substantive Doubao-only spans that should be manually reviewed."""
    candidates = []
    stripped_token_offset = 0
    row_count = max(len(whisper_lines), len(merged_lines), len(doubao_lines))
    for index in range(1, row_count + 1):
        whisper_line = whisper_lines[index - 1] if index <= len(whisper_lines) else ""
        merged_line = merged_lines[index - 1] if index <= len(merged_lines) else ""
        doubao_line = doubao_lines[index - 1] if index <= len(doubao_lines) else ""
        _, omitted_doubao_marks = line_diff_range_marks(merged_line, doubao_line)
        stripped_tokens, _ = strip_whisper_system_markers(tokenize(whisper_line))
        insertion_position = stripped_token_offset + len(stripped_tokens)
        for start, end, _, _ in omitted_doubao_marks:
            if not is_substantive_source_only_fragment(doubao_line, start, end):
                continue
            candidates.append(
                LexicalCandidate(
                    position=index,
                    whisper_token_position=insertion_position,
                    whisper_text="",
                    doubao_text=doubao_line[start:end],
                    judgment="Whisper/Merged 缺失豆包长段内容，建议人工核对是否插入",
                    confidence=0.40,
                    operation="insert_after",
                )
            )
        stripped_token_offset += len(stripped_tokens)
    return candidates


def insertion_position_for_comparable_index(line: str, spans: list[tuple[str, int, int, str]], items: list[tuple[int, str]], index: int) -> int:
    """Return the character position where an inserted comparable span belongs."""
    if index >= len(items):
        return len(line)
    token_index = items[index][0]
    return spans[token_index][1]


def insert_fragment_at(line: str, position: int, fragment: str) -> str:
    """Insert one transcript fragment with normal word spacing."""
    clean_fragment = fragment.strip()
    if not clean_fragment:
        return line
    before = line[:position].rstrip()
    after = line[position:].lstrip()
    if before and after:
        return f"{before} {clean_fragment} {after}"
    if before:
        return f"{before} {clean_fragment}"
    if after:
        return f"{clean_fragment} {after}"
    return clean_fragment


def apply_source_only_insertions(merged_lines: list[str], doubao_lines: list[str]) -> tuple[list[str], list[dict[str, str | int]]]:
    """Insert substantive Doubao-only complete sentence fragments automatically."""
    updated_lines = list(merged_lines)
    inserted: list[dict[str, str | int]] = []
    apply_cross_row_source_only_insertions(updated_lines, doubao_lines, inserted)
    row_count = max(len(updated_lines), len(doubao_lines))
    for index in range(1, row_count + 1):
        merged_line = updated_lines[index - 1] if index <= len(updated_lines) else ""
        doubao_line = doubao_lines[index - 1] if index <= len(doubao_lines) else ""
        if not merged_line or not doubao_line:
            continue
        merged_spans = token_span_items(merged_line)
        doubao_spans = token_span_items(doubao_line)
        merged_items = comparable_span_items(merged_spans)
        doubao_items = comparable_span_items(doubao_spans)
        matcher = difflib.SequenceMatcher(
            None,
            [value for _, value in merged_items],
            [value for _, value in doubao_items],
            autojunk=False,
        )
        line = merged_line
        offset = 0
        for tag, ref_start, _ref_end, target_start, target_end in matcher.get_opcodes():
            if tag != "insert":
                continue
            target_range = char_range_for_comparable_span(doubao_spans, doubao_items, target_start, target_end)
            if target_range is not None:
                target_range = expand_source_only_range(doubao_line, *target_range)
            if target_range is None or not is_substantive_source_only_fragment(doubao_line, *target_range):
                continue
            fragment = doubao_line[target_range[0] : target_range[1]].strip()
            original_line = line
            position = insertion_position_for_comparable_index(merged_line, merged_spans, merged_items, ref_start) + offset
            line = insert_fragment_at(line, position, fragment)
            offset += len(line) - len(original_line)
            inserted.append({"position": index, "text": fragment})
        updated_lines[index - 1] = line
    return updated_lines, inserted


def remove_source_only_insertions_for_candidates(doubao_lines: list[str], insertions: list[dict[str, str | int]]) -> list[str]:
    """Remove auto-inserted Doubao-only text from candidate comparison rows."""
    cleaned = list(doubao_lines)
    for insertion in insertions:
        position = int(insertion.get("position", 0))
        text = str(insertion.get("text", "")).strip()
        if not text or not (1 <= position <= len(cleaned)):
            continue
        line = cleaned[position - 1]
        cleaned[position - 1] = re.sub(rf"\s*{re.escape(text)}\s*", " ", line, count=1).strip()
    return cleaned


def find_special_review_candidates(whisper_lines: list[str], doubao_lines: list[str]):
    """Find special red review marks that also need candidate controls."""
    candidates = []
    stripped_token_offset = 0
    row_count = max(len(whisper_lines), len(doubao_lines))
    for index in range(1, row_count + 1):
        whisper_line = whisper_lines[index - 1] if index <= len(whisper_lines) else ""
        doubao_line = doubao_lines[index - 1] if index <= len(doubao_lines) else ""
        stripped_tokens, _ = strip_whisper_system_markers(tokenize(whisper_line))
        line_start_position = stripped_token_offset
        leading_match = LEADING_SOURCE_ONLY_RE.match(doubao_line)
        if leading_match and not re.match(rf"^\s*{re.escape(leading_match.group(1))}\b", whisper_line, re.IGNORECASE):
            candidates.append(
                LexicalCandidate(
                    position=index,
                    whisper_token_position=line_start_position,
                    whisper_text="",
                    doubao_text=leading_match.group(1),
                    judgment="豆包行首存在 Whisper/Merged 缺失的短片段，建议人工核对是否插入",
                    confidence=0.40,
                    operation="insert_at",
                )
            )
        question_match = INAUDIBLE_QUESTION_RE.search(whisper_line)
        if question_match:
            candidates.append(
                LexicalCandidate(
                    position=index,
                    whisper_token_position=line_start_position,
                    whisper_text=question_match.group(0),
                    doubao_text="",
                    judgment="Whisper 标记问题内容缺失，建议人工填写实际听到的内容",
                    confidence=0.40,
                    operation="insert_at",
                )
            )
        stripped_token_offset += len(stripped_tokens)
    return candidates


def build_lexical_candidate_report(candidates, merged_lines: list[str], decisions) -> str:
    """Build a Chinese report for lexical differences kept out of merged text.

    Args:
        candidates: Lexical candidates returned by find_lexical_candidates.
        merged_lines: Structured merged transcript lines.
        decisions: Merge decisions used to align candidate positions.

    Returns:
        A Chinese review report for manual replacement decisions.
    """
    if not candidates:
        return "共发现0处疑似实词差异\n"

    width = max(4, len(str(len(merged_lines))))
    lines = [f"共发现{len(candidates)}处疑似实词差异"]
    for index, candidate in enumerate(candidates, 1):
        line_number = int(candidate_value(candidate, "position", 0))
        if line_number <= 0:
            merged_position = adjusted_token_position(candidate_token_position(candidate), decisions)
            line_number = line_for_token_position(merged_lines, merged_position)
        confidence = f"{float(candidate_value(candidate, 'confidence', 0.0)):.2f}"
        whisper_text = str(candidate_value(candidate, "whisper_text", ""))
        if candidate_value(candidate, "operation", "replace") in {"insert_after", "insert_at"} and not whisper_text:
            whisper_text = "Whisper/Merged缺失"
        lines.append(
            f"{index}. {line_number:0{width}d}行：Whisper“{whisper_text}”；"
            f"豆包“{candidate_value(candidate, 'doubao_text', '')}”；初步判断：{candidate_value(candidate, 'judgment', '')}（置信度{confidence}）"
        )
    return "\n".join(lines) + "\n"


def mark_ranges(line: str, text: str) -> list[tuple[int, int]]:
    """Find safe inline mark ranges for a text fragment.

    Args:
        line: Source line to search.
        text: Text fragment that should be highlighted.

    Returns:
        Candidate character ranges. Alphanumeric fragments require token-like
        boundaries so single letters do not light up inside ordinary words.
    """
    needle = text.strip()
    if not needle:
        return []
    flags = re.IGNORECASE
    escaped = re.escape(needle)
    if any(char.isalnum() for char in needle):
        pattern = re.compile(rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])", flags)
        matches = [(match.start(), match.end()) for match in pattern.finditer(line)]
        if matches or len(needle) <= 2:
            return matches
    pattern = re.compile(escaped, flags)
    return [(match.start(), match.end()) for match in pattern.finditer(line)]


def line_contains_mark_text(line: str, text: str) -> bool:
    """Check whether a line contains a safely highlightable fragment.

    Args:
        line: Source line to inspect.
        text: Text fragment to find.

    Returns:
        True if mark_ranges finds at least one safe range.
    """
    return bool(mark_ranges(line, text))


def find_text_line(lines: list[str], text: str, preferred_line: int | None = None) -> int | None:
    """Find a one-based line containing text for review highlighting.

    Args:
        lines: Structured sentence lines.
        text: Text fragment to locate.
        preferred_line: Optional one-based line to check first.

    Returns:
        One-based line index, or None when the text is not found.
    """
    if not text.strip():
        return None
    candidates = []
    if preferred_line is not None and 1 <= preferred_line <= len(lines):
        candidates.append(preferred_line)
    candidates.extend(index for index in range(1, len(lines) + 1) if index not in candidates)
    for index in candidates:
        if line_contains_mark_text(lines[index - 1], text):
            return index
    return None


def add_highlight(
    highlights: dict[int, list[tuple[str, str, str]]],
    line_number: int | None,
    text: str,
    css_class: str,
    label: str,
) -> None:
    """Register one text highlight for a structured line.

    Args:
        highlights: Highlight mapping to mutate.
        line_number: One-based target line number.
        text: Text fragment to highlight.
        css_class: CSS class for the mark.
        label: Tooltip label.
    """
    if line_number is None or not text.strip():
        return
    highlights.setdefault(line_number, []).append((text, css_class, label))


def preferred_text_line(lines: list[str], text: str, preferred_line: int | None) -> int | None:
    """Find text only in the preferred aligned row.

    Args:
        lines: Structured transcript lines.
        text: Text fragment to locate.
        preferred_line: One-based candidate row.

    Returns:
        The preferred row number when it contains the text, otherwise None.
    """
    if preferred_line is None or not (1 <= preferred_line <= len(lines)):
        return None
    return preferred_line if line_contains_mark_text(lines[preferred_line - 1], text) else None


def add_range_highlight(
    highlights: dict[int, list[tuple]],
    line_number: int | None,
    start: int,
    end: int,
    css_class: str,
    label: str,
) -> None:
    """Register one exact character-range highlight.

    Args:
        highlights: Highlight mapping to mutate.
        line_number: One-based target line number.
        start: Inclusive character offset.
        end: Exclusive character offset.
        css_class: CSS class for the mark.
        label: Tooltip label.
    """
    if line_number is None or end <= start:
        return
    highlights.setdefault(line_number, []).append((start, end, css_class, label))


def token_span_items(line: str) -> list[tuple[str, int, int, str]]:
    """Return token text, character span, and comparable form for a line.

    Args:
        line: Source line.

    Returns:
        Token metadata tuples.
    """
    return [
        (match.group(0), match.start(), match.end(), comparable(match.group(0)))
        for match in TRANSCRIPT_TOKEN_RE.finditer(line)
    ]


def comparable_span_items(spans: list[tuple[str, int, int, str]]) -> list[tuple[int, str]]:
    """Build comparable-token indexes for one line.

    Args:
        spans: Token span metadata from token_span_items.

    Returns:
        Pairs of token-span index and comparable token text.
    """
    return [(index, comp) for index, (_, _, _, comp) in enumerate(spans) if comp]


def char_range_for_comparable_span(
    spans: list[tuple[str, int, int, str]],
    items: list[tuple[int, str]],
    start: int,
    end: int,
) -> tuple[int, int] | None:
    """Convert a comparable-token span to a character span.

    Args:
        spans: Full token span metadata.
        items: Comparable-token span indexes.
        start: Inclusive comparable-token start.
        end: Exclusive comparable-token end.

    Returns:
        Character range, or None for an empty span.
    """
    if start >= end:
        return None
    first_token = items[start][0]
    last_token = items[end - 1][0]
    return spans[first_token][1], spans[last_token][2]


def line_diff_range_marks(
    reference_line: str,
    target_line: str,
) -> tuple[list[tuple[int, int, str, str]], list[tuple[int, int, str, str]]]:
    """Build exact diff highlights between one Whisper row and one target row.

    Args:
        reference_line: Whisper row text.
        target_line: Merged or Doubao row text.

    Returns:
        Reference-side and target-side range marks. Equal tokens are never
        marked, which prevents common words from being colored accidentally.
    """
    reference_spans = token_span_items(reference_line)
    target_spans = token_span_items(target_line)
    reference_items = comparable_span_items(reference_spans)
    target_items = comparable_span_items(target_spans)
    matcher = difflib.SequenceMatcher(
        None,
        [value for _, value in reference_items],
        [value for _, value in target_items],
        autojunk=False,
    )
    reference_marks: list[tuple[int, int, str, str]] = []
    target_marks: list[tuple[int, int, str, str]] = []
    for tag, ref_start, ref_end, target_start, target_end in matcher.get_opcodes():
        if tag == "equal":
            continue
        ref_range = char_range_for_comparable_span(reference_spans, reference_items, ref_start, ref_end)
        target_range = char_range_for_comparable_span(target_spans, target_items, target_start, target_end)
        if tag == "replace":
            if ref_range is not None:
                reference_marks.append((*ref_range, "mark-replace-from", "改前"))
            if target_range is not None:
                target_marks.append((*target_range, "mark-replace-to", "改后"))
        elif tag == "delete":
            if ref_range is not None:
                reference_marks.append((*ref_range, "mark-delete", "删除"))
        elif tag == "insert" and target_range is not None:
            target_marks.append((*target_range, "mark-add", "新增"))
    return reference_marks, target_marks


def source_line_diff_marks(reference_line: str, doubao_line: str) -> list[tuple[int, int, str, str]]:
    """Build Doubao source highlights only for tokens different from Whisper.

    Args:
        reference_line: Whisper row text.
        doubao_line: Doubao row text aligned to the same Whisper row.

    Returns:
        Doubao-side range marks for non-equal token spans.
    """
    _, target_marks = line_diff_range_marks(reference_line, doubao_line)
    return [(start, end, "mark-source", "豆包差异") for start, end, _, _ in target_marks]


def review_highlights(
    decisions,
    doubao_lines: list[str],
    merged_lines: list[str],
    whisper_lines: list[str],
) -> tuple[dict[int, list[tuple]], dict[int, list[tuple]], dict[int, list[tuple]]]:
    """Build source-based Merged-column highlights from aligned row diffs.

    Args:
        decisions: Merge decisions kept for API compatibility; aligned row
            diffs determine the source colors.
        doubao_lines: Doubao lines aligned to Whisper rows.
        merged_lines: Merged lines aligned to Whisper rows.
        whisper_lines: Structured Whisper lines.

    Returns:
        Highlight mappings for Doubao, merged, and Whisper columns. Only the
        Merged column receives normal source colors; Doubao and Whisper are
        left for red lexical-candidate marks.
    """
    doubao_marks: dict[int, list[tuple]] = {}
    merged_marks: dict[int, list[tuple]] = {}
    whisper_marks: dict[int, list[tuple]] = {}
    row_count = max(len(doubao_lines), len(merged_lines), len(whisper_lines))
    for index in range(1, row_count + 1):
        whisper_line = whisper_lines[index - 1] if index <= len(whisper_lines) else ""
        merged_line = merged_lines[index - 1] if index <= len(merged_lines) else ""
        doubao_line = doubao_lines[index - 1] if index <= len(doubao_lines) else ""
        _, doubao_based_marks = line_diff_range_marks(whisper_line, merged_line)
        _, whisper_based_marks = line_diff_range_marks(doubao_line, merged_line)
        _, omitted_doubao_marks = line_diff_range_marks(merged_line, doubao_line)
        for start, end, _, _ in doubao_based_marks:
            add_range_highlight(merged_marks, index, start, end, "mark-merged-doubao", "基于豆包")
        for start, end, _, _ in whisper_based_marks:
            add_range_highlight(merged_marks, index, start, end, "mark-merged-whisper", "基于Whisper")
        for start, end, _, _ in omitted_doubao_marks:
            if is_substantive_source_only_fragment(doubao_line, start, end):
                add_range_highlight(doubao_marks, index, start, end, "mark-lexical", "豆包未采纳内容")
    return doubao_marks, merged_marks, whisper_marks


def comparable_text(tokens: list[str]) -> list[str]:
    """Return comparable non-punctuation words for candidate range matching."""
    return [value for token in tokens if (value := comparable(token))]


def raw_result_items(raw_results) -> list[dict]:
    """Normalize saved ASR JSON to an ordered list of result wrappers."""
    if raw_results is None:
        return []
    if isinstance(raw_results, list):
        return [item for item in raw_results if isinstance(item, dict)]
    if isinstance(raw_results, dict):
        return [raw_results]
    return []


def result_payload(item: dict) -> dict:
    """Return the Volcengine query response from a raw result wrapper."""
    payload = item.get("result")
    if isinstance(payload, dict) and ("result" in payload or "audio_info" in payload):
        return payload
    return item


def positive_milliseconds(value) -> int | None:
    """Return a non-negative millisecond integer when possible."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and value >= 0:
        return int(value)
    return None


def doubao_word_timeline(raw_results) -> list[tuple[str, float, float]]:
    """Extract comparable Doubao words with absolute start/end seconds."""
    timeline: list[tuple[str, float, float]] = []
    offset_seconds = 0.0
    for item in raw_result_items(raw_results):
        payload = result_payload(item)
        result = payload.get("result", {}) if isinstance(payload, dict) else {}
        utterances = result.get("utterances", []) if isinstance(result, dict) else []
        for utterance in utterances:
            if not isinstance(utterance, dict):
                continue
            utterance_start_ms = positive_milliseconds(utterance.get("start_time"))
            utterance_end_ms = positive_milliseconds(utterance.get("end_time")) or utterance_start_ms
            words = utterance.get("words", [])
            added_word = False
            if isinstance(words, list):
                for word in words:
                    if not isinstance(word, dict):
                        continue
                    value = comparable(str(word.get("text", "")))
                    start_ms = positive_milliseconds(word.get("start_time"))
                    end_ms = positive_milliseconds(word.get("end_time")) or start_ms
                    if not value or start_ms is None:
                        continue
                    timeline.append((value, offset_seconds + start_ms / 1000, offset_seconds + (end_ms or start_ms) / 1000))
                    added_word = True
            if not added_word and utterance_start_ms is not None:
                start = offset_seconds + utterance_start_ms / 1000
                end = offset_seconds + (utterance_end_ms or utterance_start_ms) / 1000
                for value in comparable_text(tokenize(str(utterance.get("text", "")))):
                    timeline.append((value, start, end))
        audio_info = payload.get("audio_info", {}) if isinstance(payload, dict) else {}
        duration_ms = positive_milliseconds(audio_info.get("duration"))
        if duration_ms is None and isinstance(result, dict):
            additions = result.get("additions", {})
            if isinstance(additions, dict):
                try:
                    duration_ms = positive_milliseconds(float(additions.get("duration", -1)))
                except (TypeError, ValueError):
                    duration_ms = None
        if duration_ms is not None:
            offset_seconds += duration_ms / 1000
    return timeline


def find_word_sequence(
    timeline: list[tuple[str, float, float]],
    words: list[str],
    cursor: int,
) -> int | None:
    """Find a line's word sequence in the ASR word timeline."""
    if not words:
        return None
    timeline_words = [word for word, _, _ in timeline]
    search_starts = [cursor, max(0, cursor - 8), 0]
    for search_start in search_starts:
        upper = len(timeline_words) - len(words) + 1
        for index in range(search_start, max(search_start, upper)):
            if timeline_words[index : index + len(words)] == words:
                return index
    prefix = words[: min(len(words), 6)]
    if prefix and prefix != words:
        return find_word_sequence(timeline, prefix, cursor)
    return None


def line_timestamps_from_doubao_raw(doubao_lines: list[str], raw_results) -> dict[int, float]:
    """Map aligned Doubao review rows to approximate audio/video seconds."""
    timeline = doubao_word_timeline(raw_results)
    if not timeline:
        return {}
    timestamps: dict[int, float] = {}
    cursor = 0
    for line_number, line in enumerate(doubao_lines, 1):
        words = comparable_text(tokenize(line))
        match_index = find_word_sequence(timeline, words, cursor)
        if match_index is None:
            continue
        timestamps[line_number] = timeline[match_index][1]
        cursor = max(cursor, match_index + len(words))
    return timestamps


def parse_timestamp_seconds(value: str) -> float | None:
    """Parse common transcript timestamp forms into seconds."""
    text = value.strip().replace(",", ".")
    if not text:
        return None
    seconds_match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*s?", text, re.IGNORECASE)
    if seconds_match:
        return float(seconds_match.group(1))
    parts = text.split(":")
    if len(parts) not in {2, 3}:
        return None
    try:
        numbers = [float(part) for part in parts]
    except ValueError:
        return None
    if len(numbers) == 2:
        minutes, seconds = numbers
        return minutes * 60 + seconds
    hours, minutes, seconds = numbers
    return hours * 3600 + minutes * 60 + seconds


def strip_leading_timestamp(line: str) -> tuple[float | None, str]:
    """Remove a leading timestamp/range from one transcript line."""
    patterns = [
        r"^\s*\[([0-9:.,]+s?)\s*(?:-->|-|–|—|~|to)\s*[0-9:.,]+s?\]\s*(.*)$",
        r"^\s*\(([0-9:.,]+s?)\s*(?:-->|-|–|—|~|to)\s*[0-9:.,]+s?\)\s*(.*)$",
        r"^\s*\[([0-9:.,]+s?)\]\s*(.*)$",
        r"^\s*\(([0-9:.,]+s?)\)\s*(.*)$",
        r"^\s*([0-9:.,]+s?)\s*(?:-->|-|–|—|~|to)\s*[0-9:.,]+s?\s*(.*)$",
    ]
    for pattern in patterns:
        match = re.match(pattern, line, re.IGNORECASE)
        if not match:
            continue
        seconds = parse_timestamp_seconds(match.group(1))
        if seconds is not None:
            return seconds, match.group(2).strip()
    return None, line.strip()


def timestamped_whisper_entries(text: str) -> list[tuple[float, str]]:
    """Parse common timestamped Whisper/SRT/VTT transcript text."""
    entries: list[tuple[float, str]] = []
    pending_time: float | None = None
    pending_text: list[str] = []

    def flush_pending() -> None:
        nonlocal pending_time, pending_text
        if pending_time is not None and pending_text:
            entries.append((pending_time, " ".join(part.strip() for part in pending_text if part.strip())))
        pending_time = None
        pending_text = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.upper() == "WEBVTT" or line.isdigit():
            flush_pending()
            continue
        range_match = re.match(r"^([0-9:.,]+s?)\s*-->\s*([0-9:.,]+s?)(?:\s+.*)?$", line)
        if range_match:
            flush_pending()
            pending_time = parse_timestamp_seconds(range_match.group(1))
            continue
        line_time, clean_line = strip_leading_timestamp(line)
        if line_time is not None:
            flush_pending()
            if clean_line:
                entries.append((line_time, clean_line))
            else:
                pending_time = line_time
            continue
        if pending_time is not None:
            pending_text.append(line)
    flush_pending()
    return entries


def line_timestamps_from_timestamped_text(reference_lines: list[str], timestamped_text: str) -> dict[int, float]:
    """Map structured Whisper rows to timestamps from a timestamped transcript."""
    entries = timestamped_whisper_entries(timestamped_text)
    if not entries:
        return {}
    if len(entries) == len(reference_lines):
        return {index: seconds for index, (seconds, _) in enumerate(entries, 1)}
    timestamps: dict[int, float] = {}
    cursor = 0
    line_words = [comparable_text(tokenize(line)) for line in reference_lines]
    for seconds, entry_text in entries:
        entry_words = comparable_text(tokenize(entry_text))
        if not entry_words:
            continue
        for index in range(cursor, len(line_words)):
            words = line_words[index]
            if not words:
                continue
            overlap = len(set(words) & set(entry_words))
            if words[: min(len(words), len(entry_words), 6)] == entry_words[: min(len(words), len(entry_words), 6)] or overlap >= max(1, min(len(words), len(entry_words), 4)):
                timestamps[index + 1] = seconds
                cursor = index + 1
                break
    return timestamps


def format_review_timestamp(seconds: float) -> str:
    """Format seconds as H:MM:SS or M:SS for compact review display."""
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def media_url_at_time(media_url: str, seconds: float) -> str:
    """Build a best-effort external link to a media URL at a timestamp."""
    parsed = urlparse(media_url)
    whole_seconds = max(0, int(seconds))
    if "{time}" in media_url:
        return media_url.replace("{time}", str(whole_seconds))
    if "{seconds}" in media_url:
        return media_url.replace("{seconds}", str(whole_seconds))
    if "{mmss}" in media_url:
        minutes, secs = divmod(whole_seconds, 60)
        return media_url.replace("{mmss}", f"{minutes:02d}:{secs:02d}")
    host = parsed.hostname or ""
    if "youtube.com" in host or "youtu.be" in host:
        query = dict(parse_qsl(parsed.query, keep_blank_values=True))
        query["t"] = str(whole_seconds)
        return urlunparse(parsed._replace(query=urlencode(query), fragment=""))
    if "bilibili.com" in host or host == "b23.tv" or host.endswith(".b23.tv"):
        query = dict(parse_qsl(parsed.query, keep_blank_values=True))
        query["t"] = str(whole_seconds)
        return urlunparse(parsed._replace(query=urlencode(query), fragment=""))
    return urlunparse(parsed._replace(fragment=f"t={whole_seconds}"))


def is_direct_review_media_url(media_url: str) -> bool:
    """Return whether the browser can probably play the media URL directly."""
    suffix = Path(urlparse(media_url).path).suffix.lower()
    return suffix in REVIEW_MEDIA_SUFFIXES


def is_substantive_source_only_fragment(line: str, start: int, end: int) -> bool:
    """Return whether omitted Doubao text has review-worthy content."""
    if end <= start:
        return False
    prefix = line[:start].rstrip()
    if prefix and prefix[-1] not in ".?!。！？":
        return False
    all_words = comparable_text(tokenize(line[start:end]))
    return len(all_words) >= 1


def is_short_cross_row_source_only_fragment(text: str) -> bool:
    """Return whether adjacent omitted row fragments form a meaningful phrase."""
    all_words = comparable_text(tokenize(text))
    return len(all_words) >= 1


def expand_source_only_range(line: str, start: int, end: int) -> tuple[int, int]:
    """Include adjacent punctuation that belongs to an omitted source fragment."""
    while start > 0 and line[start - 1] in " \t":
        start -= 1
    while end < len(line) and line[end] in ",;:.?!，；：。？！":
        end += 1
    return start, end


def apply_cross_row_source_only_insertions(
    updated_lines: list[str],
    doubao_lines: list[str],
    inserted: list[dict[str, str | int]],
) -> None:
    """Insert short Doubao-only phrases split across adjacent aligned rows."""
    row_count = min(len(updated_lines), len(doubao_lines)) - 1
    for index in range(row_count):
        current_line = updated_lines[index]
        next_line = updated_lines[index + 1]
        current_doubao = doubao_lines[index]
        next_doubao = doubao_lines[index + 1]
        if not current_line or not next_line or not current_doubao or not next_doubao:
            continue

        _, current_marks = line_diff_range_marks(current_line, current_doubao)
        _, next_marks = line_diff_range_marks(next_line, next_doubao)
        if not current_marks or not next_marks:
            continue

        current_start, current_end, _, _ = current_marks[-1]
        next_start, next_end, _, _ = next_marks[0]
        current_start, current_end = expand_source_only_range(current_doubao, current_start, current_end)
        next_start, next_end = expand_source_only_range(next_doubao, next_start, next_end)

        if current_doubao[current_end:].strip():
            continue
        if next_doubao[:next_start].strip():
            continue
        prefix = current_doubao[:current_start].rstrip()
        if prefix and prefix[-1] not in ".?!。！？":
            continue

        first_fragment = current_doubao[current_start:current_end].strip()
        second_fragment = next_doubao[next_start:next_end].strip()
        combined = f"{first_fragment} {second_fragment}".strip()
        if not is_short_cross_row_source_only_fragment(combined):
            continue

        original_current = updated_lines[index]
        original_next = updated_lines[index + 1]
        updated_lines[index] = insert_fragment_at(original_current, len(original_current), first_fragment)
        updated_lines[index + 1] = insert_fragment_at(original_next, 0, second_fragment)
        inserted.append({"position": index + 1, "text": first_fragment})
        inserted.append({"position": index + 2, "text": second_fragment})


def range_matches_candidate(line: str, start: int, end: int, candidate_text: str) -> bool:
    """Check whether one exact diff range corresponds to a candidate fragment."""
    range_words = comparable_text(tokenize(line[start:end]))
    candidate_words = comparable_text(tokenize(candidate_text))
    return bool(range_words and candidate_words) and (
        range_words == candidate_words
        or range_words[: len(candidate_words)] == candidate_words
        or candidate_words[: len(range_words)] == range_words
    )


def candidate_full_span_ranges(line: str, candidate_text: str) -> list[tuple[int, int, str, str]]:
    """Find complete token spans for a candidate phrase in one line."""
    line_items = [(start, end, comp) for _, start, end, comp in token_span_items(line) if comp]
    candidate_words = comparable_text(tokenize(candidate_text))
    if not line_items or not candidate_words:
        return []
    length = len(candidate_words)
    ranges: list[tuple[int, int, str, str]] = []
    for index in range(0, len(line_items) - length + 1):
        if [comp for _, _, comp in line_items[index : index + length]] == candidate_words:
            start = line_items[index][0]
            end = line_items[index + length - 1][1]
            ranges.append((start, end, "mark-lexical", "实词待人工复核"))
    return ranges


def candidate_diff_ranges(
    reference_line: str,
    target_line: str,
    candidate_text: str,
    target_side: str,
    full_span: bool = False,
) -> list[tuple[int, int, str, str]]:
    """Find exact diff ranges for a candidate on the requested side."""
    if full_span:
        line = target_line if target_side == "target" else reference_line
        return candidate_full_span_ranges(line, candidate_text)
    reference_marks, target_marks = line_diff_range_marks(reference_line, target_line)
    marks = target_marks if target_side == "target" else reference_marks
    line = target_line if target_side == "target" else reference_line
    return [
        (start, end, "mark-lexical", "实词待人工复核")
        for start, end, _, _ in marks
        if range_matches_candidate(line, start, end, candidate_text)
    ]


def add_leading_source_only_marks(
    doubao_marks: dict[int, list[tuple]],
    doubao_lines: list[str],
    whisper_lines: list[str],
) -> None:
    """Mark short Doubao-only leading fragments that drifted to the next row."""
    for index, doubao_line in enumerate(doubao_lines, 1):
        match = LEADING_SOURCE_ONLY_RE.match(doubao_line)
        if not match:
            continue
        marker = match.group(1)
        whisper_line = whisper_lines[index - 1] if index <= len(whisper_lines) else ""
        if re.match(rf"^\s*{re.escape(marker)}\b", whisper_line, re.IGNORECASE):
            continue
        add_range_highlight(doubao_marks, index, match.start(1), match.end(1), "mark-lexical", "豆包行首存疑")


def first_comparable_range(line: str) -> tuple[int, int] | None:
    """Return the first comparable token range for a short source line."""
    for _, start, end, comp in token_span_items(line):
        if comp:
            return start, end
    return None


def add_inaudible_question_marks(
    doubao_marks: dict[int, list[tuple]],
    merged_marks: dict[int, list[tuple]],
    whisper_marks: dict[int, list[tuple]],
    doubao_lines: list[str],
    merged_lines: list[str],
    whisper_lines: list[str],
) -> None:
    """Mark rows where Whisper contains an inaudible question marker."""
    for index, whisper_line in enumerate(whisper_lines, 1):
        match = INAUDIBLE_QUESTION_RE.search(whisper_line)
        if not match:
            continue
        add_range_highlight(whisper_marks, index, match.start(), match.end(), "mark-lexical", "问题内容缺失")
        if index <= len(merged_lines) and (span := first_comparable_range(merged_lines[index - 1])) is not None:
            add_range_highlight(merged_marks, index, span[0], span[1], "mark-lexical", "问题内容缺失")
        if index <= len(doubao_lines) and (span := first_comparable_range(doubao_lines[index - 1])) is not None:
            add_range_highlight(doubao_marks, index, span[0], span[1], "mark-lexical", "问题内容缺失")


def add_lexical_candidate_highlights(
    candidates,
    decisions,
    doubao_marks: dict[int, list[tuple[str, str, str]]],
    merged_marks: dict[int, list[tuple[str, str, str]]],
    whisper_marks: dict[int, list[tuple[str, str, str]]],
    doubao_lines: list[str],
    merged_lines: list[str],
    whisper_lines: list[str],
) -> None:
    """Mark lexical candidates that require human review in red.

    Args:
        candidates: Lexical candidates from find_lexical_candidates.
        decisions: Merge decisions used to align merged positions.
        doubao_marks: Doubao highlight mapping to mutate.
        merged_marks: Merged highlight mapping to mutate.
        whisper_marks: Whisper highlight mapping to mutate.
        doubao_lines: Structured Doubao lines.
        merged_lines: Structured merged lines.
        whisper_lines: Structured Whisper lines.
    """
    for candidate in candidates or []:
        whisper_text = str(candidate_value(candidate, "whisper_text", ""))
        doubao_text = str(candidate_value(candidate, "doubao_text", ""))
        full_span = bool(candidate_value(candidate, "highlight_full_span", False))
        token_position = candidate_token_position(candidate)
        whisper_line = int(candidate_value(candidate, "position", 0)) or line_for_token_position(whisper_lines, token_position)
        merged_line = whisper_line
        if 1 <= whisper_line <= len(whisper_lines):
            whisper_reference = whisper_lines[whisper_line - 1]
            doubao_reference = doubao_lines[whisper_line - 1] if whisper_line <= len(doubao_lines) else ""
            for start, end, css_class, label in candidate_diff_ranges(doubao_reference, whisper_reference, whisper_text, "target", full_span):
                add_range_highlight(whisper_marks, whisper_line, start, end, css_class, label)
            merged_reference = merged_lines[merged_line - 1] if merged_line <= len(merged_lines) else ""
            for start, end, css_class, label in candidate_diff_ranges(doubao_reference, merged_reference, whisper_text, "target", full_span):
                add_range_highlight(merged_marks, merged_line, start, end, css_class, label)
            for line_number in (whisper_line, whisper_line + 1):
                if not (1 <= line_number <= len(doubao_lines)):
                    continue
                current_whisper = whisper_lines[line_number - 1] if line_number <= len(whisper_lines) else ""
                current_doubao = doubao_lines[line_number - 1]
                for start, end, css_class, label in candidate_diff_ranges(current_whisper, current_doubao, doubao_text, "target", full_span):
                    add_range_highlight(doubao_marks, line_number, start, end, css_class, label)
    add_leading_source_only_marks(doubao_marks, doubao_lines, whisper_lines)
    add_inaudible_question_marks(doubao_marks, merged_marks, whisper_marks, doubao_lines, merged_lines, whisper_lines)


def mark_css_class(mark: tuple) -> str:
    """Return the CSS class from a text or range mark.

    Args:
        mark: Highlight mark tuple.

    Returns:
        CSS class string.
    """
    return str(mark[2] if len(mark) == 4 and isinstance(mark[0], int) else mark[1])


def mark_sort_length(mark: tuple) -> int:
    """Return mark length for stable priority sorting.

    Args:
        mark: Highlight mark tuple.

    Returns:
        Approximate text length covered by the mark.
    """
    if len(mark) == 4 and isinstance(mark[0], int):
        return int(mark[1]) - int(mark[0])
    return len(str(mark[0]))


def highlighted_line_html(line: str, marks: list[tuple]) -> str:
    """Render one line with non-overlapping inline highlights.

    Args:
        line: Plain line text.
        marks: Text or exact range fragments, CSS classes, and labels.

    Returns:
        HTML string with mark spans.
    """
    ranges: list[tuple[int, int, str, str]] = []
    priority = {
        "mark-lexical": 0,
        "mark-merged-doubao": 1,
        "mark-merged-whisper": 2,
    }
    ordered_marks = sorted(marks, key=lambda item: (priority.get(mark_css_class(item), 9), -mark_sort_length(item)))
    for mark in ordered_marks:
        if len(mark) == 4 and isinstance(mark[0], int):
            candidate_ranges = [(int(mark[0]), int(mark[1]))]
            css_class = str(mark[2])
            label = str(mark[3])
        else:
            text, css_class, label = str(mark[0]), str(mark[1]), str(mark[2])
            candidate_ranges = mark_ranges(line, text)
        for start, end in candidate_ranges:
            if start < 0 or end > len(line) or end <= start:
                continue
            if any(not (end <= old_start or start >= old_end) for old_start, old_end, _, _ in ranges):
                continue
            ranges.append((start, end, css_class, label))
            break
    if not ranges:
        return html.escape(line)
    ranges.sort(key=lambda item: item[0])
    parts: list[str] = []
    cursor = 0
    for start, end, css_class, label in ranges:
        parts.append(html.escape(line[cursor:start]))
        parts.append(f'<mark class="{css_class}" title="{html.escape(label)}">{html.escape(line[start:end])}</mark>')
        cursor = end
    parts.append(html.escape(line[cursor:]))
    return "".join(parts)


def numbered_html(lines: list[str], highlights: dict[int, list[tuple[str, str, str]]] | None = None) -> str:
    """Render numbered structured lines for review HTML.

    Args:
        lines: Structured sentence lines.
        highlights: Optional one-based line highlight mapping.

    Returns:
        HTML rows.
    """
    width = max(4, len(str(len(lines))))
    rows = []
    highlights = highlights or {}
    for index, line in enumerate(lines, 1):
        line_marks = highlights.get(index, [])
        row_class = "line has-change" if line_marks else "line"
        rows.append(
            f'<div class="{row_class}"><span class="line-number">{index:0{width}d}</span>'
            f'<span class="line-text">{highlighted_line_html(line, line_marks)}</span></div>'
        )
    return "\n".join(rows)



def review_cell_html(
    line_number: int,
    width: int,
    line: str,
    marks: list[tuple[str, str, str]],
    column_class: str,
    timestamp: float | None = None,
    media_url: str | None = None,
) -> str:
    """Render one aligned three-column review cell.

    Args:
        line_number: One-based Whisper line number.
        width: Zero-padding width for line numbers.
        line: Cell transcript text.
        marks: Inline marks for this cell.
        column_class: CSS class identifying the transcript source.
        timestamp: Optional media timestamp in seconds.
        media_url: Optional audio/video URL for external timestamp links.

    Returns:
        HTML for one row/cell intersection.
    """
    state_class = " has-change" if marks else ""
    if timestamp is None:
        line_number_html = f'<span class="line-number">{line_number:0{width}d}</span>'
        cell_attrs = ""
    else:
        label = format_review_timestamp(timestamp)
        attrs = f'class="line-number time-jump" data-time="{timestamp:.3f}" title="跳转到 {html.escape(label)}"'
        cell_attrs = f' data-time="{timestamp:.3f}" title="跳转到 {html.escape(label)}"'
        if media_url:
            href = html.escape(media_url_at_time(media_url, timestamp), quote=True)
            attrs += f' data-href="{href}"'
            cell_attrs += f' data-href="{href}"'
        line_number_html = f'<button type="button" {attrs}>{line_number:0{width}d}<span>{html.escape(label)}</span></button>'
    return (
        f'<div class="line-cell {column_class}{state_class}"{cell_attrs}>'
        f'{line_number_html}'
        f'<span class="line-text">{highlighted_line_html(line, marks)}</span></div>'
    )


def aligned_review_grid_html(
    doubao_lines: list[str],
    merged_lines: list[str],
    whisper_lines: list[str],
    doubao_marks: dict[int, list[tuple[str, str, str]]],
    merged_marks: dict[int, list[tuple[str, str, str]]],
    whisper_marks: dict[int, list[tuple[str, str, str]]],
    line_timestamps: dict[int, float] | None = None,
    media_url: str | None = None,
) -> str:
    """Render the three-column review in Whisper-line aligned rows.

    Args:
        doubao_lines: Doubao lines projected onto Whisper line numbers.
        merged_lines: Merged lines projected onto Whisper line numbers.
        whisper_lines: Whisper reference lines.
        doubao_marks: Doubao highlight mapping.
        merged_marks: Merged highlight mapping.
        whisper_marks: Whisper highlight mapping.
        line_timestamps: Optional line-number to seconds mapping.
        media_url: Optional audio/video URL for external timestamp links.

    Returns:
        HTML cells in row-major order.
    """
    row_count = max(len(doubao_lines), len(merged_lines), len(whisper_lines))
    width = max(4, len(str(row_count)))
    rows = [
        '<div class="column-header">Doubao</div>',
        '<div class="column-header">Merged</div>',
        '<div class="column-header">Whisper</div>',
    ]
    line_timestamps = line_timestamps or {}
    for index in range(1, row_count + 1):
        timestamp = line_timestamps.get(index)
        rows.append(review_cell_html(index, width, doubao_lines[index - 1] if index <= len(doubao_lines) else "", doubao_marks.get(index, []), "doubao-cell", timestamp, media_url))
        rows.append(review_cell_html(index, width, merged_lines[index - 1] if index <= len(merged_lines) else "", merged_marks.get(index, []), "merged-cell", timestamp, media_url))
        rows.append(review_cell_html(index, width, whisper_lines[index - 1] if index <= len(whisper_lines) else "", whisper_marks.get(index, []), "whisper-cell", timestamp, media_url))
    return "\n".join(rows)


def build_three_column_review(
    title: str,
    doubao_lines: list[str],
    merged_lines: list[str],
    whisper_lines: list[str],
    decisions=None,
    candidates=None,
    media_url: str | None = None,
    line_timestamps: dict[int, float] | None = None,
) -> str:
    """Build a three-column HTML review with inline change marks.

    Args:
        title: Review page title.
        doubao_lines: Structured Doubao sentences.
        merged_lines: Structured merged sentences.
        whisper_lines: Structured Whisper sentences.
        decisions: Merge decisions used to highlight changed text.
        candidates: Lexical candidates that still need human review.
        media_url: Optional audio/video URL used for playback review.
        line_timestamps: Optional line-number to seconds mapping.

    Returns:
        HTML review page.
    """
    decisions = decisions or []
    doubao_marks, merged_marks, whisper_marks = review_highlights(decisions, doubao_lines, merged_lines, whisper_lines)
    add_lexical_candidate_highlights(
        candidates or [],
        decisions,
        doubao_marks,
        merged_marks,
        whisper_marks,
        doubao_lines,
        merged_lines,
        whisper_lines,
    )
    line_timestamps = line_timestamps or {}
    playable_media = bool(media_url and is_direct_review_media_url(media_url))
    media_src = html.escape(media_url or "", quote=True)
    media_tag = "video" if playable_media and Path(urlparse(media_url or "").path).suffix.lower() in {".m4v", ".mp4", ".ogv", ".webm"} else "audio"
    media_panel = ""
    if media_url:
        if playable_media:
            media_panel = f"""<section class="media-panel">
    <{media_tag} id="reviewMedia" controls preload="metadata" src="{media_src}"></{media_tag}>
    <a id="externalMediaLink" href="{media_src}" target="_blank" rel="noopener">打开媒体</a>
    <span id="currentJump">选择带时间的行号开始复核</span>
  </section>"""
        else:
            media_panel = f"""<section class="media-panel">
    <a id="externalMediaLink" href="{media_src}" target="_blank" rel="noopener">打开媒体</a>
    <span id="currentJump">选择带时间的行号打开对应位置</span>
  </section>"""
    timestamp_notice = "" if line_timestamps else '<p class="notice">未找到可用行级时间戳；三栏内容仍可用于文本复核。</p>'
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)} review</title>
  <style>
    :root {{
      color-scheme: light;
      font-family: Arial, Helvetica, sans-serif;
      line-height: 1.45;
      color: #202124;
      background: #f6f7f9;
    }}
    body {{
      margin: 0;
      padding: 18px;
    }}
    h1 {{
      margin: 0 0 14px;
      font-size: 18px;
      font-weight: 700;
    }}
    .media-panel {{
      position: sticky;
      top: 0;
      z-index: 3;
      display: flex;
      align-items: center;
      gap: 10px;
      margin: 0 0 12px;
      padding: 8px 10px;
      border: 1px solid #d7dbe2;
      border-radius: 6px;
      background: #fff;
    }}
    .media-panel audio {{
      width: min(560px, 48vw);
      height: 34px;
    }}
    .media-panel video {{
      width: min(360px, 44vw);
      max-height: 180px;
      background: #111827;
    }}
    .media-panel a {{
      color: #1f5fbf;
      font-size: 13px;
      text-decoration: none;
      white-space: nowrap;
    }}
    .media-panel span {{
      color: #4b5563;
      font-size: 13px;
    }}
    .notice {{
      margin: 0 0 12px;
      color: #6b7280;
      font-size: 13px;
    }}
    .review-grid {{
      display: grid;
      grid-template-columns: repeat(3, minmax(280px, 1fr));
      align-items: stretch;
      overflow: auto;
      background: #fff;
      border: 1px solid #d7dbe2;
      border-radius: 6px;
    }}
    .column-header {{
      position: sticky;
      top: 0;
      z-index: 1;
      padding: 10px 12px;
      border-bottom: 1px solid #d7dbe2;
      background: #eef2f7;
      font-size: 14px;
      font-weight: 700;
    }}
    .column-header:not(:nth-child(3n)) {{
      border-right: 1px solid #d7dbe2;
    }}
    .line-cell {{
      display: grid;
      grid-template-columns: 44px minmax(0, 1fr);
      gap: 8px;
      min-width: 0;
      padding: 5px 12px;
      border-bottom: 1px solid #eef0f3;
      background: #fff;
      break-inside: avoid;
    }}
    .line-cell:not(:nth-child(3n + 3)) {{
      border-right: 1px solid #eef0f3;
    }}
    .line-cell[data-time] {{
      cursor: pointer;
    }}
    .line-cell[data-time]:hover {{
      background: #f8fbff;
    }}
    .has-change {{
      background: #fffdf2;
    }}
    .line-number {{
      color: #6b7280;
      font-family: Menlo, Consolas, monospace;
      font-size: 12px;
      user-select: all;
    }}
    .time-jump {{
      display: grid;
      grid-template-rows: 14px 13px;
      align-content: start;
      justify-items: start;
      gap: 1px;
      width: 44px;
      padding: 0;
      border: 0;
      background: transparent;
      color: #1f5fbf;
      cursor: pointer;
      font-family: Menlo, Consolas, monospace;
      font-size: 12px;
      line-height: 1.1;
      text-align: left;
    }}
    .time-jump span {{
      color: #6b7280;
      font-size: 10px;
    }}
    .time-jump:hover span,
    .time-jump:focus-visible span {{
      color: #1f5fbf;
      text-decoration: underline;
    }}
    .line-text {{
      white-space: pre-wrap;
      overflow-wrap: anywhere;
      font-size: 13px;
    }}
    mark {{
      padding: 1px 2px;
      border-radius: 3px;
    }}
    .mark-merged-doubao {{
      background: #dbeafe;
      box-shadow: inset 0 -1px 0 #3b82f6;
    }}
    .mark-merged-whisper {{
      background: #fff3bf;
      box-shadow: inset 0 -1px 0 #d99a00;
    }}
    .mark-lexical {{
      color: #8a1010;
      background: #ffd6d6;
      box-shadow: inset 0 -1px 0 #b42318;
    }}
  </style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  {media_panel}
  {timestamp_notice}
  <main class="review-grid">
    {aligned_review_grid_html(doubao_lines, merged_lines, whisper_lines, doubao_marks, merged_marks, whisper_marks, line_timestamps, media_url)}
  </main>
  <script>
    const media = document.getElementById('reviewMedia');
    const externalLink = document.getElementById('externalMediaLink');
    const currentJump = document.getElementById('currentJump');
    function activateJump(button) {{
      const seconds = Number(button.dataset.time || 0);
      const label = button.querySelector('span')?.textContent || `${{Math.floor(seconds)}}s`;
      document.querySelectorAll('.time-jump.active').forEach((item) => item.classList.remove('active'));
      button.classList.add('active');
      if (externalLink && button.dataset.href) {{
        externalLink.href = button.dataset.href;
      }}
      if (currentJump) {{
        currentJump.textContent = `当前行 ${{button.firstChild.textContent}} · ${{label}}`;
      }}
      if (media) {{
        media.currentTime = Math.max(0, seconds);
        media.play().catch(() => {{}});
      }} else if (button.dataset.href) {{
        window.open(button.dataset.href, '_blank', 'noopener');
      }}
    }}
    document.querySelectorAll('.time-jump').forEach((button) => {{
      button.addEventListener('click', (event) => {{
        event.stopPropagation();
        activateJump(button);
      }});
    }});
    document.querySelectorAll('.line-cell[data-time]').forEach((cell) => {{
      cell.addEventListener('click', () => activateJump(cell));
    }});
  </script>
</body>
</html>
"""

def local_config_path(name: str) -> Path | None:
    if LOCAL_CONFIG is None:
        return None
    value = getattr(LOCAL_CONFIG, name, None)
    if not value:
        return None
    return Path(value).expanduser()


def first_existing_path(candidates: list[Path]) -> Path | None:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def default_input_paths(run_name: str | None = None) -> tuple[Path | None, Path | None]:
    explicit_audio = (
        local_config_path("AUDIO_FILE")
        or local_config_path("LOCAL_AUDIO_FILE")
        or local_config_path("WORKFLOW_AUDIO_FILE")
    )
    explicit_whisper = (
        local_config_path("WHISPER_TRANSCRIPT")
        or local_config_path("WHISPER_TRANSCRIPT_FILE")
        or local_config_path("WHISPER_FILE")
    )
    config_run_name = None
    if LOCAL_CONFIG is not None:
        config_run_name = (
            getattr(LOCAL_CONFIG, "RUN_NAME", None)
            or getattr(LOCAL_CONFIG, "PROJECT_NAME", None)
            or getattr(LOCAL_CONFIG, "SHOKZ_RUN_NAME", None)
        )
    lookup_name = run_name or config_run_name

    if explicit_audio or explicit_whisper:
        return explicit_audio, explicit_whisper

    if not LOCAL_WHISPER_TRANSCRIPT_DIR:
        return None, None

    base_dir = Path(LOCAL_WHISPER_TRANSCRIPT_DIR)
    whisper_candidates: list[Path] = []
    if lookup_name:
        whisper_candidates.extend(
            [
                base_dir / f"{lookup_name}.whisper.txt",
                base_dir / f"{lookup_name}.whisper.structured.txt",
                base_dir / lookup_name / "whisper.txt",
                base_dir / lookup_name / f"{lookup_name}.whisper.txt",
                base_dir / lookup_name / f"{lookup_name}.whisper.structured.txt",
            ]
        )
    whisper_candidates.append(base_dir / "whisper.txt")

    audio_files = sorted(
        path
        for pattern in ("*.mp3", "*.wav", "*.m4a")
        for path in base_dir.glob(pattern)
    )
    audio = None
    if lookup_name:
        audio = first_existing_path(
            [
                base_dir / f"{lookup_name}.mp3",
                base_dir / f"{lookup_name}.wav",
                base_dir / f"{lookup_name}.m4a",
                base_dir / lookup_name / f"{lookup_name}.mp3",
                base_dir / lookup_name / f"{lookup_name}.wav",
                base_dir / lookup_name / f"{lookup_name}.m4a",
            ]
        )
    if audio is None and len(audio_files) == 1:
        audio = audio_files[0]

    return audio, first_existing_path(whisper_candidates)


def default_whisper_timestamp_path(
    audio_file: Path | None,
    whisper_file: Path | None,
    run_name: str | None = None,
) -> Path | None:
    """Find an optional timestamped Whisper transcript near the inputs."""
    explicit = (
        local_config_path("WHISPER_TIMESTAMPS")
        or local_config_path("WHISPER_TIMESTAMP_FILE")
        or local_config_path("WHISPER_TIMESTAMPS_FILE")
    )
    if explicit:
        return explicit

    stems = []
    for value in (run_name, audio_file.stem if audio_file else None, whisper_file.stem if whisper_file else None):
        if value and value not in stems:
            stems.append(value)

    directories = []
    for value in (whisper_file.parent if whisper_file else None, audio_file.parent if audio_file else None):
        if value and value not in directories:
            directories.append(value)
    if LOCAL_WHISPER_TRANSCRIPT_DIR:
        base_dir = Path(LOCAL_WHISPER_TRANSCRIPT_DIR)
        if base_dir not in directories:
            directories.append(base_dir)

    candidates: list[Path] = []
    for directory in directories:
        candidates.extend(
            [
                directory / "whisper_timestamps.txt",
                directory / "whisper.timestamps.txt",
                directory / "whisper.timestamped.txt",
            ]
        )
        for stem in stems:
            candidates.extend(
                [
                    directory / f"{stem}.whisper_timestamps.txt",
                    directory / f"{stem}.whisper.timestamps.txt",
                    directory / f"{stem}.whisper.timestamped.txt",
                ]
            )
    return first_existing_path(candidates)


def audio_duration_seconds(audio_file: Path) -> float:
    """Read audio duration with macOS afinfo.

    Args:
        audio_file: Local audio file to probe.

    Returns:
        Audio duration in seconds.
    """
    afinfo = shutil.which("afinfo")
    if afinfo is None:
        raise RuntimeError("Missing afinfo. This workflow needs macOS afinfo to split oversized audio.")

    result = subprocess.run(
        [afinfo, str(audio_file)],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    match = AFINFO_DURATION_RE.search(result.stdout)
    if not match:
        raise RuntimeError(f"Could not read audio duration from afinfo output for {audio_file}.")
    return float(match.group(1))


def convert_audio_for_silence_analysis(audio_file: Path, output_dir: Path) -> Path:
    """Convert source audio to ASR-ready mono PCM WAV.

    Args:
        audio_file: Original local audio file.
        output_dir: Temporary directory for the converted WAV.

    Returns:
        Path to the generated 16 kHz, mono, 16-bit WAV file.
    """
    wav_path = output_dir / f"{audio_file.stem}.asr_source.wav"
    afconvert = shutil.which("afconvert")
    afconvert_error = None
    if afconvert is not None:
        try:
            subprocess.run(
                [
                    afconvert,
                    str(audio_file),
                    str(wav_path),
                    "-f",
                    "WAVE",
                    "-d",
                    f"LEI16@{ASR_WAV_SAMPLE_RATE}",
                    "-c",
                    "1",
                ],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            return wav_path
        except subprocess.CalledProcessError as exc:
            afconvert_error = exc.stderr.strip() or str(exc)

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        detail = f" afconvert failed: {afconvert_error}" if afconvert_error else ""
        raise RuntimeError(f"Missing ffmpeg fallback for WAV conversion.{detail}")

    try:
        subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(audio_file),
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(ASR_WAV_SAMPLE_RATE),
                "-sample_fmt",
                "s16",
                str(wav_path),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        ffmpeg_error = exc.stderr.strip() or str(exc)
        detail = f" afconvert failed: {afconvert_error}" if afconvert_error else ""
        raise RuntimeError(f"Could not convert {audio_file} to ASR WAV.{detail} ffmpeg failed: {ffmpeg_error}") from exc
    return wav_path


def wav_duration_seconds(wav_path: Path) -> float:
    """Read the duration of a PCM WAV file.

    Args:
        wav_path: WAV file to inspect.

    Returns:
        Duration in seconds.
    """
    with wave.open(str(wav_path), "rb") as wav_file:
        frame_rate = wav_file.getframerate()
        if frame_rate <= 0:
            raise RuntimeError(f"Invalid WAV frame rate for {wav_path}.")
        return wav_file.getnframes() / frame_rate


def wav_payload_bytes_per_second(wav_path: Path) -> int:
    """Calculate PCM payload bytes per second for a WAV file.

    Args:
        wav_path: WAV file to inspect.

    Returns:
        Number of PCM bytes per second.
    """
    with wave.open(str(wav_path), "rb") as wav_file:
        bytes_per_second = wav_file.getframerate() * wav_file.getsampwidth() * wav_file.getnchannels()
    if bytes_per_second <= 0:
        raise RuntimeError(f"Invalid WAV byte rate for {wav_path}.")
    return bytes_per_second


def validate_asr_wav(wav_path: Path) -> None:
    """Validate the WAV format expected by the Doubao request metadata.

    Args:
        wav_path: WAV file to validate.
    """
    with wave.open(str(wav_path), "rb") as wav_file:
        frame_rate = wav_file.getframerate()
        sample_width = wav_file.getsampwidth()
        channels = wav_file.getnchannels()
    if frame_rate != ASR_WAV_SAMPLE_RATE or sample_width != 2 or channels != 1:
        raise RuntimeError(
            f"ASR WAV must be 16 kHz mono 16-bit PCM, got "
            f"rate={frame_rate}, sample_width={sample_width}, channels={channels} for {wav_path}."
        )


def find_silence_points_in_wav(
    wav_path: Path,
    min_silence_duration: float = DEFAULT_SILENCE_MIN_DURATION_SECONDS,
    rms_threshold: int = DEFAULT_SILENCE_RMS_THRESHOLD,
) -> list[float]:
    """Find likely silence centers in a mono PCM WAV file.

    Args:
        wav_path: ASR-ready WAV file to scan.
        min_silence_duration: Minimum silence run length in seconds.
        rms_threshold: Maximum PCM RMS value treated as silence.

    Returns:
        Sorted silence-center timestamps in seconds.
    """
    if min_silence_duration <= 0:
        return []

    silence_points: list[float] = []
    with wave.open(str(wav_path), "rb") as wav_file:
        frame_rate = wav_file.getframerate()
        sample_width = wav_file.getsampwidth()
        frames_per_window = max(1, int(frame_rate * SILENCE_ANALYSIS_WINDOW_SECONDS))
        min_windows = max(1, int(min_silence_duration / SILENCE_ANALYSIS_WINDOW_SECONDS))
        window_index = 0
        silence_start: int | None = None

        while True:
            frames = wav_file.readframes(frames_per_window)
            if not frames:
                break
            rms = audioop.rms(frames, sample_width)
            if rms <= rms_threshold:
                if silence_start is None:
                    silence_start = window_index
            elif silence_start is not None:
                if window_index - silence_start >= min_windows:
                    center_window = (silence_start + window_index) / 2
                    silence_points.append(center_window * SILENCE_ANALYSIS_WINDOW_SECONDS)
                silence_start = None
            window_index += 1

        if silence_start is not None and window_index - silence_start >= min_windows:
            center_window = (silence_start + window_index) / 2
            silence_points.append(center_window * SILENCE_ANALYSIS_WINDOW_SECONDS)

    return silence_points


def write_wav_chunk(source_wav: Path, destination: Path, start: float, duration: float) -> None:
    """Write one time range from an ASR WAV into a standalone WAV chunk.

    Args:
        source_wav: ASR-ready source WAV file.
        destination: Destination chunk path.
        start: Start offset in seconds.
        duration: Chunk duration in seconds.
    """
    validate_asr_wav(source_wav)
    with wave.open(str(source_wav), "rb") as source:
        frame_rate = source.getframerate()
        start_frame = max(0, int(round(start * frame_rate)))
        end_frame = min(source.getnframes(), int(round((start + duration) * frame_rate)))
        if end_frame <= start_frame:
            raise RuntimeError(f"Invalid WAV chunk boundary: start={start}, duration={duration}.")

        source.setpos(start_frame)
        frames_remaining = end_frame - start_frame
        frames_per_read = max(1, int(frame_rate * WAV_COPY_SECONDS_PER_READ))
        with wave.open(str(destination), "wb") as chunk:
            chunk.setnchannels(source.getnchannels())
            chunk.setsampwidth(source.getsampwidth())
            chunk.setframerate(frame_rate)
            while frames_remaining > 0:
                frames_to_read = min(frames_remaining, frames_per_read)
                frames = source.readframes(frames_to_read)
                if not frames:
                    break
                chunk.writeframes(frames)
                frames_remaining -= frames_to_read

def choose_silence_cut(
    start: float,
    target_end: float,
    total_duration: float,
    silence_points: list[float],
    search_window: float = DEFAULT_SILENCE_SEARCH_WINDOW_SECONDS,
    min_chunk_duration: float = MIN_CHUNK_DURATION_SECONDS,
) -> float:
    """Choose a cut point near the target, preferring silence.

    Args:
        start: Current chunk start time in seconds.
        target_end: Desired chunk end time in seconds.
        total_duration: Total audio duration in seconds.
        silence_points: Candidate silence timestamps in seconds.
        search_window: Seconds before/after target_end to search.
        min_chunk_duration: Minimum allowed chunk duration.

    Returns:
        Selected chunk end time in seconds.
    """
    if target_end >= total_duration:
        return total_duration

    lower = max(start + min_chunk_duration, target_end - search_window)
    upper = min(total_duration, target_end + search_window)
    candidates = [point for point in silence_points if lower <= point <= upper]
    if candidates:
        return min(candidates, key=lambda point: abs(point - target_end))
    return target_end


def planned_chunk_ranges(
    total_duration: float,
    target_duration: float,
    silence_points: list[float],
    search_window: float = DEFAULT_SILENCE_SEARCH_WINDOW_SECONDS,
    min_chunk_duration: float = MIN_CHUNK_DURATION_SECONDS,
) -> list[tuple[float, float]]:
    """Plan chunk time ranges, moving boundaries to nearby silence.

    Args:
        total_duration: Total audio duration in seconds.
        target_duration: Desired chunk duration in seconds.
        silence_points: Candidate silence timestamps in seconds.
        search_window: Seconds around each target boundary to search.
        min_chunk_duration: Minimum allowed chunk duration.

    Returns:
        Ordered ``(start, end)`` ranges in seconds.
    """
    ranges: list[tuple[float, float]] = []
    start = 0.0
    while start < total_duration:
        remaining = total_duration - start
        if remaining <= target_duration:
            end = total_duration
        else:
            target_end = start + target_duration
            adaptive_window = min(search_window, max(15.0, target_duration * 0.08))
            end = choose_silence_cut(
                start,
                target_end,
                total_duration,
                silence_points,
                adaptive_window,
                min_chunk_duration,
            )
        if end <= start:
            raise RuntimeError(f"Invalid chunk boundary while splitting audio: start={start}, end={end}")
        ranges.append((start, end))
        start = end
    return ranges


def split_audio_for_asr(
    audio_file: Path,
    output_dir: Path,
    max_audio_bytes: int,
    chunk_duration: float,
    silence_search_window: float = DEFAULT_SILENCE_SEARCH_WINDOW_SECONDS,
    silence_min_duration: float = DEFAULT_SILENCE_MIN_DURATION_SECONDS,
    silence_rms_threshold: int = DEFAULT_SILENCE_RMS_THRESHOLD,
) -> list[Path]:
    """Split oversized audio into near-limit chunks, preferably on silence.

    Args:
        audio_file: Original local audio file.
        output_dir: Temporary directory for generated chunks.
        max_audio_bytes: Maximum allowed bytes for one ASR request.
        chunk_duration: Maximum target duration for one chunk in seconds.
        silence_search_window: Seconds around target split points to search for silence.
        silence_min_duration: Minimum silence run length in seconds.
        silence_rms_threshold: Maximum PCM RMS value treated as silence.

    Returns:
        Original audio path when it already fits, otherwise generated chunk
        paths in chronological order.
    """
    audio_file = audio_file.resolve()
    source_suffix = audio_file.suffix.lower().lstrip(".")
    fits_without_splitting = max_audio_bytes <= 0 or audio_file.stat().st_size <= max_audio_bytes
    if fits_without_splitting and source_suffix in {"mp3", "ogg", "raw"}:
        return [audio_file]
    if fits_without_splitting and source_suffix == "wav":
        try:
            validate_asr_wav(audio_file)
            return [audio_file]
        except (RuntimeError, wave.Error):
            pass

    if chunk_duration < MIN_CHUNK_DURATION_SECONDS:
        raise RuntimeError(f"--chunk-duration must be at least {MIN_CHUNK_DURATION_SECONDS:.0f} seconds.")

    output_dir.mkdir(parents=True, exist_ok=True)
    asr_wav = convert_audio_for_silence_analysis(audio_file, output_dir)
    validate_asr_wav(asr_wav)
    total_duration = wav_duration_seconds(asr_wav)
    if total_duration <= 0:
        raise RuntimeError(f"Audio duration must be positive for {audio_file}.")

    if max_audio_bytes <= 0 or asr_wav.stat().st_size <= max_audio_bytes:
        print(f"[OK] Converted audio to Doubao-supported WAV: {asr_wav.name}")
        return [asr_wav]

    wav_bytes_per_second = wav_payload_bytes_per_second(asr_wav)
    byte_limited_duration = max_audio_bytes * DEFAULT_CHUNK_SIZE_SAFETY / wav_bytes_per_second
    effective_duration = min(chunk_duration, total_duration, byte_limited_duration)
    effective_duration = max(MIN_CHUNK_DURATION_SECONDS, effective_duration)
    silence_points = find_silence_points_in_wav(
        asr_wav,
        min_silence_duration=silence_min_duration,
        rms_threshold=silence_rms_threshold,
    )
    print(
        f"[OK] Split target duration {effective_duration:.1f}s from "
        f"{wav_bytes_per_second:.1f} WAV bytes/s; found {len(silence_points)} silence point(s)"
    )

    last_chunks: list[Path] = []
    while effective_duration >= MIN_CHUNK_DURATION_SECONDS:
        for old_chunk in output_dir.glob(f"{audio_file.stem}.part*.wav"):
            old_chunk.unlink()

        chunks: list[Path] = []
        ranges = planned_chunk_ranges(
            total_duration,
            effective_duration,
            silence_points,
            search_window=silence_search_window,
            min_chunk_duration=MIN_CHUNK_DURATION_SECONDS,
        )
        for index, (start, end) in enumerate(ranges, 1):
            chunk = output_dir / f"{audio_file.stem}.part{index:04d}.wav"
            write_wav_chunk(asr_wav, chunk, start, end - start)
            chunks.append(chunk)

        last_chunks = chunks
        oversized = [chunk for chunk in chunks if chunk.stat().st_size > max_audio_bytes]
        if not oversized:
            sizes = [chunk.stat().st_size for chunk in chunks]
            print(
                f"[OK] Audio split into {len(chunks)} chunk(s), "
                f"max chunk size {max(sizes)} bytes, avg chunk size {sum(sizes) // len(sizes)} bytes"
            )
            return chunks

        largest = max(chunk.stat().st_size for chunk in oversized)
        print(
            f"[WARN] Largest chunk {largest} bytes exceeds {max_audio_bytes}; "
            "reducing target duration and retrying."
        )
        effective_duration *= 0.9

    largest = max(chunk.stat().st_size for chunk in last_chunks) if last_chunks else 0
    raise RuntimeError(
        f"Could not split {audio_file} below {max_audio_bytes} bytes per chunk. "
        f"Largest chunk was {largest} bytes."
    )

def asr_cache_path(cache_dir: Path, index: int, audio_file: Path) -> Path:
    """Build a stable per-chunk ASR cache path.

    Args:
        cache_dir: Directory where chunk query results are cached.
        index: Zero-based chunk index.
        audio_file: Local chunk file path.

    Returns:
        JSON cache path for the chunk.
    """
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", audio_file.name).strip("_") or "audio"
    size = audio_file.stat().st_size if audio_file.exists() else 0
    return cache_dir / f"{index + 1:04d}-{safe_name}-{size}b.json"


def asr_pending_path(cache_dir: Path, index: int, audio_file: Path) -> Path:
    """Build a path for one submitted-but-not-finished ASR task."""
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", audio_file.name).strip("_") or "audio"
    size = audio_file.stat().st_size if audio_file.exists() else 0
    return cache_dir / f"{index + 1:04d}-{safe_name}-{size}b.pending.json"


def load_asr_cache(cache_dir: Path | None, index: int, audio_file: Path) -> dict | None:
    """Load a cached ASR result for one chunk if it exists.

    Args:
        cache_dir: Optional cache directory.
        index: Zero-based chunk index.
        audio_file: Local chunk file path.

    Returns:
        Cached API result, or None when no valid cache is present.
    """
    if cache_dir is None:
        return None
    path = asr_cache_path(cache_dir, index, audio_file)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid ASR cache JSON: {path}") from exc
    result = payload.get("result")
    if not isinstance(result, dict):
        raise RuntimeError(f"ASR cache missing result object: {path}")
    return result


def load_asr_pending(cache_dir: Path | None, index: int, audio_file: Path) -> dict | None:
    """Load a pending ASR task so a later run can continue polling it."""
    if cache_dir is None:
        return None
    path = asr_pending_path(cache_dir, index, audio_file)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid pending ASR JSON: {path}") from exc
    if not isinstance(payload.get("task_id"), str):
        raise RuntimeError(f"Pending ASR cache missing task_id: {path}")
    return payload


def write_asr_pending(
    cache_dir: Path | None,
    index: int,
    audio_file: Path,
    audio_url: str,
    audio_format: str,
    task_id: str,
    log_id: str,
) -> None:
    """Persist a submitted task before polling so it can be resumed."""
    if cache_dir is None:
        return
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = asr_pending_path(cache_dir, index, audio_file)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    payload = {
        "source_file": audio_file.name,
        "audio_url": audio_url,
        "audio_format": audio_format,
        "task_id": task_id,
        "log_id": log_id,
        "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def clear_asr_pending(cache_dir: Path | None, index: int, audio_file: Path) -> None:
    """Remove a pending ASR task once it is complete or terminally failed."""
    if cache_dir is None:
        return
    asr_pending_path(cache_dir, index, audio_file).unlink(missing_ok=True)


def write_asr_cache(cache_dir: Path | None, index: int, audio_file: Path, result: dict) -> None:
    """Persist one chunk ASR result for later resume.

    Args:
        cache_dir: Optional cache directory.
        index: Zero-based chunk index.
        audio_file: Local chunk file path.
        result: Full Volcengine query API result.
    """
    if cache_dir is None:
        return
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = asr_cache_path(cache_dir, index, audio_file)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    payload = {
        "source_file": audio_file.name,
        "result": result,
    }
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)
    clear_asr_pending(cache_dir, index, audio_file)


def transcribe_audio_urls(
    api_key: str,
    audio_items: list[tuple[Path, str]],
    language: str,
    max_attempts: int,
    interval: int,
    concurrency: int,
    chunk_retries: int,
    cache_dir: Path | None = None,
    allow_partial: bool = False,
) -> tuple[str, list[dict]]:
    """Submit one or more public audio URLs to Doubao ASR.

    Args:
        api_key: Volcengine API key.
        audio_items: Pairs of local file paths and public URLs.
        language: ASR language code.
        max_attempts: Maximum polling attempts per file.
        interval: Seconds between polling attempts.
        concurrency: Maximum concurrent ASR tasks.
        chunk_retries: Retries for one failed chunk after the first attempt.
        cache_dir: Optional directory for per-chunk ASR result checkpoints.

    Returns:
        Combined formatted transcript text and raw API result payloads.
    """
    total = len(audio_items)
    if total == 0:
        return "", []
    if concurrency < 1:
        raise RuntimeError("--asr-concurrency must be at least 1.")
    if chunk_retries < 0:
        raise RuntimeError("--chunk-retries cannot be negative.")

    worker_count = min(concurrency, total)
    transcripts = [""] * total
    raw_results: list[dict | None] = [None] * total
    print(f"[OK] ASR concurrency: {worker_count}")

    def transcribe_one(index: int, audio_file: Path, audio_url: str) -> tuple[int, str, dict]:
        """Submit and poll one audio URL.

        Args:
            index: Zero-based audio chunk index.
            audio_file: Local audio chunk path used for metadata.
            audio_url: Public URL that Doubao can download.

        Returns:
            Ordered index, formatted transcript text, and raw result metadata.
        """
        audio_format = infer_audio_format(audio_url)
        label = f"chunk {index + 1}/{total}"
        cached_result = load_asr_cache(cache_dir, index, audio_file)
        if cached_result is not None:
            print(f"[OK] Using cached ASR result for {label}: {audio_file.name}")
            return (
                index,
                format_transcript(cached_result),
                {
                    "source_file": audio_file.name,
                    "audio_url": audio_url,
                    "audio_format": audio_format,
                    "result": cached_result,
                },
            )

        result = None
        last_error: Exception | None = None
        for attempt in range(1, chunk_retries + 2):
            pending_task = load_asr_pending(cache_dir, index, audio_file)
            if pending_task is not None:
                task_id = str(pending_task["task_id"])
                log_id = str(pending_task.get("log_id", ""))
                print(f"[OK] Resuming pending ASR task for {label}: {audio_file.name} task_id={task_id}")
            elif attempt == 1:
                print(f"[OK] Submitting audio {label}: {audio_file.name}")
            else:
                print(f"[WARN] Retrying audio {label} ({attempt}/{chunk_retries + 1}): {audio_file.name}")
            try:
                if pending_task is None:
                    task = submit_task(api_key, audio_url, language, audio_format)
                    task_id = getattr(task, "task_id", str(task))
                    log_id = getattr(task, "log_id", "")
                    write_asr_pending(cache_dir, index, audio_file, audio_url, audio_format, task_id, log_id)
                result = poll_result(api_key, task_id, max_attempts, interval, progress_label=label, log_id=log_id)
                break
            except TimeoutError as exc:
                last_error = exc
                if attempt > chunk_retries:
                    if allow_partial:
                        print(f"[WARN] {label} timed out; pending task was kept for a later resume: {exc}")
                        return (
                            index,
                            "",
                            {
                                "source_file": audio_file.name,
                                "audio_url": audio_url,
                                "audio_format": audio_format,
                                "task_id": task_id,
                                "log_id": log_id,
                                "error": str(exc),
                            },
                        )
                    raise RuntimeError(
                        f"{label} timed out after {attempt} ASR attempt(s); pending task was kept: {exc}"
                    ) from exc
            except (RuntimeError, TimeoutError) as exc:
                last_error = exc
                clear_asr_pending(cache_dir, index, audio_file)
                if attempt > chunk_retries:
                    if allow_partial:
                        print(f"[WARN] {label} failed after {attempt} ASR attempt(s); leaving this chunk empty: {exc}")
                        return (
                            index,
                            "",
                            {
                                "source_file": audio_file.name,
                                "audio_url": audio_url,
                                "audio_format": audio_format,
                                "error": str(exc),
                            },
                        )
                    raise RuntimeError(f"{label} failed after {attempt} ASR attempt(s): {exc}") from exc

        if result is None:
            raise RuntimeError(f"{label} failed without a result: {last_error}")

        write_asr_cache(cache_dir, index, audio_file, result)
        return (
            index,
            format_transcript(result),
            {
                "source_file": audio_file.name,
                "audio_url": audio_url,
                "audio_format": audio_format,
                "result": result,
            },
        )

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = [
            executor.submit(transcribe_one, index, audio_file, audio_url)
            for index, (audio_file, audio_url) in enumerate(audio_items)
        ]
        for future in as_completed(futures):
            index, transcript, raw_result = future.result()
            transcripts[index] = transcript
            raw_results[index] = raw_result

    return "\n\n".join(transcripts), [result for result in raw_results if result is not None]


def transcribe_audio_files(
    api_key: str,
    audio_files: list[Path],
    base_url: str,
    language: str,
    max_attempts: int,
    interval: int,
    concurrency: int,
    chunk_retries: int,
    cache_dir: Path | None = None,
    allow_partial: bool = False,
) -> tuple[str, list[dict]]:
    """Submit one or more tunnel-served audio files to Doubao ASR.

    Args:
        api_key: Volcengine API key.
        audio_files: Local files served through the same public base URL.
        base_url: Public base URL for the served directory.
        language: ASR language code.
        max_attempts: Maximum polling attempts per file.
        interval: Seconds between polling attempts.
        concurrency: Maximum concurrent ASR tasks.
        chunk_retries: Retries for one failed chunk after the first attempt.
        cache_dir: Optional directory for per-chunk ASR result checkpoints.

    Returns:
        Combined formatted transcript text and raw API result payloads.
    """
    audio_items = [(audio_file, audio_url_from_base(base_url, audio_file)) for audio_file in audio_files]
    return transcribe_audio_urls(
        api_key,
        audio_items,
        language,
        max_attempts,
        interval,
        concurrency,
        chunk_retries,
        cache_dir=cache_dir,
        allow_partial=allow_partial,
    )


def transcribe_audio_files_with_fresh_tunnels(
    api_key: str,
    audio_files: list[Path],
    language: str,
    max_attempts: int,
    interval: int,
    chunk_retries: int,
    port: int,
    tunnel_timeout: int,
    cache_dir: Path | None = None,
    use_cloudflare: bool = False,
    allow_partial: bool = False,
) -> tuple[str, list[dict]]:
    """Transcribe chunks with a new public tunnel for each chunk.

    Long ASR jobs can outlive free tunnel URLs. Refreshing the tunnel per chunk
    keeps each audio URL fresh until Doubao finishes downloading it.
    """
    transcripts: list[str | None] = [None] * len(audio_files)
    raw_results: list[dict | None] = [None] * len(audio_files)
    for index, audio_file in enumerate(audio_files, 1):
        cache_index = index - 1
        has_cached_or_pending = (
            load_asr_cache(cache_dir, cache_index, audio_file) is not None
            or load_asr_pending(cache_dir, cache_index, audio_file) is not None
            or load_asr_cache(cache_dir, 0, audio_file) is not None
            or load_asr_pending(cache_dir, 0, audio_file) is not None
        )
        if has_cached_or_pending:
            try:
                transcript, raw = transcribe_audio_urls(
                    api_key,
                    [(audio_file, cached_audio_url(audio_file))],
                    language,
                    max_attempts,
                    interval,
                    concurrency=1,
                    chunk_retries=0,
                    cache_dir=cache_dir,
                    allow_partial=allow_partial,
                )
                transcripts[cache_index] = transcript
                raw_results[cache_index] = raw[0]
                continue
            except RuntimeError as exc:
                print(
                    f"[WARN] Cached/pending ASR resume failed for chunk {index}/{len(audio_files)}; "
                    f"retrying with a fresh tunnel: {exc}"
                )

        last_error: Exception | None = None
        for attempt in range(1, chunk_retries + 2):
            processes: list[subprocess.Popen[str]] = []
            try:
                if use_cloudflare:
                    base_url, processes = start_cloudflare_quick_tunnel_url(audio_file.parent, port, tunnel_timeout)
                    print(f"[OK] Fresh Cloudflare tunnel ready for chunk {index}/{len(audio_files)}: {base_url}")
                else:
                    base_url, processes = start_public_directory_url(audio_file.parent, port, tunnel_timeout)
                    print(f"[OK] Fresh public tunnel ready for chunk {index}/{len(audio_files)}: {base_url}")
                transcript, raw = transcribe_audio_urls(
                    api_key,
                    [(audio_file, audio_url_from_base(base_url, audio_file))],
                    language,
                    max_attempts,
                    interval,
                    concurrency=1,
                    chunk_retries=0,
                    cache_dir=cache_dir,
                    allow_partial=allow_partial,
                )
                transcripts[index - 1] = transcript
                raw_results[index - 1] = raw[0]
                break
            except RuntimeError as exc:
                last_error = exc
                if attempt > chunk_retries:
                    raise
                print(
                    f"[WARN] Retrying chunk {index}/{len(audio_files)} with a fresh tunnel "
                    f"({attempt + 1}/{chunk_retries + 1}): {audio_file.name}"
                )
            finally:
                stop_processes(processes)
        if transcripts[index - 1] is None:
            raise RuntimeError(f"chunk {index}/{len(audio_files)} failed without a transcript: {last_error}")
    return "\n".join(part for part in transcripts if part), [item for item in raw_results if item is not None]


def config_value(name: str, cli_value: str | None = None) -> str | None:
    """Read configuration from CLI, environment, or local_config.py.

    Args:
        name: Configuration variable name.
        cli_value: Optional value passed on the command line.

    Returns:
        The first non-empty configured value.
    """
    if cli_value:
        return cli_value
    env_value = os.environ.get(name)
    if env_value:
        return env_value
    if LOCAL_CONFIG is None:
        return None
    value = getattr(LOCAL_CONFIG, name, None)
    return str(value) if value else None


def r2_config_from_args(args: argparse.Namespace) -> R2Config | None:
    """Build R2 configuration from command-line and local settings.

    Args:
        args: Parsed workflow arguments.

    Returns:
        R2Config when all required values are present, otherwise None.
    """
    account_id = config_value("R2_ACCOUNT_ID", args.r2_account_id)
    access_key_id = config_value("R2_ACCESS_KEY_ID", args.r2_access_key_id)
    secret_access_key = config_value("R2_SECRET_ACCESS_KEY", args.r2_secret_access_key)
    bucket = config_value("R2_BUCKET", args.r2_bucket)
    if not all([account_id, access_key_id, secret_access_key, bucket]):
        return None
    return R2Config(
        account_id=account_id or "",
        access_key_id=access_key_id or "",
        secret_access_key=secret_access_key or "",
        bucket=bucket or "",
        prefix=args.r2_prefix,
        presigned_url_expires=args.r2_presigned_url_expires,
    )


def github_release_config_from_args(args: argparse.Namespace) -> GitHubReleaseConfig | None:
    """Build GitHub release configuration from command-line and local settings.

    Args:
        args: Parsed workflow arguments.

    Returns:
        GitHubReleaseConfig when all required values are present, otherwise None.
    """
    repo = config_value("GITHUB_REPO", args.github_repo)
    token = config_value("GITHUB_TOKEN", args.github_token)
    tag = config_value("GITHUB_RELEASE_TAG", args.github_release_tag) or DEFAULT_GITHUB_RELEASE_TAG
    asset_prefix = (
        config_value("GITHUB_RELEASE_ASSET_PREFIX", args.github_release_asset_prefix)
        or DEFAULT_GITHUB_RELEASE_ASSET_PREFIX
    )
    if not all([repo, token]):
        return None
    return GitHubReleaseConfig(
        repo=repo or "",
        token=token or "",
        tag=tag,
        asset_prefix=asset_prefix,
    )


def detect_github_ssh_user() -> str | None:
    """Return the GitHub username for the local SSH key, if available."""
    if shutil.which("ssh") is None:
        return None
    try:
        result = subprocess.run(
            ["ssh", "-T", "git@github.com"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    match = re.search(r"Hi ([^!]+)!", result.stdout)
    return match.group(1) if match else None


def github_repo_is_ssh_readable(repo: str) -> bool:
    """Check whether the local SSH key can read one GitHub repo."""
    if shutil.which("git") is None:
        return False
    try:
        result = subprocess.run(
            ["git", "ls-remote", repo_ssh_url(repo)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def github_repo_public_status(repo: str) -> bool | None:
    """Return whether a GitHub repo is public, or None when it cannot be checked."""
    try:
        slug = repo_slug(repo)
        with urlrequest.urlopen(f"https://api.github.com/repos/{quote(slug, safe='/')}", timeout=15) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        print(f"[WARN] Could not confirm GitHub repo visibility for {repo}: {exc}", file=sys.stderr)
        return None
    if not isinstance(payload, dict):
        return None
    private = payload.get("private")
    return not private if isinstance(private, bool) else None


def discover_github_git_repo() -> str | None:
    """Find a public GitHub repo suitable for temporary raw audio URLs."""
    user = detect_github_ssh_user()
    if not user:
        return None
    for repo_name in DEFAULT_GITHUB_GIT_REPO_NAMES:
        repo = f"{user}/{repo_name}"
        if github_repo_public_status(repo) is not True:
            continue
        if github_repo_is_ssh_readable(repo):
            print(f"[OK] Using discovered public GitHub audio repo: {repo}")
            return repo
    return None


def github_git_config_from_args(args: argparse.Namespace) -> GitHubGitConfig | None:
    """Build GitHub git storage configuration from command-line and local settings.

    Args:
        args: Parsed workflow arguments.

    Returns:
        GitHubGitConfig when a repo is configured, otherwise None.
    """
    repo = (
        config_value("GITHUB_GIT_REPO", args.github_git_repo)
        or config_value("GITHUB_REPO", args.github_repo)
        or discover_github_git_repo()
    )
    branch_prefix = (
        config_value("GITHUB_GIT_BRANCH_PREFIX", args.github_git_branch_prefix)
        or DEFAULT_GITHUB_GIT_BRANCH_PREFIX
    )
    asset_prefix = (
        config_value("GITHUB_GIT_ASSET_PREFIX", args.github_git_asset_prefix)
        or DEFAULT_GITHUB_GIT_ASSET_PREFIX
    )
    if not repo:
        return None
    public_status = github_repo_public_status(repo)
    if public_status is False:
        raise RuntimeError(f"GitHub git audio repository must be public so Doubao can download raw URLs: {repo}")
    return GitHubGitConfig(
        repo=repo,
        branch_prefix=branch_prefix,
        asset_prefix=asset_prefix,
    )


def select_storage_backend(
    requested_backend: str,
    r2_config: R2Config | None,
    github_release_config: GitHubReleaseConfig | None = None,
    cloudflared_path: str | None = None,
    github_git_config: GitHubGitConfig | None = None,
) -> str:
    """Select the audio URL storage backend.

    Args:
        requested_backend: User-requested backend.
        r2_config: R2 configuration if available.
        github_release_config: GitHub release configuration if available.
        cloudflared_path: Path to cloudflared when installed.
        github_git_config: GitHub git storage configuration if available.

    Returns:
        Effective backend name.
    """
    github_git_aliases = {"github-git", "github-ssh", "git"}
    normalized_backend = "github-release" if requested_backend == "release" else requested_backend
    if requested_backend in github_git_aliases:
        normalized_backend = "github-git"
    if requested_backend == "auto":
        if r2_config is not None:
            return "r2"
        if github_release_config is not None:
            return "github-release"
        if github_git_config is not None:
            return "github-git"
        if cloudflared_path:
            return "cloudflare-tunnel"
        return "tunnel"
    if normalized_backend == "r2" and r2_config is None:
        raise RuntimeError(
            "Missing R2 configuration. Provide R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, "
            "R2_SECRET_ACCESS_KEY, and R2_BUCKET via local_config.py, environment, or CLI."
        )
    if normalized_backend == "github-release" and github_release_config is None:
        raise RuntimeError(
            "Missing GitHub Release configuration. Provide GITHUB_REPO and GITHUB_TOKEN "
            "via local_config.py, environment, or CLI. The repository must be public "
            "so Doubao can download release assets without authentication."
        )
    if normalized_backend == "github-git" and github_git_config is None:
        raise RuntimeError(
            "Missing GitHub git configuration. Provide GITHUB_REPO or GITHUB_GIT_REPO "
            "via local_config.py, environment, or CLI. The repository must be public "
            "and the target machine must have SSH push access."
        )
    if normalized_backend == "cloudflare-tunnel" and not cloudflared_path:
        raise RuntimeError(
            "Missing cloudflared. Install it or choose --storage-backend tunnel "
            "to use localhost.run."
        )
    return normalized_backend


def upload_audio_files_to_r2(config: R2Config, audio_files: list[Path]) -> tuple[list[tuple[Path, str]], list[str]]:
    """Upload audio chunks to R2 and return temporary download URLs.

    Args:
        config: R2 configuration.
        audio_files: Local audio chunks.

    Returns:
        Public URL items for ASR and uploaded object keys for cleanup.
    """
    run_id = time.strftime("%Y%m%d%H%M%S")
    audio_items: list[tuple[Path, str]] = []
    uploaded_keys: list[str] = []
    total = len(audio_files)
    for index, audio_file in enumerate(audio_files, 1):
        key = object_key(config.prefix, run_id, audio_file)
        print(f"[OK] Uploading audio chunk {index}/{total} to R2: {audio_file.name}")
        upload_file(config, audio_file, key)
        uploaded_keys.append(key)
        audio_items.append((audio_file, presigned_get_url(config, key)))
    return audio_items, uploaded_keys


def cleanup_r2_objects(config: R2Config, uploaded_keys: list[str]) -> None:
    """Delete temporary R2 audio objects.

    Args:
        config: R2 configuration.
        uploaded_keys: Object keys to delete.
    """
    for key in uploaded_keys:
        try:
            delete_object(config, key)
        except RuntimeError as exc:
            print(f"[WARN] Failed to delete R2 object {key}: {exc}", file=sys.stderr)


def upload_audio_files_to_github_release(
    config: GitHubReleaseConfig,
    audio_files: list[Path],
) -> tuple[list[tuple[Path, str]], list[int]]:
    """Upload audio chunks to a GitHub release and return public URLs.

    Args:
        config: GitHub release configuration.
        audio_files: Local audio chunks.

    Returns:
        Public URL items for ASR and uploaded asset ids for cleanup.
    """
    release = get_or_create_release(config)
    run_id = f"{time.strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:8]}"
    audio_items: list[tuple[Path, str]] = []
    uploaded_asset_ids: list[int] = []
    total = len(audio_files)
    for index, audio_file in enumerate(audio_files, 1):
        asset_name = release_asset_name(config.asset_prefix, run_id, audio_file)
        print(f"[OK] Uploading audio chunk {index}/{total} to GitHub Release: {audio_file.name}")
        asset = upload_asset(config, release, audio_file, asset_name)
        asset_id = asset.get("id")
        download_url = asset.get("browser_download_url")
        if not isinstance(asset_id, int) or not isinstance(download_url, str):
            raise RuntimeError(f"GitHub asset upload response was incomplete for {audio_file.name}.")
        uploaded_asset_ids.append(asset_id)
        audio_items.append((audio_file, download_url))
    return audio_items, uploaded_asset_ids


def cached_audio_url(audio_file: Path) -> str:
    """Build a harmless URL-shaped value for cache-only ASR items."""
    return f"https://cached.local/{quote(audio_file.name)}"


def audio_items_with_cached_placeholders(
    audio_files: list[Path],
    uploaded_items: list[tuple[Path, str]],
    cache_dir: Path | None,
) -> list[tuple[Path, str]]:
    """Use real URLs only for chunks that are missing ASR cache entries."""
    uploaded_by_path = {path.resolve(): url for path, url in uploaded_items}
    audio_items: list[tuple[Path, str]] = []
    for index, audio_file in enumerate(audio_files):
        if load_asr_cache(cache_dir, index, audio_file) is not None or load_asr_pending(cache_dir, index, audio_file):
            audio_items.append((audio_file, cached_audio_url(audio_file)))
            continue
        url = uploaded_by_path.get(audio_file.resolve())
        if url is None:
            raise RuntimeError(f"Missing uploaded URL for uncached audio chunk: {audio_file}")
        audio_items.append((audio_file, url))
    return audio_items


def cleanup_github_release_assets(config: GitHubReleaseConfig, uploaded_asset_ids: list[int]) -> None:
    """Delete temporary GitHub release assets.

    Args:
        config: GitHub release configuration.
        uploaded_asset_ids: Release asset ids to delete.
    """
    for asset_id in uploaded_asset_ids:
        try:
            delete_asset(config, asset_id)
        except RuntimeError as exc:
            print(f"[WARN] Failed to delete GitHub release asset {asset_id}: {exc}", file=sys.stderr)


def cleanup_github_git_branch(config: GitHubGitConfig, branch: str, work_dir: Path) -> None:
    """Delete a temporary GitHub git branch.

    Args:
        config: GitHub git storage configuration.
        branch: Remote branch name to delete.
        work_dir: Temporary directory used for git cleanup.
    """
    try:
        delete_remote_branch(config, branch, work_dir)
    except RuntimeError as exc:
        print(f"[WARN] Failed to delete GitHub temporary branch {branch}: {exc}", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Doubao ASR and merge with a Whisper transcript.")
    parser.add_argument("--audio-file", help="Local audio file path.")
    parser.add_argument("--whisper", help="Whisper transcript text path.")
    parser.add_argument(
        "--output-dir",
        default="runs",
        help="Root directory for generated files. By default each run gets its own subfolder.",
    )
    parser.add_argument(
        "--run-name",
        help="Optional name for this run's output subfolder. Defaults to the audio filename stem.",
    )
    parser.add_argument(
        "--flat-output",
        action="store_true",
        help="Write generated files directly into --output-dir, matching the older layout.",
    )
    parser.add_argument("--api-key", help="Volcengine API key. Prefer VOLCENGINE_API_KEY env var.")
    parser.add_argument("--audio-url", help="Already-public audio URL. If omitted, localhost.run is used.")
    parser.add_argument("--language", default="en-US", help="ASR language code.")
    parser.add_argument(
        "--storage-backend",
        choices=("auto", "r2", "github-release", "release", "github-git", "github-ssh", "git", "cloudflare-tunnel", "tunnel"),
        default="auto",
        help="How to expose local audio chunks when --audio-url is omitted.",
    )
    parser.add_argument("--port", type=int, default=8765, help="Local HTTP server port.")
    parser.add_argument("--tunnel-timeout", type=int, default=60, help="Seconds to wait for localhost.run URL.")
    parser.add_argument("--max-attempts", type=int, default=60, help="Doubao query attempts.")
    parser.add_argument("--interval", type=int, default=15, help="Seconds between Doubao queries.")
    parser.add_argument(
        "--asr-concurrency",
        type=int,
        default=DEFAULT_ASR_CONCURRENCY,
        help="Maximum concurrent ASR chunk submissions.",
    )
    parser.add_argument(
        "--chunk-retries",
        type=int,
        default=DEFAULT_CHUNK_RETRIES,
        help="Retries for one failed ASR chunk after the first attempt.",
    )
    parser.add_argument(
        "--max-audio-bytes",
        type=int,
        default=DEFAULT_MAX_AUDIO_BYTES,
        help="Maximum bytes for one ASR request before automatic chunking.",
    )
    parser.add_argument(
        "--chunk-duration",
        type=float,
        default=DEFAULT_CHUNK_DURATION_SECONDS,
        help="Maximum target chunk duration in seconds when automatic chunking is needed.",
    )
    parser.add_argument(
        "--silence-search-window",
        type=float,
        default=DEFAULT_SILENCE_SEARCH_WINDOW_SECONDS,
        help="Seconds around each target split point to search for silence.",
    )
    parser.add_argument(
        "--silence-min-duration",
        type=float,
        default=DEFAULT_SILENCE_MIN_DURATION_SECONDS,
        help="Minimum silence duration in seconds for preferred split points.",
    )
    parser.add_argument(
        "--silence-rms-threshold",
        type=int,
        default=DEFAULT_SILENCE_RMS_THRESHOLD,
        help="Maximum PCM RMS value treated as silence while splitting.",
    )
    parser.add_argument("--r2-account-id", help="Cloudflare account id for R2.")
    parser.add_argument("--r2-access-key-id", help="R2 S3 API access key id.")
    parser.add_argument("--r2-secret-access-key", help="R2 S3 API secret access key.")
    parser.add_argument("--r2-bucket", help="R2 bucket name for temporary audio chunks.")
    parser.add_argument("--r2-prefix", default=DEFAULT_R2_PREFIX, help="R2 object key prefix.")
    parser.add_argument(
        "--r2-presigned-url-expires",
        type=int,
        default=DEFAULT_R2_PRESIGNED_URL_EXPIRES,
        help="Seconds before R2 presigned GET URLs expire.",
    )
    parser.add_argument("--github-repo", help="Public GitHub repository in owner/name form.")
    parser.add_argument("--github-token", help="GitHub token with Contents read/write permission.")
    parser.add_argument(
        "--github-release-tag",
        default=DEFAULT_GITHUB_RELEASE_TAG,
        help="GitHub release tag for temporary audio chunks.",
    )
    parser.add_argument(
        "--github-release-asset-prefix",
        default=DEFAULT_GITHUB_RELEASE_ASSET_PREFIX,
        help="Prefix for temporary GitHub release asset names.",
    )
    parser.add_argument("--github-git-repo", help="Public GitHub repository for temporary git branch audio URLs.")
    parser.add_argument(
        "--github-git-branch-prefix",
        default=DEFAULT_GITHUB_GIT_BRANCH_PREFIX,
        help="Prefix for temporary GitHub git branch names.",
    )
    parser.add_argument(
        "--github-git-asset-prefix",
        default=DEFAULT_GITHUB_GIT_ASSET_PREFIX,
        help="Directory prefix for temporary audio chunks in the GitHub git branch.",
    )
    parser.add_argument(
        "--keep-uploaded-audio",
        action="store_true",
        help="Keep temporary uploaded audio objects/assets after the workflow finishes.",
    )
    parser.add_argument(
        "--allow-partial-doubao",
        action="store_true",
        help="Continue with empty text for ASR chunks that fail after all retries.",
    )
    parser.add_argument(
        "--review-media-url",
        help="Optional audio/video or video-page URL used by the three-column review page. Use {time} when the site needs a custom seconds parameter.",
    )
    parser.add_argument(
        "--video-url",
        dest="review_media_url",
        help="Alias for --review-media-url.",
    )
    parser.add_argument(
        "--review-video-url",
        dest="review_media_url",
        help="Alias for --review-media-url.",
    )
    parser.add_argument(
        "--whisper-timestamps",
        help="Optional timestamped Whisper/SRT/VTT transcript used for three-column review row jumps.",
    )
    parser.add_argument("--skip-doubao", help="Use an existing Doubao transcript path instead of calling ASR.")
    args = parser.parse_args()

    api_key = args.api_key or os.environ.get("VOLCENGINE_API_KEY") or LOCAL_VOLCENGINE_API_KEY
    if not api_key and not args.skip_doubao:
        raise RuntimeError("Missing API key. Pass --api-key or set VOLCENGINE_API_KEY.")

    default_audio, default_whisper = default_input_paths(args.run_name)
    audio_file = Path(args.audio_file) if args.audio_file else default_audio
    whisper_file = Path(args.whisper) if args.whisper else default_whisper
    whisper_timestamps_file = (
        Path(args.whisper_timestamps)
        if args.whisper_timestamps
        else default_whisper_timestamp_path(audio_file, whisper_file, args.run_name)
    )
    if audio_file is None:
        raise RuntimeError(
            "Missing audio file. Pass --audio-file, set AUDIO_FILE in local_config.py, "
            "or put a matching <run-name>.mp3/.wav/.m4a in WHISPER_TRANSCRIPT_DIR."
        )
    if whisper_file is None:
        raise RuntimeError(
            "Missing Whisper transcript. Pass --whisper, set WHISPER_TRANSCRIPT_FILE in local_config.py, "
            "or put whisper.txt / <run-name>.whisper.txt in WHISPER_TRANSCRIPT_DIR."
        )

    run_output_dir = resolve_output_dir(Path(args.output_dir), audio_file.stem, args.run_name, args.flat_output)
    paths = output_paths(run_output_dir, audio_file.stem)
    print(f"[INFO] Output directory: {run_output_dir}")
    processes: list[subprocess.Popen[str]] = []
    chunk_temp_dir: tempfile.TemporaryDirectory[str] | None = None
    github_git_temp_dir: tempfile.TemporaryDirectory[str] | None = None
    r2_config = r2_config_from_args(args)
    github_release_config = github_release_config_from_args(args)
    github_git_config = github_git_config_from_args(args)
    uploaded_r2_keys: list[str] = []
    uploaded_github_asset_ids: list[int] = []
    uploaded_github_git_branch: str | None = None
    raw_results = None

    try:
        if args.skip_doubao:
            doubao_text = Path(args.skip_doubao).read_text(encoding="utf-8")
            paths["doubao"].write_text(doubao_text, encoding="utf-8")
            if paths["doubao_json"].exists():
                try:
                    raw_results = json.loads(paths["doubao_json"].read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    raw_results = None
        else:
            assert api_key is not None
            if args.audio_url:
                task = submit_task(
                    api_key,
                    args.audio_url,
                    args.language,
                    infer_audio_format(args.audio_url, audio_file.suffix.lower().lstrip(".") or "mp3"),
                )
                task_id = getattr(task, "task_id", str(task))
                log_id = getattr(task, "log_id", "")
                result = poll_result(api_key, task_id, args.max_attempts, args.interval, log_id=log_id)
                doubao_text = format_transcript(result)
                raw_results: dict | list[dict] = result
            else:
                storage_backend = select_storage_backend(
                    args.storage_backend,
                    r2_config,
                    github_release_config=github_release_config,
                    github_git_config=github_git_config,
                    cloudflared_path=find_cloudflared(),
                )
                chunk_temp_dir = tempfile.TemporaryDirectory(prefix="workflow_audio_chunks_")
                audio_files = split_audio_for_asr(
                    audio_file,
                    Path(chunk_temp_dir.name),
                    args.max_audio_bytes,
                    args.chunk_duration,
                    args.silence_search_window,
                    args.silence_min_duration,
                    args.silence_rms_threshold,
                )
                if storage_backend == "r2":
                    assert r2_config is not None
                    audio_items, uploaded_r2_keys = upload_audio_files_to_r2(r2_config, audio_files)
                    print(f"[OK] R2 audio URLs ready: {len(audio_items)}")
                    doubao_text, raw_results = transcribe_audio_urls(
                        api_key,
                        audio_items,
                        args.language,
                        args.max_attempts,
                        args.interval,
                        args.asr_concurrency,
                        args.chunk_retries,
                        cache_dir=paths["asr_cache"],
                        allow_partial=args.allow_partial_doubao,
                    )
                elif storage_backend == "github-release":
                    assert github_release_config is not None
                    audio_items, uploaded_github_asset_ids = upload_audio_files_to_github_release(
                        github_release_config,
                        audio_files,
                    )
                    print(f"[OK] GitHub Release audio URLs ready: {len(audio_items)}")
                    doubao_text, raw_results = transcribe_audio_urls(
                        api_key,
                        audio_items,
                        args.language,
                        args.max_attempts,
                        args.interval,
                        args.asr_concurrency,
                        args.chunk_retries,
                        cache_dir=paths["asr_cache"],
                        allow_partial=args.allow_partial_doubao,
                    )
                elif storage_backend == "github-git":
                    assert github_git_config is not None
                    github_git_temp_dir = tempfile.TemporaryDirectory(prefix="workflow_github_git_")
                    uncached_audio_files = [
                        chunk
                        for chunk_index, chunk in enumerate(audio_files)
                        if load_asr_cache(paths["asr_cache"], chunk_index, chunk) is None
                        and not load_asr_pending(paths["asr_cache"], chunk_index, chunk)
                    ]
                    if uncached_audio_files:
                        uploaded_audio_items, uploaded_github_git_branch = upload_audio_files_to_github_branch(
                            github_git_config,
                            uncached_audio_files,
                            Path(github_git_temp_dir.name),
                        )
                    else:
                        uploaded_audio_items = []
                    audio_items = audio_items_with_cached_placeholders(
                        audio_files,
                        uploaded_audio_items,
                        paths["asr_cache"],
                    )
                    print(f"[OK] GitHub git audio URLs ready: {len(uncached_audio_files)} uploaded, {len(audio_items)} total")
                    doubao_text, raw_results = transcribe_audio_urls(
                        api_key,
                        audio_items,
                        args.language,
                        args.max_attempts,
                        args.interval,
                        args.asr_concurrency,
                        args.chunk_retries,
                        cache_dir=paths["asr_cache"],
                        allow_partial=args.allow_partial_doubao,
                    )
                elif storage_backend == "cloudflare-tunnel":
                    doubao_text, raw_results = transcribe_audio_files_with_fresh_tunnels(
                        api_key,
                        audio_files,
                        args.language,
                        args.max_attempts,
                        args.interval,
                        args.chunk_retries,
                        args.port,
                        args.tunnel_timeout,
                        cache_dir=paths["asr_cache"],
                        use_cloudflare=True,
                        allow_partial=args.allow_partial_doubao,
                    )
                else:
                    doubao_text, raw_results = transcribe_audio_files_with_fresh_tunnels(
                        api_key,
                        audio_files,
                        args.language,
                        args.max_attempts,
                        args.interval,
                        args.chunk_retries,
                        args.port,
                        args.tunnel_timeout,
                        cache_dir=paths["asr_cache"],
                        allow_partial=args.allow_partial_doubao,
                    )
            paths["doubao"].write_text(doubao_text, encoding="utf-8")
            paths["doubao_json"].write_text(
                json.dumps(raw_results, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            if args.allow_partial_doubao:
                failed_chunks = [
                    item.get("source_file", f"chunk-{index}")
                    for index, item in enumerate(raw_results, 1)
                    if isinstance(item, dict) and item.get("error")
                ]
                if failed_chunks:
                    paths["doubao"].unlink(missing_ok=True)
                    raise RuntimeError(
                        "Doubao ASR incomplete; downstream merge/review/final outputs were not generated. "
                        f"Failed chunks: {', '.join(failed_chunks)}"
                    )

        whisper_text = strip_structural_markers(whisper_file.read_text(encoding="utf-8"))
        doubao_plain = strip_structural_markers(normalize_doubao_text(doubao_text, "auto"))
        merged, decisions = merge(whisper_text, doubao_plain)
        write_text(paths["merged"], merged + ("\n" if merged and not merged.endswith("\n") else ""))
        whisper_lines = write_structured_text(paths["whisper_structured"], whisper_text)
        doubao_lines = write_numbered_lines(
            paths["doubao_structured"],
            align_text_to_reference_lines(whisper_text, doubao_plain, whisper_lines),
            preserve_empty=True,
        )
        merged_lines = write_numbered_lines(
            paths["merged_structured"],
            align_text_to_reference_lines(whisper_text, merged, whisper_lines),
            preserve_empty=True,
        )
        merged_lines, source_only_insertions = apply_source_only_insertions(merged_lines, doubao_lines)
        if source_only_insertions:
            merged = "\n".join(merged_lines)
            write_text(paths["merged"], merged + ("\n" if merged and not merged.endswith("\n") else ""))
            write_numbered_lines(paths["merged_structured"], merged_lines, preserve_empty=True)
        candidate_doubao_lines = remove_source_only_insertions_for_candidates(doubao_lines, source_only_insertions)
        lexical_candidates = find_aligned_lexical_candidates(whisper_lines, candidate_doubao_lines)
        lexical_candidates.extend(find_special_review_candidates(whisper_lines, candidate_doubao_lines))
        paths["report"].write_text(build_merge_report(decisions, whisper_lines), encoding="utf-8")
        paths["lexical_report"].write_text(
            build_lexical_candidate_report(lexical_candidates, whisper_lines, decisions),
            encoding="utf-8",
        )
        paths["lexical_json"].write_text(
            json.dumps(
                [candidate.__dict__ for candidate in lexical_candidates],
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        line_timestamps: dict[int, float] = {}
        if whisper_timestamps_file:
            line_timestamps = line_timestamps_from_timestamped_text(
                whisper_lines,
                whisper_timestamps_file.read_text(encoding="utf-8"),
            )
        if not line_timestamps:
            line_timestamps = line_timestamps_from_doubao_raw(doubao_lines, raw_results)
        paths["review_html"].write_text(
            build_three_column_review(
                audio_file.stem,
                doubao_lines,
                merged_lines,
                whisper_lines,
                decisions,
                lexical_candidates,
                media_url=args.review_media_url,
                line_timestamps=line_timestamps,
            ),
            encoding="utf-8",
        )

        print(f"[OK] Doubao transcript: {paths['doubao']}")
        print(f"[OK] Merged plain-text draft: {paths['merged']}")
        print(f"[OK] Merge report: {paths['report']}")
        print(f"[OK] Lexical candidate report: {paths['lexical_report']}")
        print(f"[OK] Lexical candidate JSON: {paths['lexical_json']}")
        print(f"[OK] Doubao structured text: {paths['doubao_structured']}")
        print(f"[OK] Merged structured text: {paths['merged_structured']}")
        print(f"[OK] Whisper structured text: {paths['whisper_structured']}")
        print(f"[OK] Three-column review: {paths['review_html']}")
        return 0
    finally:
        if uploaded_r2_keys and r2_config is not None and not args.keep_uploaded_audio:
            cleanup_r2_objects(r2_config, uploaded_r2_keys)
        if uploaded_github_asset_ids and github_release_config is not None and not args.keep_uploaded_audio:
            cleanup_github_release_assets(github_release_config, uploaded_github_asset_ids)
        if (
            uploaded_github_git_branch
            and github_git_config is not None
            and github_git_temp_dir is not None
            and not args.keep_uploaded_audio
        ):
            cleanup_github_git_branch(
                github_git_config,
                uploaded_github_git_branch,
                Path(github_git_temp_dir.name),
            )
        stop_processes(processes)
        if chunk_temp_dir is not None:
            chunk_temp_dir.cleanup()
        if github_git_temp_dir is not None:
            github_git_temp_dir.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
