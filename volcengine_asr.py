#!/usr/bin/env python3
"""
火山引擎豆包语音识别 - 录音文件转文字

使用方法：
    python3 volcengine_asr.py --api-key YOUR_KEY --audio-url AUDIO_URL [--language en-US]
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import ssl
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from urllib import request as urlrequest
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse


SUPPORTED_AUDIO_FORMATS = {"mp3", "wav", "ogg", "raw"}


@dataclass(frozen=True)
class SubmittedTask:
    """Submitted ASR task metadata.

    Attributes:
        task_id: Client-generated task id used as X-Api-Request-Id.
        log_id: X-Tt-Logid returned by submit; query requests should pass it
            back so the service can locate the submitted job reliably.
    """

    task_id: str
    log_id: str = ""


def infer_audio_format(audio_url: str, default: str = "mp3") -> str:
    """Infer the Volcengine audio format from a URL path.

    Args:
        audio_url: Public audio URL passed to Volcengine.
        default: Format to use when the URL has no recognized suffix.

    Returns:
        A lower-case audio format string accepted by the request body.
    """
    suffix = Path(urlparse(audio_url).path).suffix.lower().lstrip(".")
    if suffix in SUPPORTED_AUDIO_FORMATS:
        return suffix
    return default


def submit_task(
    api_key: str,
    audio_url: str,
    language: str = "en-US",
    audio_format: str = "mp3",
) -> SubmittedTask:
    """Submit one ASR task and return the Volcengine task id.

    Args:
        api_key: Volcengine X-Api-Key.
        audio_url: Publicly reachable audio URL.
        language: ASR language code.
        audio_format: Audio container/codec format, such as mp3, wav, ogg, or raw.

    Returns:
        Submitted task metadata.
    """
    task_id = str(uuid.uuid4())

    headers = {
        "X-Api-Key": api_key,
        "X-Api-Resource-Id": "volc.seedasr.auc",
        "X-Api-Request-Id": task_id,
        "X-Api-Sequence": "-1",
        "Content-Type": "application/json",
    }

    audio_config: dict[str, object] = {
        "format": audio_format,
        "url": audio_url,
    }
    if language:
        audio_config["language"] = language
    if audio_format == "wav":
        audio_config.update(
            {
                "codec": "raw",
                "rate": 16000,
                "bits": 16,
                "channel": 1,
            }
        )

    body = {
        "user": {"uid": "user001"},
        "audio": audio_config,
        "request": {
            "model_name": "bigmodel",
            "enable_itn": True,
            "enable_punc": True,
            "enable_speaker_info": True,
            "enable_ddc": False,
            "show_utterances": True,
        },
    }

    resp_body, resp_headers = post_json(
        "https://openspeech.bytedance.com/api/v3/auc/bigmodel/submit",
        headers=headers,
        body=body,
        timeout=30,
    )

    status_code = resp_headers.get("X-Api-Status-Code")
    message = resp_headers.get("X-Api-Message")

    if status_code != "20000000":
        raise RuntimeError(f"提交失败: {status_code} - {message}\n{resp_body}")

    print(f"[OK] 任务已提交, task_id={task_id}")
    return SubmittedTask(task_id=task_id, log_id=resp_headers.get("X-Tt-Logid", ""))


def poll_result(
    api_key: str,
    task_id: str,
    max_attempts: int = 60,
    interval: int = 15,
    progress_label: str = "",
    log_id: str = "",
) -> dict:
    """Poll one ASR task until it finishes.

    Args:
        api_key: Volcengine X-Api-Key.
        task_id: Task id returned by submit_task.
        max_attempts: Maximum query attempts.
        interval: Seconds between processing-status queries.
        progress_label: Optional label printed before polling status messages.
        log_id: X-Tt-Logid returned by submit_task.

    Returns:
        Full response JSON. A normal-silence response is treated as a completed
        empty transcript instead of a fatal workflow error.
    """
    prefix = f"{progress_label} " if progress_label else ""
    headers = {
        "X-Api-Key": api_key,
        "X-Api-Resource-Id": "volc.seedasr.auc",
        "X-Api-Request-Id": task_id,
        "X-Api-Sequence": "-1",
        "Content-Type": "application/json",
    }
    if log_id:
        headers["X-Tt-Logid"] = log_id

    for attempt in range(1, max_attempts + 1):
        resp_body, resp_headers = post_json(
            "https://openspeech.bytedance.com/api/v3/auc/bigmodel/query",
            headers=headers,
            body={},
            timeout=30,
        )
        status_code = resp_headers.get("X-Api-Status-Code")
        message = resp_headers.get("X-Api-Message")

        if status_code == "20000000":
            print(f"[OK] {prefix}识别完成 (第{attempt}次查询)")
            return json.loads(resp_body)
        if status_code == "20000003" and "Normal silence audio" in str(message):
            print(f"[OK] {prefix}静音片段无可识别文本 (第{attempt}次查询)")
            return json.loads(resp_body)
        if status_code in ("20000001", "20000002"):
            print(f"[{attempt}] {prefix}处理中... ({message})")
            if attempt == max_attempts:
                break
            time.sleep(interval)
            continue
        raise RuntimeError(f"识别失败: {status_code} - {message}\n{resp_body}")

    raise TimeoutError(f"超过最大重试次数 {max_attempts}")


def post_json(url: str, headers: dict[str, str], body: dict, timeout: int):
    payload = json.dumps(body).encode("utf-8")
    # Try with the default SSL context first; if the server unexpectedly
    # terminates the TLS handshake (SSLEOF), retry with a TLS1.2-only context
    # which is known to work around some server-side TLS implementation bugs.
    for attempt in range(1, 4):
        req = urlrequest.Request(url, data=payload, headers=headers, method="POST")
        try:
            context = ssl.create_default_context()
            with urlrequest.urlopen(req, timeout=timeout, context=context) as resp:
                return resp.read().decode("utf-8"), resp.headers
        except HTTPError as exc:
            body_text = exc.read().decode("utf-8", errors="replace")
            return body_text, exc.headers
        except Exception as exc:
            err_text = str(exc)
            if "UNEXPECTED_EOF_WHILE_READING" in err_text or isinstance(exc, ssl.SSLEOFError):
                try:
                    fallback_req = urlrequest.Request(url, data=payload, headers=headers, method="POST")
                    fallback = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
                    # Prefer TLSv1.2 only for the retry.
                    try:
                        fallback.minimum_version = ssl.TLSVersion.TLSv1_2
                        fallback.maximum_version = ssl.TLSVersion.TLSv1_2
                    except Exception:
                        pass
                    with urlrequest.urlopen(fallback_req, timeout=timeout, context=fallback) as resp:
                        return resp.read().decode("utf-8"), resp.headers
                except HTTPError as exc2:
                    body_text = exc2.read().decode("utf-8", errors="replace")
                    return body_text, exc2.headers
                except Exception as fallback_exc:
                    exc = fallback_exc
            if attempt < 3 and is_transient_network_error(exc):
                print(f"[WARN] Network request failed, retrying ({attempt}/3): {exc}")
                time.sleep(2 * attempt)
                continue
            raise
    raise RuntimeError("unreachable post_json retry state")


def is_transient_network_error(exc: Exception) -> bool:
    """Return whether an API request failure is likely worth retrying."""
    if isinstance(exc, (TimeoutError, socket.gaierror, socket.timeout, ConnectionError, ssl.SSLError)):
        return True
    reason = getattr(exc, "reason", None)
    if isinstance(exc, URLError):
        return True
    return isinstance(reason, (TimeoutError, socket.gaierror, socket.timeout, ConnectionError, ssl.SSLError))


def format_transcript(data: dict) -> str:
    """Format a Volcengine ASR result into readable transcript text.

    Args:
        data: Full JSON response returned by the query API.

    Returns:
        Transcript text with duration and optional utterance-level speaker/time
        annotations. If utterances are absent, falls back to result.text.
    """
    result = data.get("result", {})
    utterances = result.get("utterances", []) if isinstance(result, dict) else []
    duration = data.get("audio_info", {}).get("duration", 0)

    lines = [f"音频时长: {duration / 1000:.1f}s\n"]
    if not utterances:
        text = result.get("text", "") if isinstance(result, dict) else ""
        if text:
            lines.append(str(text).strip())
        return "\n".join(lines)

    current_speaker = None
    for utterance in utterances:
        speaker = utterance.get("additions", {}).get("speaker", "?")
        start = utterance["start_time"] / 1000
        end = utterance["end_time"] / 1000
        text = utterance["text"]

        if speaker != current_speaker:
            lines.append(f"\n[Speaker {speaker}]")
            current_speaker = speaker

        lines.append(f"  [{start:.1f}s-{end:.1f}s] {text}")

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="火山引擎豆包语音识别")
    parser.add_argument("--api-key", help="火山引擎 X-Api-Key；也可用 VOLCENGINE_API_KEY 环境变量")
    parser.add_argument("--audio-url", required=True, help="音频公网 URL")
    parser.add_argument("--audio-format", help="音频格式；默认从 --audio-url 后缀推断")
    parser.add_argument("--language", default="en-US", help="语言代码 (默认 en-US)")
    parser.add_argument("--output", default="transcript.txt", help="输出文本路径")
    parser.add_argument("--json-output", help="可选：保存完整 API JSON 的路径")
    parser.add_argument("--max-attempts", type=int, default=60, help="最大轮询次数")
    parser.add_argument("--interval", type=int, default=15, help="轮询间隔秒数")
    args = parser.parse_args()

    api_key = args.api_key or os.environ.get("VOLCENGINE_API_KEY")
    if not api_key:
        raise RuntimeError("缺少 API key：请传 --api-key 或设置 VOLCENGINE_API_KEY")

    audio_format = args.audio_format or infer_audio_format(args.audio_url)
    task = submit_task(api_key, args.audio_url, args.language, audio_format)
    result = poll_result(api_key, task.task_id, args.max_attempts, args.interval, log_id=task.log_id)
    transcript = format_transcript(result)

    Path(args.output).write_text(transcript, encoding="utf-8")
    if args.json_output:
        Path(args.json_output).write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    print(f"\n{'=' * 50}")
    print(transcript[:500])
    print(f"\n{'=' * 50}")
    print(f"完整文本已保存至: {args.output}")
    if args.json_output:
        print(f"完整 JSON 已保存至: {args.json_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
