#!/usr/bin/env python3
"""
Minimal GitHub Releases asset uploader for temporary public audio files.

This module uses only the Python standard library so the workflow can run on a
fresh macOS Python install without the GitHub CLI or extra packages.
"""

from __future__ import annotations

import json
import mimetypes
from dataclasses import dataclass
from pathlib import Path
from urllib import parse, request
from urllib.error import HTTPError


API_ROOT = "https://api.github.com"
API_VERSION = "2026-03-10"
DEFAULT_TIMEOUT_SECONDS = 120


@dataclass(frozen=True)
class GitHubReleaseConfig:
    """Configuration for uploading temporary assets to one GitHub release.

    Attributes:
        repo: Repository in ``owner/name`` form. It must be public for Doubao
            to download release assets without authentication.
        token: GitHub token with Contents read/write permission for the repo.
        tag: Release tag used for temporary audio assets.
        asset_prefix: Prefix used in each temporary release asset name.
    """

    repo: str
    token: str
    tag: str = "workflow-audio-temp"
    asset_prefix: str = "speech-dataset-workflow"


def content_type_for(path: Path) -> str:
    """Infer an upload content type.

    Args:
        path: File path.

    Returns:
        MIME type for the upload request.
    """
    guessed, _ = mimetypes.guess_type(path.name)
    return guessed or "application/octet-stream"


def github_headers(token: str, extra_headers: dict[str, str] | None = None) -> dict[str, str]:
    """Build common GitHub REST API headers.

    Args:
        token: GitHub token.
        extra_headers: Additional headers for the specific request.

    Returns:
        HTTP headers for the request.
    """
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "User-Agent": "speech-dataset-workflow",
        "X-GitHub-Api-Version": API_VERSION,
    }
    if extra_headers:
        headers.update(extra_headers)
    return headers


def github_request(
    method: str,
    url: str,
    token: str,
    payload: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> tuple[int, bytes]:
    """Call one GitHub REST endpoint.

    Args:
        method: HTTP method.
        url: Endpoint URL.
        token: GitHub token.
        payload: Optional request body.
        headers: Optional request-specific headers.
        timeout: HTTP timeout in seconds.

    Returns:
        HTTP status code and response body bytes.
    """
    req = request.Request(
        url,
        data=payload,
        headers=github_headers(token, headers),
        method=method,
    )
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"GitHub request failed: {method} {url} HTTP {exc.code}\n{body}") from exc


def github_json_request(
    method: str,
    url: str,
    token: str,
    payload: dict | None = None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> dict:
    """Call one GitHub JSON REST endpoint.

    Args:
        method: HTTP method.
        url: Endpoint URL.
        token: GitHub token.
        payload: Optional JSON request body.
        timeout: HTTP timeout in seconds.

    Returns:
        Parsed JSON object.
    """
    body = None
    headers = None
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
    _, response_body = github_request(method, url, token, body, headers, timeout)
    if not response_body:
        return {}
    return json.loads(response_body.decode("utf-8"))


def get_release_by_tag(config: GitHubReleaseConfig, timeout: int = 30) -> dict | None:
    """Fetch a release by tag.

    Args:
        config: GitHub release configuration.
        timeout: HTTP timeout in seconds.

    Returns:
        Release JSON when the tag exists, otherwise None.
    """
    url = f"{API_ROOT}/repos/{config.repo}/releases/tags/{parse.quote(config.tag, safe='')}"
    req = request.Request(url, headers=github_headers(config.token), method="GET")
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        if exc.code == 404:
            return None
        raise RuntimeError(f"GitHub release lookup failed: HTTP {exc.code}\n{body}") from exc


def get_or_create_release(config: GitHubReleaseConfig) -> dict:
    """Get the configured release or create it.

    Args:
        config: GitHub release configuration.

    Returns:
        Release JSON containing an upload_url field.
    """
    release = get_release_by_tag(config)
    if release is not None:
        return release
    return github_json_request(
        "POST",
        f"{API_ROOT}/repos/{config.repo}/releases",
        config.token,
        {
            "tag_name": config.tag,
            "name": config.tag,
            "body": "Temporary audio assets for the speech dataset workflow.",
            "draft": False,
            "prerelease": True,
        },
    )


def release_asset_name(prefix: str, run_id: str, audio_file: Path) -> str:
    """Build a release asset name that avoids path separators.

    Args:
        prefix: User-configured asset prefix.
        run_id: Unique workflow run id.
        audio_file: Local audio file path.

    Returns:
        Release asset filename.
    """
    safe_prefix = prefix.strip("/").replace("/", "-")
    parts = [part for part in (safe_prefix, run_id, audio_file.name) if part]
    return "-".join(parts)


def upload_asset(
    config: GitHubReleaseConfig,
    release: dict,
    source: Path,
    asset_name: str,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> dict:
    """Upload one file as a GitHub release asset.

    Args:
        config: GitHub release configuration.
        release: Release JSON returned by GitHub.
        source: Local file to upload.
        asset_name: Destination release asset name.
        timeout: HTTP timeout in seconds.

    Returns:
        Asset JSON with id and browser_download_url fields.
    """
    upload_url_template = release.get("upload_url")
    if not upload_url_template:
        raise RuntimeError("GitHub release response did not include upload_url.")
    upload_url = upload_url_template.split("{", 1)[0]
    url = f"{upload_url}?name={parse.quote(asset_name, safe='')}"
    payload = source.read_bytes()
    _, response_body = github_request(
        "POST",
        url,
        config.token,
        payload,
        {"Content-Type": content_type_for(source)},
        timeout,
    )
    return json.loads(response_body.decode("utf-8"))


def delete_asset(config: GitHubReleaseConfig, asset_id: int, timeout: int = 60) -> None:
    """Delete one temporary GitHub release asset.

    Args:
        config: GitHub release configuration.
        asset_id: Release asset id.
        timeout: HTTP timeout in seconds.
    """
    github_request(
        "DELETE",
        f"{API_ROOT}/repos/{config.repo}/releases/assets/{asset_id}",
        config.token,
        timeout=timeout,
    )
