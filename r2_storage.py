#!/usr/bin/env python3
"""
Minimal Cloudflare R2/S3-compatible object storage client.

This module intentionally uses only the Python standard library so the workflow
can run on a fresh macOS Python install without boto3, awscli, or rclone.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import mimetypes
from dataclasses import dataclass
from pathlib import Path
from urllib import parse, request
from urllib.error import HTTPError


ALGORITHM = "AWS4-HMAC-SHA256"
SERVICE = "s3"
REGION = "auto"
MAX_PRESIGNED_URL_EXPIRES = 604_800


@dataclass(frozen=True)
class R2Config:
    """Configuration for one R2 bucket.

    Attributes:
        account_id: Cloudflare account id.
        access_key_id: R2 S3 API access key id.
        secret_access_key: R2 S3 API secret access key.
        bucket: R2 bucket name.
        prefix: Object key prefix for temporary workflow files.
        presigned_url_expires: Seconds until generated GET URLs expire.
    """

    account_id: str
    access_key_id: str
    secret_access_key: str
    bucket: str
    prefix: str = "speech-dataset-workflow"
    presigned_url_expires: int = 86_400


def quote_key(value: str) -> str:
    """Quote an S3 object key while preserving path separators.

    Args:
        value: Bucket name or object key.

    Returns:
        URL-safe path text.
    """
    return parse.quote(value, safe="/-_.~")


def normalize_prefix(prefix: str) -> str:
    """Normalize an object key prefix.

    Args:
        prefix: User-provided prefix.

    Returns:
        Prefix without leading/trailing slashes.
    """
    return prefix.strip("/")


def endpoint_host(config: R2Config) -> str:
    """Build the R2 S3 API host for an account.

    Args:
        config: R2 configuration.

    Returns:
        S3-compatible R2 API host.
    """
    return f"{config.account_id}.r2.cloudflarestorage.com"


def object_key(prefix: str, run_id: str, audio_file: Path) -> str:
    """Build a temporary object key for one audio file.

    Args:
        prefix: Object key prefix.
        run_id: Unique workflow run id.
        audio_file: Local audio file path.

    Returns:
        R2 object key.
    """
    parts = [part for part in (normalize_prefix(prefix), run_id, audio_file.name) if part]
    return "/".join(parts)


def content_type_for(path: Path) -> str:
    """Infer an upload content type.

    Args:
        path: File path.

    Returns:
        MIME type for the upload request.
    """
    guessed, _ = mimetypes.guess_type(path.name)
    return guessed or "application/octet-stream"


def signing_key(secret_access_key: str, date_stamp: str) -> bytes:
    """Derive an AWS Signature V4 signing key.

    Args:
        secret_access_key: S3 API secret access key.
        date_stamp: UTC date in YYYYMMDD form.

    Returns:
        Derived signing key bytes.
    """
    date_key = hmac.new(("AWS4" + secret_access_key).encode(), date_stamp.encode(), hashlib.sha256).digest()
    region_key = hmac.new(date_key, REGION.encode(), hashlib.sha256).digest()
    service_key = hmac.new(region_key, SERVICE.encode(), hashlib.sha256).digest()
    return hmac.new(service_key, b"aws4_request", hashlib.sha256).digest()


def credential_scope(date_stamp: str) -> str:
    """Build an AWS Signature V4 credential scope.

    Args:
        date_stamp: UTC date in YYYYMMDD form.

    Returns:
        Credential scope string.
    """
    return f"{date_stamp}/{REGION}/{SERVICE}/aws4_request"


def canonical_query(params: dict[str, str]) -> str:
    """Build a canonical AWS query string.

    Args:
        params: Query parameters.

    Returns:
        Sorted and percent-encoded query string.
    """
    return "&".join(
        f"{parse.quote(key, safe='-_.~')}={parse.quote(value, safe='-_.~')}"
        for key, value in sorted(params.items())
    )


def canonical_headers(headers: dict[str, str]) -> tuple[str, str]:
    """Build canonical headers and signed header names.

    Args:
        headers: HTTP headers to sign.

    Returns:
        Canonical header block and semicolon-separated signed header names.
    """
    normalized = {key.lower(): " ".join(value.strip().split()) for key, value in headers.items()}
    signed_names = sorted(normalized)
    canonical = "".join(f"{name}:{normalized[name]}\n" for name in signed_names)
    return canonical, ";".join(signed_names)


def sign_request(
    config: R2Config,
    method: str,
    key: str,
    payload_hash: str,
    headers: dict[str, str],
    query_string: str = "",
) -> dict[str, str]:
    """Sign an S3 API request with AWS Signature V4.

    Args:
        config: R2 configuration.
        method: HTTP method.
        key: Object key.
        payload_hash: SHA-256 hash of the request payload.
        headers: Headers to sign.
        query_string: Canonical query string.

    Returns:
        Headers including Authorization.
    """
    now = dt.datetime.now(dt.timezone.utc)
    amz_date = now.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = now.strftime("%Y%m%d")
    signed_headers = dict(headers)
    signed_headers["host"] = endpoint_host(config)
    signed_headers["x-amz-content-sha256"] = payload_hash
    signed_headers["x-amz-date"] = amz_date
    canonical_header_text, signed_header_names = canonical_headers(signed_headers)
    canonical_request = "\n".join(
        [
            method,
            f"/{quote_key(config.bucket)}/{quote_key(key)}",
            query_string,
            canonical_header_text,
            signed_header_names,
            payload_hash,
        ]
    )
    scope = credential_scope(date_stamp)
    string_to_sign = "\n".join(
        [
            ALGORITHM,
            amz_date,
            scope,
            hashlib.sha256(canonical_request.encode()).hexdigest(),
        ]
    )
    signature = hmac.new(signing_key(config.secret_access_key, date_stamp), string_to_sign.encode(), hashlib.sha256)
    signed_headers["Authorization"] = (
        f"{ALGORITHM} Credential={config.access_key_id}/{scope}, "
        f"SignedHeaders={signed_header_names}, Signature={signature.hexdigest()}"
    )
    return signed_headers


def upload_file(config: R2Config, source: Path, key: str, timeout: int = 120) -> None:
    """Upload one local file to R2.

    Args:
        config: R2 configuration.
        source: Local file to upload.
        key: Destination object key.
        timeout: HTTP request timeout in seconds.
    """
    payload = source.read_bytes()
    payload_hash = hashlib.sha256(payload).hexdigest()
    headers = {"Content-Type": content_type_for(source)}
    signed_headers = sign_request(config, "PUT", key, payload_hash, headers)
    url = f"https://{endpoint_host(config)}/{quote_key(config.bucket)}/{quote_key(key)}"
    req = request.Request(url, data=payload, headers=signed_headers, method="PUT")
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            if resp.status >= 300:
                raise RuntimeError(f"R2 upload failed for {key}: HTTP {resp.status}")
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"R2 upload failed for {key}: HTTP {exc.code}\n{body}") from exc


def presigned_get_url(config: R2Config, key: str) -> str:
    """Generate a temporary public GET URL for one R2 object.

    Args:
        config: R2 configuration.
        key: Object key.

    Returns:
        Presigned HTTPS URL.
    """
    if not 1 <= config.presigned_url_expires <= MAX_PRESIGNED_URL_EXPIRES:
        raise RuntimeError("--r2-presigned-url-expires must be between 1 and 604800 seconds.")

    now = dt.datetime.now(dt.timezone.utc)
    amz_date = now.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = now.strftime("%Y%m%d")
    scope = credential_scope(date_stamp)
    host = endpoint_host(config)
    params = {
        "X-Amz-Algorithm": ALGORITHM,
        "X-Amz-Credential": f"{config.access_key_id}/{scope}",
        "X-Amz-Date": amz_date,
        "X-Amz-Expires": str(config.presigned_url_expires),
        "X-Amz-SignedHeaders": "host",
    }
    query = canonical_query(params)
    canonical_request = "\n".join(
        [
            "GET",
            f"/{quote_key(config.bucket)}/{quote_key(key)}",
            query,
            f"host:{host}\n",
            "host",
            "UNSIGNED-PAYLOAD",
        ]
    )
    string_to_sign = "\n".join(
        [
            ALGORITHM,
            amz_date,
            scope,
            hashlib.sha256(canonical_request.encode()).hexdigest(),
        ]
    )
    signature = hmac.new(signing_key(config.secret_access_key, date_stamp), string_to_sign.encode(), hashlib.sha256)
    return f"https://{host}/{quote_key(config.bucket)}/{quote_key(key)}?{query}&X-Amz-Signature={signature.hexdigest()}"


def delete_object(config: R2Config, key: str, timeout: int = 60) -> None:
    """Delete one temporary R2 object.

    Args:
        config: R2 configuration.
        key: Object key.
        timeout: HTTP request timeout in seconds.
    """
    payload_hash = hashlib.sha256(b"").hexdigest()
    signed_headers = sign_request(config, "DELETE", key, payload_hash, {})
    url = f"https://{endpoint_host(config)}/{quote_key(config.bucket)}/{quote_key(key)}"
    req = request.Request(url, headers=signed_headers, method="DELETE")
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            if resp.status >= 300:
                raise RuntimeError(f"R2 delete failed for {key}: HTTP {resp.status}")
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"R2 delete failed for {key}: HTTP {exc.code}\n{body}") from exc
