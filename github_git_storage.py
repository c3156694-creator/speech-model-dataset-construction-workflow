#!/usr/bin/env python3
"""
Git-over-SSH storage for temporary public audio files on GitHub.

This backend avoids GitHub API tokens. It pushes audio chunks to a unique
temporary branch in a public repository, then uses raw.githubusercontent.com
URLs that Doubao can download without authentication.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote


REPO_SLUG_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
DEFAULT_GIT_TIMEOUT_SECONDS = 120


@dataclass(frozen=True)
class GitHubGitConfig:
    """Configuration for temporary GitHub branch storage.

    Attributes:
        repo: GitHub repository in owner/name form, SSH URL, or HTTPS URL.
        branch_prefix: Prefix used for unique temporary branch names.
        asset_prefix: Directory prefix used inside the temporary branch.
    """

    repo: str
    branch_prefix: str = "workflow-audio"
    asset_prefix: str = "speech-dataset-workflow"


def repo_slug(repo: str) -> str:
    """Normalize a GitHub repo string into owner/name form.

    Args:
        repo: Repo in owner/name, SSH URL, or HTTPS URL form.

    Returns:
        Normalized owner/name repo slug.
    """
    value = repo.strip()
    if value.startswith("git@github.com:"):
        value = value.removeprefix("git@github.com:")
    elif value.startswith("ssh://git@github.com/"):
        value = value.removeprefix("ssh://git@github.com/")
    elif value.startswith("https://github.com/"):
        value = value.removeprefix("https://github.com/")
    elif value.startswith("http://github.com/"):
        value = value.removeprefix("http://github.com/")
    if value.endswith(".git"):
        value = value[:-4]
    value = value.strip("/")
    if not REPO_SLUG_RE.fullmatch(value):
        raise RuntimeError(
            "GitHub repo must be owner/name, git@github.com:owner/name.git, "
            "or https://github.com/owner/name.git."
        )
    return value


def repo_ssh_url(repo: str) -> str:
    """Build a GitHub SSH URL from supported repo forms.

    Args:
        repo: Repo in owner/name, SSH URL, or HTTPS URL form.

    Returns:
        SSH URL accepted by git push.
    """
    return f"git@github.com:{repo_slug(repo)}.git"


def safe_branch_prefix(prefix: str) -> str:
    """Normalize a branch prefix for generated temporary branch names.

    Args:
        prefix: User-configured branch prefix.

    Returns:
        Branch-safe prefix.
    """
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", prefix.strip()).strip(".-/")
    return cleaned or "workflow-audio"


def safe_asset_prefix(prefix: str) -> str:
    """Normalize the directory prefix used inside the temporary branch.

    Args:
        prefix: User-configured asset prefix.

    Returns:
        Relative path prefix without unsafe path segments.
    """
    cleaned_parts = []
    for part in prefix.split("/"):
        cleaned = part.strip().strip(".")
        if cleaned:
            cleaned_parts.append(cleaned)
    return "/".join(cleaned_parts) or "speech-dataset-workflow"


def temporary_branch_name(prefix: str) -> str:
    """Build a unique temporary branch name.

    Args:
        prefix: User-configured branch prefix.

    Returns:
        Branch name for one workflow run.
    """
    return f"{safe_branch_prefix(prefix)}-{time.strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:8]}"


def run_git(args: list[str], cwd: Path, timeout: int = DEFAULT_GIT_TIMEOUT_SECONDS) -> None:
    """Run one git command and raise a contextual error on failure.

    Args:
        args: Git subcommand arguments, excluding the git executable.
        cwd: Working directory for the command.
        timeout: Command timeout in seconds.
    """
    if shutil.which("git") is None:
        raise RuntimeError("Missing git executable. Install Git or choose another storage backend.")
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
        check=False,
    )
    if result.returncode != 0:
        command = "git " + " ".join(args)
        details = "\n".join(part for part in (result.stdout.strip(), result.stderr.strip()) if part)
        raise RuntimeError(f"Git command failed in {cwd}: {command}\n{details}")


def raw_github_url(repo: str, branch: str, relative_path: Path) -> str:
    """Build a raw.githubusercontent.com URL.

    Args:
        repo: GitHub repository string.
        branch: Branch containing the file.
        relative_path: File path relative to repository root.

    Returns:
        Public raw GitHub URL.
    """
    quoted_branch = quote(branch, safe="")
    quoted_path = quote(relative_path.as_posix(), safe="/")
    return f"https://raw.githubusercontent.com/{repo_slug(repo)}/{quoted_branch}/{quoted_path}"


def upload_audio_files(
    config: GitHubGitConfig,
    audio_files: list[Path],
    work_dir: Path,
) -> tuple[list[tuple[Path, str]], str]:
    """Push audio chunks to a unique GitHub branch.

    Args:
        config: GitHub git storage configuration.
        audio_files: Local audio chunk paths.
        work_dir: Temporary working directory.

    Returns:
        Public URL items for ASR and the created temporary branch name.
    """
    branch = temporary_branch_name(config.branch_prefix)
    repo_dir = work_dir / "repo"
    repo_dir.mkdir(parents=True, exist_ok=True)
    run_git(["init"], repo_dir)
    run_git(["checkout", "-b", branch], repo_dir)
    run_git(["config", "user.name", "Speech Dataset Workflow"], repo_dir)
    run_git(["config", "user.email", "speech-dataset-workflow@users.noreply.github.com"], repo_dir)
    run_git(["remote", "add", "origin", repo_ssh_url(config.repo)], repo_dir)

    run_dir = Path(safe_asset_prefix(config.asset_prefix)) / branch
    destination_dir = repo_dir / run_dir
    destination_dir.mkdir(parents=True, exist_ok=True)
    audio_items: list[tuple[Path, str]] = []
    total = len(audio_files)
    for index, audio_file in enumerate(audio_files, 1):
        destination = destination_dir / audio_file.name
        print(f"[OK] Staging audio chunk {index}/{total} for GitHub branch: {audio_file.name}")
        shutil.copy2(audio_file, destination)
        relative_path = run_dir / audio_file.name
        audio_items.append((audio_file, raw_github_url(config.repo, branch, relative_path)))

    run_git(["add", "."], repo_dir)
    run_git(["commit", "-m", "Upload temporary workflow audio chunks"], repo_dir)
    run_git(["push", "origin", f"HEAD:refs/heads/{branch}"], repo_dir, timeout=600)
    return audio_items, branch


def delete_remote_branch(config: GitHubGitConfig, branch: str, work_dir: Path) -> None:
    """Delete one temporary remote branch.

    Args:
        config: GitHub git storage configuration.
        branch: Temporary branch created by upload_audio_files.
        work_dir: Temporary working directory.
    """
    repo_dir = work_dir / "delete-branch"
    repo_dir.mkdir(parents=True, exist_ok=True)
    run_git(["init"], repo_dir, timeout=60)
    run_git(["push", repo_ssh_url(config.repo), "--delete", branch], repo_dir, timeout=60)
