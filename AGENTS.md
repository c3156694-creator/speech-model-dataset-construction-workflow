# Repository Guidelines

## Project Structure & Module Organization

This repository contains a Python workflow for creating high-fidelity annotation drafts from ASR transcripts. `run_workflow.py` is the end-to-end entry point: it can expose a local audio file, call Volcengine/Doubao ASR, merge results, and write review artifacts. `volcengine_asr.py` submits and polls Doubao ASR jobs. `merge_transcripts.py` conservatively inserts oral fragments from Doubao into a Whisper transcript. `candidate_review.py` supports human review of lexical candidates. `README.md` documents the public workflow. Generated output folders such as `runs/`, `outputs/`, and `outputs_real/` are artifacts, not source. `local_config.py` is ignored and may contain local paths or secrets.

## Build, Test, and Development Commands

No build step is required. Use Python 3 with the standard library unless a future change adds dependencies.

```bash
python3 run_workflow.py --audio-file path/to/audio.mp3 --whisper path/to/whisper.txt --output-dir outputs
```

Runs the full ASR and merge workflow.

```bash
python3 run_workflow.py --audio-file path/to/audio.mp3 --whisper path/to/whisper.txt --skip-doubao path/to/doubao.txt
```

Reuses an existing Doubao transcript without calling the API.

```bash
python3 merge_transcripts.py --whisper whisper.txt --doubao doubao.txt --output merged.txt --report merge_report.json
```

Run the merge stage directly.

## Coding Style & Naming Conventions

Use clear, single-purpose Python functions with type hints where practical. Prefer `pathlib.Path` for filesystem paths, descriptive variable names, and explicit error messages. Keep command-line defaults in `argparse` rather than hard-coded call sites. Use `snake_case` for functions, variables, and files. Preserve UTF-8 text handling because transcripts may contain Chinese labels and English content.

## Testing Guidelines

There is no formal test suite yet. For changes to merge behavior, add small transcript fixtures and verify outputs with direct script runs. Name future tests by behavior, for example `test_merge_inserts_fillers.py`, and prefer focused cases for tokenization, structural marker stripping, and report generation.

## Commit & Pull Request Guidelines

This repository currently has no commit history to infer conventions from. Use concise imperative commits such as `feat: add merge review report` or `fix: strip volc timestamps`. Pull requests should include the workflow affected, exact commands run, representative input/output paths, and screenshots only when reviewing generated HTML.

## Security & Configuration Tips

Do not commit API keys, `local_config.py`, or private audio/transcript data. Prefer `VOLCENGINE_API_KEY` for credentials. Review generated files before sharing because transcripts may include sensitive speech content.
