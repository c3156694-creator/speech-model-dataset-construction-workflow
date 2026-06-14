import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from github_git_storage import GitHubGitConfig, raw_github_url, repo_slug, repo_ssh_url, safe_branch_prefix
from github_release_storage import GitHubReleaseConfig, release_asset_name
from volcengine_asr import format_transcript, infer_audio_format, poll_result, submit_task
from merge_transcripts import find_lexical_candidates, merge, tokenize
from candidate_review import apply_and_write_outputs, apply_candidate_decisions, build_candidate_review_html
from r2_storage import R2Config, object_key, presigned_get_url
from run_workflow import (
    align_text_to_reference_lines,
    asr_cache_path,
    audio_url_from_base,
    build_lexical_candidate_report,
    build_merge_report,
    build_three_column_review,
    apply_source_only_insertions,
    remove_source_only_insertions_for_candidates,
    find_special_review_candidates,
    find_cloudflared,
    is_tunnel_url,
    planned_chunk_ranges,
    select_storage_backend,
    split_audio_for_asr,
    structured_lines,
    transcribe_audio_files,
)


class MergeTranscriptTests(unittest.TestCase):
    """Tests transcript merge behavior for annotation review drafts."""

    def test_repeated_right_anchor_replaces_compressed_whisper_token(self) -> None:
        """Keep Doubao's repeated word sequence when Whisper compressed it."""
        merged, decisions = merge(
            "You're taking it that far.",
            "You're, you're, you're, and you're taking it that far.",
        )

        self.assertEqual(
            merged,
            "You're, you're, you're, and you're taking it that far.",
        )
        self.assertEqual(len(decisions), 1)
        self.assertEqual(decisions[0].operation, "replace")
        self.assertEqual(decisions[0].original_text, "You're")
        self.assertEqual(decisions[0].text, "You're, you're, you're, and you're")

    def test_replacement_does_not_import_leading_sentence_punctuation(self) -> None:
        """Do not use cross-sentence fragments as repeated-word replacements."""
        whisper = (
            "So just to my second question, maybe it will be one of the different types of internal audits "
            "for someone to really understand what are the different types of internal audits. "
            "So internal audit mainly focuses on two aspects."
        )
        doubao = (
            "So just to my second question maybe will be what are the different types of internal audits? "
            "So for someone to really understand what, what are the different types of internal audit. "
            "So internal audit mainly focuses on two aspects."
        )

        merged, decisions = merge(whisper, doubao)

        self.assertEqual(merged, whisper)
        self.assertNotIn(".?", merged)
        self.assertFalse(any(decision.text.startswith("?") for decision in decisions))

    def test_repeated_anchor_after_sentence_boundary_keeps_oral_repetition(self) -> None:
        """Allow a repeated starter after a sentence boundary without importing the punctuation."""
        whisper = "Exactly, yes, get the anti-vac wipe sounds, wipe them down. - So, you helped this guy."
        doubao = "Exactly. Yes. Get the get the anti back wipes out and wipe them down. So, so, so you helped this guy."

        merged, decisions = merge(whisper, doubao)

        self.assertIn("So, so, so, you helped this guy", merged)
        self.assertTrue(
            any(
                decision.operation == "replace"
                and decision.reason == "repetition"
                and decision.original_text == "So"
                and decision.text == "So, so, so"
                for decision in decisions
            )
        )

    def test_repeated_left_context_inside_replace_span_is_inserted(self) -> None:
        """Keep repeated left-context words without accepting the rest of a lexical mismatch."""
        whisper = "Exactly, yes, get the anti-vac wipe sounds, wipe them down."
        doubao = "Exactly. Yes. Get the get the anti back wipes out and wipe them down."

        merged, decisions = merge(whisper, doubao)

        self.assertIn("yes, get the get the anti-vac wipe sounds", merged)
        self.assertNotIn("anti back wipes out", merged)
        self.assertTrue(
            any(
                decision.operation == "insert"
                and decision.reason == "repetition"
                and decision.text == "get the"
                for decision in decisions
            )
        )

    def test_report_formats_replacement_without_reason_label(self) -> None:
        """Report replacements as direct changed text without reason labels."""
        merged, decisions = merge(
            "You're taking it that far.",
            "You're, you're, you're, and you're taking it that far.",
        )

        report = build_merge_report(decisions, structured_lines(merged))

        self.assertIn(
            "1. 0001行：“You're”改为“You're, you're, you're, and you're”",
            report,
        )
        self.assertNotIn("重复词补全", report)
        self.assertNotIn("repetition", report)

    def test_merge_report_uses_whisper_line_numbers(self) -> None:
        """Use Whisper rows, not merged rows, when reporting merge changes."""
        whisper = "First line.\nSecond line."
        merged, decisions = merge(whisper, "Yeah, first line. Second line.")

        report = build_merge_report(decisions, structured_lines(whisper))

        self.assertIn("1. 0001行：插入“Yeah,”", report)
        self.assertEqual(merged.startswith("Yeah"), True)

    def test_align_text_to_reference_lines_uses_whisper_rows(self) -> None:
        """Project target transcript text onto the Whisper line coordinate system."""
        whisper = "Alpha starts here.\nBeta ends here."
        doubao = "Alpha starts here and adds detail. Beta ends here."
        whisper_lines = structured_lines(whisper)

        aligned = align_text_to_reference_lines(whisper, doubao, whisper_lines)

        self.assertEqual(len(aligned), len(whisper_lines))
        self.assertIn("Alpha starts here", aligned[0])
        self.assertIn("Beta ends here", aligned[1])

    def test_structured_lines_move_leading_punctuation_to_previous_row(self) -> None:
        """Keep sentence punctuation at the prior row end, never next row start."""
        lines = structured_lines("I think this is fine\n. Could be an age thing")

        self.assertEqual(lines, ["I think this is fine.", "Could be an age thing"])

    def test_aligned_lines_move_leading_punctuation_to_previous_row(self) -> None:
        """Clean punctuation introduced while projecting target text to reference rows."""
        whisper = "I think this is fine\nCould be an age thing"
        target = "I think this is fine. Could be an age thing"
        aligned = align_text_to_reference_lines(whisper, target, structured_lines(whisper))

        self.assertEqual(aligned, ["I think this is fine.", "Could be an age thing"])

    def test_oral_marker_insertion_still_works(self) -> None:
        """Keep existing filler insertion behavior while adding replacements."""
        merged, decisions = merge("I agree.", "Yeah, I agree.")

        self.assertEqual(merged, "Yeah, I agree.")
        self.assertEqual(len(decisions), 1)
        self.assertEqual(decisions[0].operation, "insert")

    def test_standalone_oral_sentence_keeps_its_punctuation(self) -> None:
        """Keep Doubao punctuation when the inserted oral marker is a sentence."""
        merged, decisions = merge("I agree.", "Yeah. I agree.")

        self.assertEqual(merged, "Yeah. I agree.")
        self.assertEqual(len(decisions), 1)
        self.assertEqual(decisions[0].text, "Yeah.")

    def test_oral_prefixed_content_fragment_is_not_inserted(self) -> None:
        """Do not insert a filler-prefixed content fragment as oral detail."""
        merged, decisions = merge(
            "No one tells you if you follow the wrong process, you're a point of supplier, no one tells you.",
            "No one tells you if you follow the wrong process. Yeah, appoint a supplier. Yeah. No one tells you.",
        )

        self.assertNotIn("Yeah, appoint a point", merged)
        self.assertFalse(any(decision.text == "Yeah, appoint" for decision in decisions))

    def test_lexical_difference_is_reported_without_replacing_whisper(self) -> None:
        """Flag real-word differences as review candidates while keeping Whisper."""
        whisper = "The process is effective."
        doubao = "The procedure is effective."

        merged, decisions = merge(whisper, doubao)
        candidates = find_lexical_candidates(whisper, doubao)

        self.assertEqual(merged, whisper)
        self.assertEqual(decisions, [])
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].whisper_text, "process")
        self.assertEqual(candidates[0].doubao_text, "procedure")

        report = build_lexical_candidate_report(candidates, structured_lines(merged), decisions)
        self.assertIn("共发现1处疑似实词差异", report)
        self.assertIn("Whisper“process”", report)
        self.assertIn("豆包“procedure”", report)

    def test_lexical_candidate_position_uses_whisper_line_number(self) -> None:
        """Store candidate position as the one-based Whisper review line."""
        whisper = "First line.\nThe process is effective."
        doubao = "First line.\nThe procedure is effective."

        candidates = find_lexical_candidates(whisper, doubao, whisper_lines=structured_lines(whisper))

        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].position, 2)
        self.assertEqual(candidates[0].whisper_token_position, 4)

    def test_noisy_lexical_candidates_are_not_direct_replacements(self) -> None:
        """Skip candidate spans that include sentence punctuation or fillers."""
        self.assertEqual(
            find_lexical_candidates(
                "Have you put enough processes in place to mitigate the risk of not achieving your objective?",
                "Have you put enough processes in place to mitigate the risk of not achieving your object? Yeah.",
            ),
            [],
        )
        self.assertEqual(
            find_lexical_candidates(
                "You're a point of supplier.",
                "Yeah, appoint a supplier.",
            ),
            [],
        )

    def test_plural_or_light_morphology_difference_is_not_reported(self) -> None:
        """Do not flag spoken plural or light morphology differences as errors."""
        self.assertEqual(
            find_lexical_candidates(
                "What is internal audits in your own view?",
                "What is internal audit in your own view?",
            ),
            [],
        )
        self.assertEqual(
            find_lexical_candidates(
                "And obviously now with the digital age, you now have IT audits becoming very big.",
                "And obviously now with the digital age, you now have IT audit becoming very big.",
            ),
            [],
        )
        self.assertEqual(
            find_lexical_candidates(
                "Other than the large corporates.",
                "Other than the large corporate.",
            ),
            [],
        )
        self.assertEqual(
            find_lexical_candidates(
                "And then you also have risk-managed assurance audits.",
                "And then you also have risk manage assurance audits.",
            ),
            [],
        )

    def test_contraction_and_spacing_variants_are_not_reported(self) -> None:
        """Do not flag contractions or hyphen spacing variants as word errors."""
        self.assertEqual(
            find_lexical_candidates("So they're able to look at it.", "So they are able to look at it."),
            [],
        )
        self.assertEqual(
            find_lexical_candidates(
                "It is a risk-based plan and a warm-up for audit.",
                "It is a risk based plan and a warm up for audit.",
            ),
            [],
        )


    def test_non_review_variants_are_not_lexical_candidates(self) -> None:
        """Skip numeric, case, and common abbreviation variants."""
        self.assertEqual(find_lexical_candidates("H is 3.", "H is three."), [])
        self.assertEqual(find_lexical_candidates("Press OK now.", "Press okay now."), [])
        self.assertEqual(find_lexical_candidates("No. 3 is correct.", "Number 3 is correct."), [])
        self.assertEqual(find_lexical_candidates("Use lowercase letters.", "Use lower case letters."), [])
        self.assertEqual(find_lexical_candidates("Print abc now.", "Print a, B, c now."), [])
        self.assertEqual(find_lexical_candidates("[INAUDIBLE] OK.", "okay."), [])

    def test_direct_replacements_for_spoken_and_symbol_variants(self) -> None:
        """Automatically apply safe spoken and symbol spelling choices."""
        merged, decisions = merge("We are going to add A + B because it helps.", "We are gonna add A plus B cuz it helps.")

        self.assertIn("We are gonna add A plus B cuz it helps.", merged)
        self.assertEqual([decision.operation for decision in decisions], ["replace", "replace", "replace"])
        self.assertEqual([decision.reason for decision in decisions], ["spoken_variant", "symbol_word", "spoken_variant"])
        self.assertFalse(any(decision.original_text == decision.text for decision in decisions))
        self.assertEqual(find_lexical_candidates("We are going to add A + B because it helps.", "We are gonna add A plus B cuz it helps."), [])

    def test_whisper_square_bracket_markers_are_deleted(self) -> None:
        """Remove Whisper system markers instead of treating them as audio."""
        merged, decisions = merge("[SOUND] So let's start.", "So let's start.")

        self.assertEqual(merged, "So let's start.")
        self.assertEqual(decisions[0].operation, "delete")
        self.assertEqual(decisions[0].original_text, "[SOUND]")

    def test_audio_url_helpers_handle_wav_chunks(self) -> None:
        """Infer WAV format and quote chunk URLs for ASR submission."""
        self.assertEqual(infer_audio_format("https://example.test/chunk.wav?token=1"), "wav")
        self.assertEqual(infer_audio_format("https://example.test/chunk.m4a?token=1"), "mp3")
        self.assertEqual(
            audio_url_from_base("https://example.test", Path("科技 英文.part0001.wav")),
            "https://example.test/%E7%A7%91%E6%8A%80%20%E8%8B%B1%E6%96%87.part0001.wav",
        )

    def test_tunnel_url_recognizes_trycloudflare(self) -> None:
        """Accept Cloudflare Quick Tunnel URLs as public tunnel URLs."""
        self.assertTrue(is_tunnel_url("https://example.trycloudflare.com"))
        self.assertTrue(is_tunnel_url("https://abc.lhr.life"))
        self.assertFalse(is_tunnel_url("https://localhost.run"))

    def test_cloudflared_lookup_checks_user_local_bin(self) -> None:
        """Find a user-local cloudflared binary when PATH omits it."""
        with TemporaryDirectory() as tmp:
            fake_home = Path(tmp)
            fake_binary = fake_home / ".local" / "bin" / "cloudflared"
            fake_binary.parent.mkdir(parents=True)
            fake_binary.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_binary.chmod(0o755)

            with patch("run_workflow.shutil.which", Mock(return_value=None)), patch(
                "run_workflow.Path.home",
                Mock(return_value=fake_home),
            ):
                self.assertEqual(find_cloudflared(), str(fake_binary))

    def test_small_audio_is_not_split(self) -> None:
        """Keep audio untouched when it already fits the configured byte limit."""
        with TemporaryDirectory() as tmp:
            audio_file = Path(tmp) / "sample.mp3"
            audio_file.write_bytes(b"fake mp3")

            self.assertEqual(
                split_audio_for_asr(audio_file, Path(tmp) / "chunks", max_audio_bytes=100, chunk_duration=60),
                [audio_file.resolve()],
            )

    def test_planned_chunk_ranges_prefer_nearby_silence(self) -> None:
        """Move target chunk boundaries to nearby silence points."""
        self.assertEqual(
            planned_chunk_ranges(260, 100, [98, 203], search_window=20, min_chunk_duration=30),
            [(0.0, 98), (98, 203), (203, 260)],
        )

    def test_silence_asr_response_is_empty_success(self) -> None:
        """Treat Volcengine normal-silence chunks as completed empty transcripts."""
        headers = {"X-Api-Status-Code": "20000003", "X-Api-Message": "[Normal silence audio]"}
        body = '{"audio_info":{"duration":3017},"result":{"text":""}}'

        with patch("volcengine_asr.post_json", Mock(return_value=(body, headers))):
            self.assertEqual(poll_result("key", "task", max_attempts=1, interval=0)["result"]["text"], "")

    def test_poll_result_passes_submit_log_id_to_query(self) -> None:
        """Pass X-Tt-Logid back to Volcengine query requests."""
        seen_headers = []

        def fake_post_json(url, headers, body, timeout):
            seen_headers.append(headers)
            return '{"audio_info":{"duration":0},"result":{"utterances":[]}}', {"X-Api-Status-Code": "20000000"}

        with patch("volcengine_asr.post_json", side_effect=fake_post_json):
            poll_result("key", "task", max_attempts=1, interval=0, log_id="log-123")

        self.assertEqual(seen_headers[0]["X-Tt-Logid"], "log-123")

    def test_submit_task_sends_wav_metadata_and_utterances_flag(self) -> None:
        """Submit WAV tasks with metadata that matches the generated chunks."""
        seen_body = {}

        def fake_post_json(url, headers, body, timeout):
            seen_body.update(body)
            return "", {"X-Api-Status-Code": "20000000", "X-Tt-Logid": "log-123"}

        with patch("volcengine_asr.post_json", side_effect=fake_post_json):
            task = submit_task("key", "https://example.test/chunk.wav", "en-US", "wav")

        self.assertEqual(task.log_id, "log-123")
        self.assertEqual(seen_body["audio"]["format"], "wav")
        self.assertEqual(seen_body["audio"]["codec"], "raw")
        self.assertEqual(seen_body["audio"]["rate"], 16000)
        self.assertEqual(seen_body["audio"]["bits"], 16)
        self.assertEqual(seen_body["audio"]["channel"], 1)
        self.assertTrue(seen_body["request"]["show_utterances"])

    def test_format_transcript_falls_back_to_result_text(self) -> None:
        """Use result.text when Volcengine omits utterance details."""
        transcript = format_transcript({"audio_info": {"duration": 1000}, "result": {"text": "hello world"}})

        self.assertIn("音频时长: 1.0s", transcript)
        self.assertIn("hello world", transcript)

    def test_parallel_asr_keeps_chunk_order(self) -> None:
        """Preserve chronological chunk order when ASR tasks finish in parallel."""
        chunks = [Path("part0001.wav"), Path("part0002.wav")]

        def fake_submit(api_key, audio_url, language, audio_format):
            return Path(audio_url).name

        def fake_poll(api_key, task_id, max_attempts, interval, progress_label="", log_id=""):
            return {
                "audio_info": {"duration": 1000},
                "result": {
                    "utterances": [
                        {
                            "additions": {"speaker": "1"},
                            "start_time": 0,
                            "end_time": 1000,
                            "text": task_id,
                        }
                    ]
                },
            }

        with patch("run_workflow.submit_task", side_effect=fake_submit), patch(
            "run_workflow.poll_result",
            side_effect=fake_poll,
        ):
            transcript, raw_results = transcribe_audio_files(
                "key",
                chunks,
                "https://example.test",
                "en-US",
                max_attempts=1,
                interval=0,
                concurrency=2,
                chunk_retries=0,
            )

        self.assertLess(transcript.index("part0001.wav"), transcript.index("part0002.wav"))
        self.assertEqual([item["source_file"] for item in raw_results], ["part0001.wav", "part0002.wav"])

    def test_parallel_asr_retries_failed_chunk(self) -> None:
        """Retry a transient chunk failure before giving up."""
        calls = {"count": 0}

        def fake_poll(api_key, task_id, max_attempts, interval, progress_label="", log_id=""):
            calls["count"] += 1
            if calls["count"] == 1:
                raise RuntimeError("temporary download timeout")
            return {"audio_info": {"duration": 0}, "result": {"utterances": []}}

        with patch("run_workflow.submit_task", Mock(return_value="task")), patch(
            "run_workflow.poll_result",
            side_effect=fake_poll,
        ):
            transcript, raw_results = transcribe_audio_files(
                "key",
                [Path("part0001.wav")],
                "https://example.test",
                "en-US",
                max_attempts=1,
                interval=0,
                concurrency=1,
                chunk_retries=1,
            )

        self.assertIn("音频时长", transcript)
        self.assertEqual(len(raw_results), 1)
        self.assertEqual(calls["count"], 2)

    def test_asr_cache_skips_completed_chunk(self) -> None:
        """Resume ASR from a cached per-chunk result without resubmitting it."""
        with TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            audio_file = Path("part0001.wav")
            cache_path = asr_cache_path(cache_dir, 0, audio_file)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                '{"source_file":"part0001.wav","result":{"audio_info":{"duration":1000},"result":{"text":"cached text"}}}',
                encoding="utf-8",
            )

            with patch("run_workflow.submit_task") as submit_mock:
                transcript, raw_results = transcribe_audio_files(
                    "key",
                    [audio_file],
                    "https://example.test",
                    "en-US",
                    max_attempts=1,
                    interval=0,
                    concurrency=1,
                    chunk_retries=0,
                    cache_dir=cache_dir,
                )

        submit_mock.assert_not_called()
        self.assertIn("cached text", transcript)
        self.assertEqual(raw_results[0]["source_file"], "part0001.wav")

    def test_asr_cache_writes_completed_chunk(self) -> None:
        """Checkpoint a completed ASR chunk immediately after polling."""
        with TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)

            with patch("run_workflow.submit_task", Mock(return_value="task")), patch(
                "run_workflow.poll_result",
                Mock(return_value={"audio_info": {"duration": 1000}, "result": {"text": "fresh text"}}),
            ):
                transcript, _ = transcribe_audio_files(
                    "key",
                    [Path("part0001.wav")],
                    "https://example.test",
                    "en-US",
                    max_attempts=1,
                    interval=0,
                    concurrency=1,
                    chunk_retries=0,
                    cache_dir=cache_dir,
                )

            self.assertIn("fresh text", transcript)
            self.assertTrue(asr_cache_path(cache_dir, 0, Path("part0001.wav")).exists())

    def test_three_column_review_marks_only_merged_source_colors(self) -> None:
        """Use source colors only in Merged, without add/delete/replace classes."""
        html_text = build_three_column_review(
            "demo",
            ["The title is Rob today."],
            ["The name is Bob today."],
            ["The name is Bob."],
            [],
        )

        self.assertIn('class="mark-merged-doubao"', html_text)
        self.assertIn('class="mark-merged-whisper"', html_text)
        for old_class in ["mark-delete", "mark-replace-from", "mark-replace-to", "mark-add", "mark-source"]:
            self.assertNotIn(f'class="{old_class}"', html_text)

    def test_three_column_review_does_not_mark_equal_tokens(self) -> None:
        """Do not color words that match between Doubao, merged, and Whisper."""
        html_text = build_three_column_review(
            "demo",
            ["The name is Bob today."],
            ["The name is Bob today."],
            ["The name is Bob."],
            [],
        )

        self.assertNotIn('<mark class="mark-merged-doubao" title="基于豆包">name</mark>', html_text)
        self.assertNotIn('<mark class="mark-merged-whisper" title="基于Whisper">name</mark>', html_text)
        self.assertIn('<mark class="mark-merged-doubao" title="基于豆包">today</mark>', html_text)

    def test_three_column_review_marks_lexical_candidates_red(self) -> None:
        """Mark review-worthy lexical candidates with the red lexical class."""
        html_text = build_three_column_review(
            "demo",
            structured_lines("Use oranges."),
            structured_lines("Use apples."),
            structured_lines("Use apples."),
            [],
            [
                {
                    "position": 1,
                    "whisper_token_position": 1,
                    "whisper_text": "apples",
                    "doubao_text": "oranges",
                }
            ],
        )

        self.assertIn('class="mark-lexical"', html_text)
        self.assertIn("实词待人工复核", html_text)

    def test_lexical_candidate_marks_do_not_fall_back_to_other_rows(self) -> None:
        """Do not color an unrelated row that happens to contain the same words."""
        html_text = build_three_column_review(
            "demo",
            ["We are gonna now.", "Everything matches here."],
            ["We are going to now.", "Everything matches here."],
            ["We are going to now.", "Everything matches here."],
            [],
            [
                {
                    "position": 2,
                    "whisper_token_position": 5,
                    "whisper_text": "going to",
                    "doubao_text": "gonna",
                }
            ],
        )

        self.assertNotIn('class="mark-lexical"', html_text)

    def test_three_column_review_does_not_mark_single_letter_inside_words(self) -> None:
        """Avoid coloring a single-letter candidate inside unrelated words."""
        html_text = build_three_column_review(
            "demo",
            structured_lines("Let's start today.\nChoose L now."),
            structured_lines("Let's start today.\nChoose elif now."),
            structured_lines("Let's start today.\nChoose elif now."),
            [],
            [
                {
                    "position": 2,
                    "whisper_token_position": 5,
                    "whisper_text": "elif",
                    "doubao_text": "L",
                }
            ],
        )

        self.assertNotIn('<mark class="mark-lexical" title="实词待人工复核">L</mark>et', html_text)
        self.assertIn('Choose <mark class="mark-lexical" title="实词待人工复核">L</mark> now.', html_text)

    def test_preposition_difference_is_lexical_candidate(self) -> None:
        """Review meaning-bearing short preposition differences such as at/of."""
        candidates = find_lexical_candidates("We've got piece at time.", "We've got piece of time.")

        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].whisper_text, "at")
        self.assertEqual(candidates[0].doubao_text, "of")

    def test_leading_insert_expands_candidate_to_sentence_start(self) -> None:
        """Include leading inserted source words when a sentence-start anchor was reused."""
        candidates = find_lexical_candidates("Should we start my kernel?", "I should restart my kernel.")

        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].whisper_text, "Should we start")
        self.assertEqual(candidates[0].doubao_text, "I should restart")
        self.assertTrue(candidates[0].highlight_full_span)

    def test_three_column_review_marks_expanded_candidate_full_span(self) -> None:
        """Mark all candidate text before the shared right-side anchor."""
        candidates = find_lexical_candidates("Should we start my kernel?", "I should restart my kernel.")

        html_text = build_three_column_review(
            "demo",
            ["I should restart my kernel."],
            ["Should we start my kernel?"],
            ["Should we start my kernel?"],
            [],
            candidates,
        )

        self.assertIn('<mark class="mark-lexical" title="实词待人工复核">I should restart</mark> my kernel.', html_text)
        self.assertEqual(html_text.count('<mark class="mark-lexical" title="实词待人工复核">Should we start</mark> my kernel'), 2)

    def test_three_column_review_does_not_red_mark_leading_okay_or_yep(self) -> None:
        """Do not treat ordinary leading Okay/Yep as lexical review marks."""
        html_text = build_three_column_review(
            "demo",
            ["Okay, perfect.", "yep, that works."],
            ["OK, perfect.", "Yep, that works."],
            ["OK, perfect.", "[INAUDIBLE] Yep, that works."],
            [],
        )

        self.assertNotIn('title="豆包行首存疑">Okay</mark>', html_text)
        self.assertNotIn('title="豆包行首存疑">yep</mark>', html_text)

    def test_three_column_review_marks_substantive_doubao_only_text(self) -> None:
        """Highlight omitted Doubao-only content that Whisper missed entirely."""
        html_text = build_three_column_review(
            "demo",
            ["We will finish it. Yeah, you should have this. File. It's part of the zip file you downloaded"],
            ["We will finish it."],
            ["We will finish it."],
            [],
        )

        self.assertIn(
            '<mark class="mark-lexical" title="豆包未采纳内容">Yeah, you should have this. File. It&#x27;s part of the zip file you downloaded</mark>',
            html_text,
        )

    def test_source_only_text_is_inserted_automatically(self) -> None:
        """Insert substantive Doubao-only content without manual review."""
        merged_lines, inserted = apply_source_only_insertions(
            ["We will finish it."],
            ["We will finish it. Yeah, you should have this. File. It's part of the zip file you downloaded"],
        )

        self.assertEqual(
            merged_lines,
            ["We will finish it. Yeah, you should have this. File. It's part of the zip file you downloaded"],
        )
        self.assertEqual(len(inserted), 1)
        self.assertEqual(inserted[0]["position"], 1)
        self.assertEqual(
            inserted[0]["text"],
            "Yeah, you should have this. File. It's part of the zip file you downloaded",
        )

    def test_source_only_insertions_keep_doubao_order_before_next_anchor(self) -> None:
        """Insert missing source-only sentences before the next shared words."""
        merged_lines, inserted = apply_source_only_insertions(
            ["(aud Yeah. How can I ask the user for input?"],
            ["for today? Yeah. All right. Does anyone have a start for me? So how can I ask the user for input?"],
        )

        self.assertEqual(
            merged_lines,
            ["(aud Yeah. All right. Does anyone have a start for me? So How can I ask the user for input?"],
        )
        self.assertEqual(inserted[0]["text"], "All right. Does anyone have a start for me? So")

    def test_short_cross_row_source_only_text_is_inserted_automatically(self) -> None:
        """Insert short missing content split across adjacent Doubao rows."""
        merged_lines, inserted = apply_source_only_insertions(
            [
                "I don't know whether that will change or not.",
                "Could be a confidence or lack of confidence thing.",
            ],
            [
                "I don't know whether that will change. Could be an",
                "age thing, could be a confidence or lack of confidence thing.",
            ],
        )

        self.assertEqual(
            merged_lines,
            [
                "I don't know whether that will change or not. Could be an",
                "age thing, Could be a confidence or lack of confidence thing.",
            ],
        )
        self.assertEqual([item["text"] for item in inserted], ["Could be an", "age thing,"])

    def test_auto_inserted_source_only_text_is_removed_from_candidate_comparison(self) -> None:
        """Do not keep automatically inserted source-only text in lexical candidates."""
        doubao_lines = ["for today? Yeah. All right. Does anyone have a start for me? So how can I ask the user for input?"]
        cleaned = remove_source_only_insertions_for_candidates(
            doubao_lines,
            [{"position": 1, "text": "All right. Does anyone have a start for me? So"}],
        )

        self.assertEqual(cleaned, ["for today? Yeah. how can I ask the user for input?"])
        candidates = find_lexical_candidates("(aud Yeah. How can I ask the user for input?", cleaned[0])
        self.assertFalse(any("All right" in candidate.doubao_text for candidate in candidates))

    def test_auto_inserted_leading_source_only_text_is_removed_from_special_candidates(self) -> None:
        """Do not keep an auto-inserted one-word oral fragment as a special candidate."""
        cleaned = remove_source_only_insertions_for_candidates(
            ["right? And then down here."],
            [{"position": 1, "text": "right"}],
        )

        candidates = find_special_review_candidates(["And then down here."], cleaned)

        self.assertEqual(candidates, [])

    def test_apply_candidate_decisions_can_insert_source_only_text(self) -> None:
        """Accepting an insert candidate appends missing Doubao content."""
        candidates = [
            {
                "id": 1,
                "position": 1,
                "whisper_token_position": len(tokenize("We will finish it.")),
                "whisper_text": "",
                "doubao_text": "Yeah, you should have this.",
                "operation": "insert_after",
            }
        ]

        final_text, applied, failed = apply_candidate_decisions("We will finish it.", candidates, {1})

        self.assertEqual(final_text, "We will finish it. Yeah, you should have this.")
        self.assertEqual(len(applied), 1)
        self.assertEqual(failed, [])

    def test_special_red_marks_become_candidates(self) -> None:
        """Keep right-drift and inaudible-question marks in candidate review."""
        candidates = find_special_review_candidates(
            ["And then down here.", "[ Inaudible Question ] Yep."],
            ["right? And then down here.", "Yep,"],
        )

        self.assertEqual([candidate.operation for candidate in candidates], ["insert_at", "insert_at"])
        self.assertEqual(candidates[0].doubao_text, "right")
        self.assertEqual(candidates[1].whisper_text, "[ Inaudible Question ]")

    def test_apply_candidate_decisions_can_insert_at_source_position(self) -> None:
        """Accepting an insert_at candidate inserts near the target row start."""
        candidates = [
            {
                "id": 1,
                "position": 1,
                "whisper_token_position": 0,
                "whisper_text": "",
                "doubao_text": "right",
                "operation": "insert_at",
            }
        ]

        final_text, applied, failed = apply_candidate_decisions("And then down here.", candidates, {1})

        self.assertEqual(final_text, "right And then down here.")
        self.assertEqual(len(applied), 1)
        self.assertEqual(failed, [])

    def test_three_column_review_marks_inaudible_question_rows(self) -> None:
        """Highlight all columns when Whisper contains an inaudible question."""
        html_text = build_three_column_review(
            "demo",
            ["Yep,"],
            ["Yep."],
            ["[ Inaudible Question ] Yep."],
            [],
        )

        self.assertIn('title="问题内容缺失">[ Inaudible Question ]</mark>', html_text)
        self.assertIn('title="问题内容缺失">Yep</mark>,', html_text)
        self.assertIn('title="问题内容缺失">Yep</mark>.', html_text)

    def test_candidate_review_html_contains_manual_replacement_control(self) -> None:
        """Expose a manual replacement field in the candidate review page."""
        with TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            stem = "demo"
            (output_dir / f"{stem}.merged_draft.txt").write_text("I like apples today.\n", encoding="utf-8")
            (output_dir / f"{stem}.lexical_candidates.json").write_text(
                json.dumps(
                    [
                        {
                            "position": 1,
                            "whisper_token_position": 2,
                            "whisper_text": "apples",
                            "doubao_text": "oranges",
                            "judgment": "review",
                            "confidence": 0.5,
                        }
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            html_text = build_candidate_review_html(output_dir, stem, served=True)

        self.assertIn('class="manual"', html_text)
        self.assertIn("人工填写候选替换文本", html_text)
        self.assertIn('class="line-manual"', html_text)
        self.assertIn("人工填写整句替换", html_text)
        self.assertIn("replacements", html_text)
        self.assertIn("line_replacements", html_text)

    def test_static_candidate_review_apply_button_copies_json_instead_of_disabling(self) -> None:
        """Static review pages should guide JSON handoff instead of showing a dead button."""
        with TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            stem = "demo"
            (output_dir / f"{stem}.merged_draft.txt").write_text("I like apples today.\n", encoding="utf-8")
            (output_dir / f"{stem}.lexical_candidates.json").write_text(
                json.dumps(
                    [
                        {
                            "position": 1,
                            "whisper_token_position": 2,
                            "whisper_text": "apples",
                            "doubao_text": "oranges",
                            "judgment": "review",
                            "confidence": 0.5,
                        }
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            html_text = build_candidate_review_html(output_dir, stem, served=False)

        self.assertIn("复制 JSON 后生成最终报告", html_text)
        self.assertNotIn('id="apply" class="primary" disabled', html_text)
        self.assertIn("静态文件不能直接写最终报告", html_text)
        self.assertIn("--apply-decisions", html_text)

    def test_candidate_review_html_uses_aligned_three_column_context(self) -> None:
        """Show candidate context from current aligned structured outputs."""
        with TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            stem = "demo"
            (output_dir / f"{stem}.merged_draft.txt").write_text("Plain merged should not be the context.\n", encoding="utf-8")
            (output_dir / f"{stem}.whisper.structured.txt").write_text("0001\tWhisper row one.\n0002\tWhisper apples row.\n", encoding="utf-8")
            (output_dir / f"{stem}.merged_draft.structured.txt").write_text("0001\tMerged row one.\n0002\tMerged apples row.\n", encoding="utf-8")
            (output_dir / f"{stem}.doubao.structured.txt").write_text("0001\tDoubao row one.\n0002\tDoubao oranges row.\n", encoding="utf-8")
            (output_dir / f"{stem}.lexical_candidates.json").write_text(
                json.dumps(
                    [
                        {
                            "position": 2,
                            "whisper_token_position": 3,
                            "whisper_text": "apples",
                            "doubao_text": "oranges",
                            "judgment": "review",
                            "confidence": 0.5,
                        }
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            html_text = build_candidate_review_html(output_dir, stem, served=True)

        self.assertIn("三栏上下文第 0002 行", html_text)
        self.assertIn("0002\tWhisper apples row.", html_text)
        self.assertIn("0002\tMerged apples row.", html_text)
        self.assertIn("0002\tDoubao oranges row.", html_text)
        self.assertNotIn("Plain merged should not be the context", html_text)

    def test_apply_candidate_decisions_prefers_manual_replacement(self) -> None:
        """Use human-entered text when both ASR candidates are wrong."""
        candidates = [
            {
                "id": 1,
                "position": 1,
                "whisper_token_position": 2,
                "whisper_text": "apples",
                "doubao_text": "oranges",
            }
        ]

        final_text, applied, failed = apply_candidate_decisions("I like apples today.", candidates, {1}, {1: "pears"})

        self.assertEqual(final_text, "I like pears today.")
        self.assertEqual(failed, [])
        self.assertEqual(applied[0]["manual_replacement_text"], "pears")

    def test_apply_candidate_decisions_prefers_manual_line_replacement(self) -> None:
        """Allow human-entered full-line text when neighboring words are wrong too."""
        candidates = [
            {
                "id": 1,
                "position": 2,
                "whisper_token_position": 6,
                "whisper_text": "at",
                "doubao_text": "of",
            }
        ]
        merged = "Before this sentence. So if piece at time is 22 and 8. After this sentence."

        final_text, applied, failed = apply_candidate_decisions(
            merged,
            candidates,
            {1},
            {},
            {1: "So if p-set time is 22 and 8."},
        )

        self.assertEqual(final_text, "Before this sentence. So if p-set time is 22 and 8. After this sentence.")
        self.assertEqual(failed, [])
        self.assertEqual(applied[0]["manual_line_replacement_text"], "So if p-set time is 22 and 8.")
        self.assertEqual(applied[0]["applied_original_text"], "So if piece at time is 22 and 8.")

    def test_apply_and_write_outputs_saves_manual_replacements(self) -> None:
        """Persist manual replacements beside the selected candidate ids."""
        with TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            stem = "demo"
            (output_dir / f"{stem}.merged_draft.txt").write_text("I like apples today.\n", encoding="utf-8")
            (output_dir / f"{stem}.lexical_candidates.json").write_text(
                json.dumps(
                    [
                        {
                            "position": 1,
                            "whisper_token_position": 2,
                            "whisper_text": "apples",
                            "doubao_text": "oranges",
                            "judgment": "review",
                            "confidence": 0.5,
                        }
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            result = apply_and_write_outputs(output_dir, stem, {1}, {1: "pears"})
            decisions = json.loads((output_dir / f"{stem}.candidate_decisions.json").read_text(encoding="utf-8"))
            final_text = (output_dir / f"{stem}.final_draft.txt").read_text(encoding="utf-8")

        self.assertEqual(result["applied"], 1)
        self.assertEqual(decisions["replacements"], {"1": "pears"})
        self.assertEqual(decisions["line_replacements"], {})
        self.assertIn("I like pears today.", final_text)

    def test_apply_and_write_outputs_saves_manual_line_replacements(self) -> None:
        """Persist manual full-line replacements beside the selected candidate ids."""
        with TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            stem = "demo"
            (output_dir / f"{stem}.merged_draft.txt").write_text(
                "Before this sentence. So if piece at time is 22 and 8. After this sentence.\n",
                encoding="utf-8",
            )
            (output_dir / f"{stem}.lexical_candidates.json").write_text(
                json.dumps(
                    [
                        {
                            "position": 2,
                            "whisper_token_position": 6,
                            "whisper_text": "at",
                            "doubao_text": "of",
                            "judgment": "review",
                            "confidence": 0.5,
                        }
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            result = apply_and_write_outputs(output_dir, stem, {1}, {}, {1: "So if p-set time is 22 and 8."})
            decisions = json.loads((output_dir / f"{stem}.candidate_decisions.json").read_text(encoding="utf-8"))
            final_text = (output_dir / f"{stem}.final_draft.txt").read_text(encoding="utf-8")
            training_jsonl_exists = (output_dir / f"{stem}.review_training.jsonl").exists()
            training_summary_exists = (output_dir / f"{stem}.review_training_summary.json").exists()

        self.assertEqual(result["applied"], 1)
        self.assertEqual(decisions["line_replacements"], {"1": "So if p-set time is 22 and 8."})
        self.assertIn("So if p-set time is 22 and 8.", final_text)
        self.assertTrue(training_jsonl_exists)
        self.assertTrue(training_summary_exists)
        self.assertTrue(result["training_jsonl"].endswith(f"{stem}.review_training.jsonl"))

    def test_apply_and_write_outputs_uses_aligned_merged_rows_for_line_replacements(self) -> None:
        """Apply manual line replacements using review row numbers, not re-split text."""
        with TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            stem = "demo"
            (output_dir / f"{stem}.merged_draft.txt").write_text(
                "First row. Second row needs fixing.\n",
                encoding="utf-8",
            )
            (output_dir / f"{stem}.merged_draft.structured.txt").write_text(
                "0001\tFirst row.\n0002\tSecond row needs fixing.\n",
                encoding="utf-8",
            )
            (output_dir / f"{stem}.lexical_candidates.json").write_text(
                json.dumps(
                    [
                        {
                            "position": 2,
                            "whisper_token_position": 3,
                            "whisper_text": "needs",
                            "doubao_text": "is",
                            "judgment": "review",
                            "confidence": 0.5,
                        }
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            result = apply_and_write_outputs(output_dir, stem, {1}, {}, {1: "Second row is fixed."})
            final_text = (output_dir / f"{stem}.final_draft.txt").read_text(encoding="utf-8")

        self.assertEqual(result["applied"], 1)
        self.assertEqual(result["failed"], 0)
        self.assertIn("Second row is fixed.", final_text)

    def test_apply_candidate_decisions_treats_same_line_fragments_as_covered(self) -> None:
        """Do not fail later fragment candidates after a same-row manual line replacement."""
        candidates = [
            {
                "id": 1,
                "position": 1,
                "whisper_token_position": 1,
                "whisper_text": "old",
                "doubao_text": "new",
                "judgment": "review",
                "confidence": 0.5,
            },
            {
                "id": 2,
                "position": 1,
                "whisper_token_position": 3,
                "whisper_text": "word",
                "doubao_text": "term",
                "judgment": "review",
                "confidence": 0.5,
            },
        ]

        final_text, applied, failed = apply_candidate_decisions(
            "An old word.",
            candidates,
            {1, 2},
            {},
            {1: "A new term.", 2: "A new term."},
            merged_lines=["An old word."],
        )

        self.assertEqual(final_text, "A new term.")
        self.assertEqual(len(applied), 2)
        self.assertTrue(applied[1]["covered_by_line_replacement"])
        self.assertEqual(failed, [])

    def test_apply_and_write_outputs_records_review_training_data(self) -> None:
        """Write one labeled training row for every reviewed candidate."""
        with TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            stem = "demo"
            (output_dir / f"{stem}.merged_draft.txt").write_text("I like apples today. Use piece at time.\n", encoding="utf-8")
            (output_dir / f"{stem}.whisper.structured.txt").write_text("0001\tI like apples today.\n0002\tUse piece at time.\n", encoding="utf-8")
            (output_dir / f"{stem}.merged_draft.structured.txt").write_text("0001\tI like apples today.\n0002\tUse piece at time.\n", encoding="utf-8")
            (output_dir / f"{stem}.doubao.structured.txt").write_text("0001\tI like oranges today.\n0002\tUse piece of time.\n", encoding="utf-8")
            (output_dir / f"{stem}.lexical_candidates.json").write_text(
                json.dumps(
                    [
                        {
                            "position": 1,
                            "whisper_token_position": 2,
                            "whisper_text": "apples",
                            "doubao_text": "oranges",
                            "judgment": "review fruit",
                            "confidence": 0.55,
                        },
                        {
                            "position": 2,
                            "whisper_token_position": 7,
                            "whisper_text": "at",
                            "doubao_text": "of",
                            "judgment": "review preposition",
                            "confidence": 0.40,
                        },
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            apply_and_write_outputs(output_dir, stem, {1}, {1: "pears"})
            rows = [
                json.loads(line)
                for line in (output_dir / f"{stem}.review_training.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            summary = json.loads((output_dir / f"{stem}.review_training_summary.json").read_text(encoding="utf-8"))
            global_jsonl_exists = (output_dir / "review_training.jsonl").exists()
            global_summary_exists = (output_dir / "review_training_summary.json").exists()

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["decision"], "manual_fragment")
        self.assertEqual(rows[0]["manual_replacement"], "pears")
        self.assertEqual(rows[1]["decision"], "reject")
        self.assertEqual(summary["total"], 2)
        self.assertEqual(summary["accepted"], 1)
        self.assertEqual(summary["by_confidence"]["0.55"]["accept_rate"], 1.0)
        self.assertTrue(global_jsonl_exists)
        self.assertTrue(global_summary_exists)

    def test_global_review_training_data_is_upserted_by_stem(self) -> None:
        """Keep one shared training file while replacing reruns for the same stem."""
        with TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            stem = "demo"
            (output_dir / f"{stem}.merged_draft.txt").write_text("I like apples today.\n", encoding="utf-8")
            (output_dir / f"{stem}.lexical_candidates.json").write_text(
                json.dumps(
                    [
                        {
                            "position": 1,
                            "whisper_token_position": 2,
                            "whisper_text": "apples",
                            "doubao_text": "oranges",
                            "judgment": "review",
                            "confidence": 0.5,
                        }
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            apply_and_write_outputs(output_dir, stem, {1})
            apply_and_write_outputs(output_dir, stem, set())
            rows = [
                json.loads(line)
                for line in (output_dir / "review_training.jsonl").read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["stem"], stem)
        self.assertEqual(rows[0]["decision"], "reject")

    def test_auto_storage_prefers_configured_backends(self) -> None:
        """Use R2, GitHub Release, GitHub git, cloudflared, then localhost.run."""
        r2_config = R2Config(
            account_id="account",
            access_key_id="access",
            secret_access_key="secret",
            bucket="bucket",
        )
        github_release_config = GitHubReleaseConfig(repo="owner/repo", token="token")
        github_git_config = GitHubGitConfig(repo="owner/repo")

        self.assertEqual(select_storage_backend("auto", r2_config, github_release_config), "r2")
        self.assertEqual(select_storage_backend("auto", None, github_release_config), "github-release")
        self.assertEqual(
            select_storage_backend("auto", None, None, github_git_config=github_git_config),
            "github-git",
        )
        self.assertEqual(
            select_storage_backend("auto", None, None, "/usr/local/bin/cloudflared"),
            "cloudflare-tunnel",
        )
        self.assertEqual(select_storage_backend("auto", None), "tunnel")
        with self.assertRaisesRegex(RuntimeError, "Missing R2 configuration"):
            select_storage_backend("r2", None)
        with self.assertRaisesRegex(RuntimeError, "Missing GitHub Release configuration"):
            select_storage_backend("github-release", None)
        with self.assertRaisesRegex(RuntimeError, "Missing GitHub git configuration"):
            select_storage_backend("github-git", None)
        with self.assertRaisesRegex(RuntimeError, "Missing cloudflared"):
            select_storage_backend("cloudflare-tunnel", None, None)
        self.assertEqual(select_storage_backend("release", None, github_release_config), "github-release")
        self.assertEqual(select_storage_backend("github-ssh", None, github_git_config=github_git_config), "github-git")

    def test_github_release_asset_name_keeps_audio_name_and_removes_slashes(self) -> None:
        """Build readable release asset names without path separators in the prefix."""
        self.assertEqual(
            release_asset_name("speech/workflow", "run123", Path("sample session.part0001.wav")),
            "speech-workflow-run123-sample session.part0001.wav",
        )

    def test_github_git_repo_and_raw_url_helpers(self) -> None:
        """Normalize GitHub repo forms and quote raw URLs for ASR download."""
        self.assertEqual(repo_slug("git@github.com:owner/repo.git"), "owner/repo")
        self.assertEqual(repo_ssh_url("https://github.com/owner/repo.git"), "git@github.com:owner/repo.git")
        self.assertEqual(safe_branch_prefix("workflow/audio temp"), "workflow-audio-temp")
        self.assertEqual(
            raw_github_url("owner/repo", "branch-1", Path("workflow/sample session.part0001.wav")),
            "https://raw.githubusercontent.com/owner/repo/branch-1/workflow/sample%20session.part0001.wav",
        )

    def test_r2_presigned_get_url_is_temporary_and_secret_free(self) -> None:
        """Generate an R2 GET URL without exposing the secret key."""
        config = R2Config(
            account_id="abc123",
            access_key_id="access-key",
            secret_access_key="secret-key",
            bucket="audio-bucket",
            presigned_url_expires=3600,
        )
        key = object_key("prefix", "run", Path("科技 英文.part0001.wav"))

        url = presigned_get_url(config, key)

        self.assertTrue(url.startswith("https://abc123.r2.cloudflarestorage.com/audio-bucket/"))
        self.assertIn("X-Amz-Algorithm=AWS4-HMAC-SHA256", url)
        self.assertIn("X-Amz-Expires=3600", url)
        self.assertIn("%E7%A7%91%E6%8A%80%20%E8%8B%B1%E6%96%87.part0001.wav", url)
        self.assertNotIn("secret-key", url)


if __name__ == "__main__":
    unittest.main()
