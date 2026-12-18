"""Unit tests for adapters and orchestrator review loops (stdlib unittest only)."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import adapters
import orchestrator

SCHEMA = orchestrator.VERDICT_SCHEMA
DONE = {"status": "done", "summary": "done", "questions": []}


class AdapterTests(unittest.TestCase):
    def test_agent_choice_parse(self) -> None:
        self.assertEqual(adapters.AgentChoice.parse("antigravity"), adapters.AgentChoice("agy", None))
        self.assertEqual(
            adapters.AgentChoice.parse("claude:opus"), adapters.AgentChoice("claude", "opus")
        )
        self.assertEqual(
            adapters.AgentChoice.parse("codex:qwen:32b"), adapters.AgentChoice("codex", "qwen:32b")
        )
        # Arbitrary model IDs containing @ or @effort= pass through verbatim
        for raw_model in (
            "claude-sonnet-4-5@20250929",
            "custom-model@effort=high",
            "custom-model@effort=preview",
        ):
            self.assertEqual(
                adapters.AgentChoice.parse(f"codex:{raw_model}"),
                adapters.AgentChoice("codex", raw_model, None),
            )
            self.assertEqual(
                adapters.AgentChoice.parse(f"codex:{raw_model}", effort="HIGH"),
                adapters.AgentChoice("codex", raw_model, "high"),
            )
        self.assertEqual(
            adapters.AgentChoice.parse("claude", effort="HIGH"),
            adapters.AgentChoice("claude", None, "high"),
        )
        self.assertEqual(adapters.AgentChoice("claude", "sonnet", "high").label(), "claude:sonnet")
        self.assertEqual(adapters.AgentChoice("claude", None, "high").label(), "claude")
        self.assertTrue(
            adapters.AgentChoice("claude", "sonnet", "high").same_session_target(
                adapters.AgentChoice("claude", "sonnet", "low")
            )
        )
        self.assertFalse(
            adapters.AgentChoice("claude", "sonnet", "high").same_session_target(
                adapters.AgentChoice("claude", "opus", "high")
            )
        )
        with self.assertRaises(ValueError):
            adapters.AgentChoice.parse("unknown-agent")
        for agent_raw, bad_effort in (
            ("claude:sonnet", ""),
            ("claude:sonnet", "ultra"),
            ("codex", "max"),
        ):
            with self.assertRaises(ValueError):
                adapters.AgentChoice.parse(agent_raw, effort=bad_effort)

    def test_build_commands_forward_effort(self) -> None:
        cmd_c, _ = adapters._build_command(
            adapters.AgentChoice("claude", "sonnet", "high"), "code", "work", None, None, 60, None
        )
        self.assertEqual(cmd_c[cmd_c.index("--model") + 1], "sonnet")
        self.assertEqual(cmd_c[cmd_c.index("--effort") + 1], "high")

        cmd_a, _ = adapters._build_command(
            adapters.AgentChoice("agy", "gemini-4-neon", "high"), "review", "check", SCHEMA, None, 60, None
        )
        self.assertEqual(cmd_a[cmd_a.index("--model") + 1], "gemini-4-neon")
        self.assertEqual(cmd_a[cmd_a.index("--effort") + 1], "high")

        cmd_x, _ = adapters._build_command(
            adapters.AgentChoice("codex", "gpt-6.2-sol", "high"),
            "review",
            "check",
            SCHEMA,
            None,
            60,
            Path("out.txt"),
        )
        self.assertEqual(cmd_x[cmd_x.index("-m") + 1], "gpt-6.2-sol")
        self.assertEqual(cmd_x[cmd_x.index("-c") + 1], "model_reasoning_effort=high")

        cmd_xr, _ = adapters._build_command(
            adapters.AgentChoice("codex", "gpt-6.2-sol", "high"),
            "code",
            "fix",
            None,
            "thr-9",
            60,
            Path("out.txt"),
        )
        self.assertEqual(cmd_xr[cmd_xr.index("-c") + 1], "model_reasoning_effort=high")

    def test_default_max_rounds_is_six(self) -> None:
        parser = orchestrator.build_parser()
        self.assertEqual(parser.parse_args(["code", "task"]).max_rounds, 6)
        self.assertEqual(parser.parse_args(["spec", "task", "--out", "s.md"]).max_rounds, 6)

    def test_build_commands_enforce_read_only_for_review(self) -> None:
        cmd_c, stdin_c = adapters._build_command(
            adapters.AgentChoice("claude", "sonnet"), "review", "check", SCHEMA, None, 60, None
        )
        self.assertIn("--permission-mode", cmd_c)
        self.assertEqual(cmd_c[cmd_c.index("--permission-mode") + 1], "plan")
        self.assertIn("--json-schema", cmd_c)
        self.assertEqual(stdin_c, "check")

        cmd_a, stdin_a = adapters._build_command(
            adapters.AgentChoice("agy"), "review", "check", SCHEMA, None, 90, None
        )
        self.assertEqual(cmd_a[cmd_a.index("--mode") + 1], "plan")
        self.assertEqual(cmd_a[cmd_a.index("--json-schema") + 1], str(SCHEMA))
        self.assertIsNone(stdin_a)

        out_file = Path("fake-out.txt")
        cmd_x, stdin_x = adapters._build_command(
            adapters.AgentChoice("codex"), "review", "check", SCHEMA, None, 60, out_file
        )
        self.assertEqual(cmd_x[:4], ["codex", "exec", "-s", "read-only"])
        self.assertEqual(cmd_x[cmd_x.index("--output-schema") + 1], str(SCHEMA))
        self.assertEqual(cmd_x[-1], "-")
        self.assertEqual(stdin_x, "check")

        # Resume for codex must use `codex exec resume <id>` without `-s` or `--add-dir`
        cmd_xr, _ = adapters._build_command(
            adapters.AgentChoice("codex"),
            "code",
            "fix it",
            None,
            "thr-123",
            60,
            out_file,
            extra_dirs=(Path("shared"),),
        )
        self.assertEqual(cmd_xr[:4], ["codex", "exec", "resume", "thr-123"])
        self.assertNotIn("-s", cmd_xr)
        self.assertNotIn("--add-dir", cmd_xr)
        self.assertNotIn('sandbox_mode="read-only"', cmd_xr)

        # Resuming a review session preserves read-only flags and verdict schema
        cmd_cr, _ = adapters._build_command(
            adapters.AgentChoice("claude"), "review", "re-check", SCHEMA, "rev-c1", 60, None
        )
        self.assertEqual(cmd_cr[cmd_cr.index("--permission-mode") + 1], "plan")
        self.assertEqual(cmd_cr[cmd_cr.index("--resume") + 1], "rev-c1")
        self.assertIn("--json-schema", cmd_cr)

        cmd_ar, _ = adapters._build_command(
            adapters.AgentChoice("agy"), "review", "re-check", SCHEMA, "rev-a1", 60, None
        )
        self.assertEqual(cmd_ar[cmd_ar.index("--mode") + 1], "plan")
        self.assertEqual(cmd_ar[cmd_ar.index("--resume") + 1], "rev-a1")
        self.assertEqual(cmd_ar[cmd_ar.index("--json-schema") + 1], str(SCHEMA))

        cmd_xrev, _ = adapters._build_command(
            adapters.AgentChoice("codex", None, "high"), "review", "re-check", SCHEMA, "rev-x1", 60, out_file
        )
        self.assertEqual(cmd_xrev[:4], ["codex", "exec", "resume", "rev-x1"])
        self.assertEqual(cmd_xrev[cmd_xrev.index("--output-schema") + 1], str(SCHEMA))
        self.assertNotIn("-s", cmd_xrev)
        c_values = [cmd_xrev[i + 1] for i, tok in enumerate(cmd_xrev) if tok == "-c"]
        self.assertIn('sandbox_mode="read-only"', c_values)
        self.assertIn("model_reasoning_effort=high", c_values)

    def test_extra_dirs_forwarded_safely(self) -> None:
        extras = (Path("lib-a"), Path("lib-b"))
        cmd_c, _ = adapters._build_command(
            adapters.AgentChoice("claude"), "review", "check", SCHEMA, None, 60, None, extras
        )
        self.assertEqual(cmd_c.count("--add-dir"), 2)

        cmd_a, _ = adapters._build_command(
            adapters.AgentChoice("agy"), "code", "build", None, None, 60, None, extras
        )
        self.assertEqual(cmd_a.count("--add-dir"), 2)

        # codex gets --add-dir on write roles, omitted on read-only review
        cmd_xw, _ = adapters._build_command(
            adapters.AgentChoice("codex"), "code", "build", None, None, 60, Path("out.txt"), extras
        )
        self.assertEqual(cmd_xw.count("--add-dir"), 2)
        cmd_xr, _ = adapters._build_command(
            adapters.AgentChoice("codex"), "review", "check", SCHEMA, None, 60, Path("out.txt"), extras
        )
        self.assertNotIn("--add-dir", cmd_xr)

    def test_parse_output_and_verdict_normalization(self) -> None:
        # claude structured_output
        claude_stdout = json.dumps(
            {
                "session_id": "sess-1",
                "structured_output": {
                    "approved": True,
                    "summary": "Looks solid",
                    "blocking": [],
                    "non_blocking": ["minor wording"],
                },
            }
        )
        _, structured, sid = adapters._parse_output("claude", claude_stdout, None, True)
        self.assertEqual(sid, "sess-1")
        verdict = adapters.parse_verdict(
            adapters.RunResult("claude", [], 0, 1.0, "", structured=structured, session_id=sid)
        )
        self.assertTrue(verdict["approved"])

        # agy conversation_id + fenced JSON fallback + contradictory approved=True with blocking
        agy_stdout = json.dumps(
            {
                "conversation_id": "conv-9",
                "result": '```json\n{"approved": true, "summary": "oops", "blocking": [{"location": "a.py:1", "issue": "bug", "suggested_fix": "fix"}], "non_blocking": []}\n```',
            }
        )
        text, structured, cid = adapters._parse_output("agy", agy_stdout, None, True)
        self.assertEqual(cid, "conv-9")
        verdict = adapters.parse_verdict(
            adapters.RunResult("agy", [], 0, 1.0, text, structured=structured, session_id=cid)
        )
        self.assertFalse(verdict["approved"])
        self.assertEqual(len(verdict["blocking"]), 1)

        # codex JSONL thread_id + -o last message
        codex_stdout = "\n".join(
            [
                json.dumps({"type": "thread.started", "thread_id": "th-42"}),
                json.dumps({"type": "turn.completed"}),
            ]
        )
        codex_msg = json.dumps(
            {"approved": False, "summary": "missing test", "blocking": [], "non_blocking": ["add test"]}
        )
        _, structured, tid = adapters._parse_output("codex", codex_stdout, codex_msg, True)
        self.assertEqual(tid, "th-42")
        self.assertFalse(structured["approved"])

        # malformed output raises loudly
        with self.assertRaises(RuntimeError):
            adapters.parse_verdict(adapters.RunResult("claude", [], 0, 0.1, "LGTM!"))

        # non_blocking must be a list (reject null and string)
        for bad_nb in (None, "a string nit", 123):
            with self.assertRaises(RuntimeError):
                adapters.parse_verdict(
                    adapters.RunResult(
                        "claude",
                        [],
                        0,
                        0.1,
                        "",
                        structured={"approved": True, "summary": "ok", "blocking": [], "non_blocking": bad_nb},
                    )
                )

    def test_codex_non_git_passes_skip_check_and_keeps_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            non_git = Path(tmp)
            res = adapters.run_agent(
                adapters.AgentChoice("codex"),
                "review",
                "review files",
                non_git,
                schema_path=SCHEMA,
                dry_run=True,
            )
            self.assertIn("--skip-git-repo-check", res.cmd)
            self.assertEqual(res.cmd[res.cmd.index("-s") + 1], "read-only")

    def test_agy_rejects_oversized_prompt_before_spawn(self) -> None:
        huge = "x" * (adapters.MAX_AGY_PROMPT_BYTES + 1)
        with self.assertRaises(ValueError):
            adapters._build_command(
                adapters.AgentChoice("agy"), "spec", huge, None, None, 60, None
            )

    def test_parse_turn_validation_and_normalization(self) -> None:
        # Non-empty questions forces needs_human even if model wrote status='done'
        turn = adapters.parse_turn(
            adapters.RunResult(
                "claude",
                [],
                0,
                0.1,
                "",
                structured={"status": "done", "summary": "Need choice", "questions": ["JWT or cookies?"]},
            )
        )
        self.assertEqual(turn["status"], "needs_human")
        self.assertEqual(turn["questions"], ["JWT or cookies?"])

        # Invalid status, non-list/non-string questions, non-string summary, or empty needs_human raise loudly
        for bad in (
            {"status": "maybe", "summary": "", "questions": []},
            {"status": "needs_human", "summary": "", "questions": "not a list"},
            {"status": "needs_human", "summary": "", "questions": None},
            {"status": "needs_human", "summary": "", "questions": []},
            {"status": "needs_human", "summary": "   ", "questions": ["  "]},
            {"status": "needs_human", "summary": "Need info", "questions": [None]},
            {"status": "needs_human", "summary": "Need info", "questions": [123]},
            {"status": "needs_human", "summary": None, "questions": ["Valid?"]},
        ):
            with self.assertRaises(RuntimeError):
                adapters.parse_turn(adapters.RunResult("claude", [], 0, 0.1, "", structured=bad))

    def test_usage_limit_error_detection(self) -> None:
        for msg in (
            "You've hit your limit for Claude usage. Resets at 5pm.",
            "Error: insufficient_quota - exceeded your current quota",
            "API error: RESOURCE_EXHAUSTED (status: 429)",
            "429 Too Many Requests: rate limit reached",
            "Out of credits on this account",
        ):
            self.assertTrue(adapters.is_usage_limit_error(msg), msg)
        for normal in (
            "SyntaxError: invalid syntax on line 429",
            "AssertionError: expected 1 == 2",
            "FileNotFoundError: missing spec.md",
        ):
            self.assertFalse(adapters.is_usage_limit_error(normal), normal)

    def test_session_not_found_error_detection(self) -> None:
        for msg in (
            "codex exited 1 during review step: Error: no rollout found for thread 0195abc",
            "No recorded session found",
            "claude exited 1 during review step: No conversation found with session ID: s-1",
            "agy exited 1 during review step: conversation 'conv-9' does not exist",
            "Invalid session ID: rev-9",
        ):
            self.assertTrue(adapters.is_session_not_found_error(msg), msg)
        for normal in (
            "FileNotFoundError: missing spec.md",
            "CLI binary 'codex' not found on PATH",
            "Error: Not logged in",
            "429 Too Many Requests: rate limit reached",
            "codex timed out after 600s during review step",
        ):
            self.assertFalse(adapters.is_session_not_found_error(normal), normal)

    def test_process_group_alive_ignores_zombies_and_handles_comm_parentheses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_proc = Path(tmp)
            # Zombie process whose comm contains spaces and parentheses in pgid 4242
            (fake_proc / "4242").mkdir()
            (fake_proc / "4242" / "stat").write_text("4242 (my (app) v1) Z 1 4242 4242 0\n", encoding="utf-8")
            # Unrelated live process in another pgid
            (fake_proc / "9999").mkdir()
            (fake_proc / "9999" / "stat").write_text("9999 (python3) S 1 9999 9999 0\n", encoding="utf-8")

            with mock.patch("adapters.os.killpg", return_value=None):
                with mock.patch("adapters._PROC_DIR", fake_proc):
                    self.assertFalse(adapters._process_group_alive(4242))

                # Leader thread is zombie (Z), but a sibling worker thread under task/ is still alive (S)
                (fake_proc / "4242" / "task" / "4242").mkdir(parents=True)
                (fake_proc / "4242" / "task" / "4242" / "stat").write_text(
                    "4242 (my (app) v1) Z 1 4242 4242 0\n", encoding="utf-8"
                )
                (fake_proc / "4242" / "task" / "4245").mkdir(parents=True)
                (fake_proc / "4242" / "task" / "4245" / "stat").write_text(
                    "4245 (worker) S 1 4242 4242 0\n", encoding="utf-8"
                )
                with mock.patch("adapters._PROC_DIR", fake_proc):
                    self.assertTrue(adapters._process_group_alive(4242))

                # Once worker thread also exits (Z), group is no longer alive
                (fake_proc / "4242" / "task" / "4245" / "stat").write_text(
                    "4245 (worker) Z 1 4242 4242 0\n", encoding="utf-8"
                )
                with mock.patch("adapters._PROC_DIR", fake_proc):
                    self.assertFalse(adapters._process_group_alive(4242))

                # Add a live child in pgid 4242 -> must report alive
                (fake_proc / "4243").mkdir()
                (fake_proc / "4243" / "stat").write_text("4243 (sleep) S 1 4242 4242 0\n", encoding="utf-8")
                with mock.patch("adapters._PROC_DIR", fake_proc):
                    self.assertTrue(adapters._process_group_alive(4242))

                # Non-existent /proc falls back to killpg(pgid, 0) result (True)
                with mock.patch("adapters._PROC_DIR", fake_proc / "missing"):
                    self.assertTrue(adapters._process_group_alive(4242))

            # ProcessLookupError from killpg always returns False
            with mock.patch("adapters.os.killpg", side_effect=ProcessLookupError):
                self.assertFalse(adapters._process_group_alive(4242))


class OrchestratorLoopTests(unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        isatty_patcher = mock.patch.object(sys.stdin, "isatty", return_value=False)
        isatty_patcher.start()
        self.addCleanup(isatty_patcher.stop)

    def test_spec_loop_resumes_same_fixer_and_approves_round_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            calls: list[dict] = []

            def fake_runner(agent, role, prompt, run_cwd, *, schema_path=None, resume_id=None, **kw):
                calls.append({"agent": agent.name, "role": role, "resume_id": resume_id})
                if len(calls) == 1:
                    (cwd / "specs" / "auth.md").write_text("# v1\n", encoding="utf-8")
                    return adapters.RunResult(
                        agent.label(), [], 0, 0.1, "wrote spec", structured=DONE, session_id="s-auth"
                    )
                if len(calls) == 2:
                    return adapters.RunResult(
                        agent.label(),
                        [],
                        0,
                        0.1,
                        "",
                        structured={
                            "approved": False,
                            "summary": "Missing token expiry",
                            "blocking": [
                                {
                                    "location": "specs/auth.md",
                                    "issue": "No TTL",
                                    "suggested_fix": "Define TTL",
                                }
                            ],
                            "non_blocking": [],
                        },
                        session_id="s-rev",
                    )
                if len(calls) == 3:
                    (cwd / "specs" / "auth.md").write_text("# v2 with TTL\n", encoding="utf-8")
                    return adapters.RunResult(
                        agent.label(), [], 0, 0.1, "fixed", structured=DONE, session_id="s-auth"
                    )
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"approved": True, "summary": "Clean", "blocking": [], "non_blocking": []},
                    session_id="s-rev",
                )

            rc = orchestrator.run_spec(
                prompt="Write OAuth spec",
                out_path=Path("specs/auth.md"),
                author=adapters.AgentChoice("claude"),
                reviewer=adapters.AgentChoice("codex"),
                fixer=adapters.AgentChoice("claude"),
                cwd=cwd,
                max_rounds=3,
                runner=fake_runner,
            )
            self.assertEqual(rc, 0)
            self.assertEqual([c["role"] for c in calls], ["spec", "review", "spec", "review"])
            # Reviewer reuses its session across rounds by default; same-agent fixer resumes author's session
            self.assertIsNone(calls[1]["resume_id"])
            self.assertEqual(calls[2]["resume_id"], "s-auth")
            self.assertEqual(calls[3]["resume_id"], "s-rev")

            # Non-interactive approved run keeps its ledger with status='approved' until deleted
            ledgers = list((cwd / ".orchestrator" / "runs").glob("*.json"))
            self.assertEqual(len(ledgers), 1)
            saved = json.loads(ledgers[0].read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "approved")
            self.assertIn("finished_at", saved)

    def test_cross_agent_fixer_does_not_reuse_author_session_and_respects_max_rounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            calls: list[dict] = []

            def fake_runner(agent, role, prompt, run_cwd, *, schema_path=None, resume_id=None, **kw):
                calls.append({"agent": agent.name, "role": role, "resume_id": resume_id})
                if role == "spec":
                    (cwd / "spec.md").write_text("# draft\n", encoding="utf-8")
                    return adapters.RunResult(
                        agent.label(), [], 0, 0.1, "ok", structured=DONE, session_id=f"{agent.name}-1"
                    )
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={
                        "approved": False,
                        "summary": "Still broken",
                        "blocking": [{"location": "spec.md", "issue": "gap", "suggested_fix": "fill"}],
                        "non_blocking": [],
                    },
                )

            rc = orchestrator.run_spec(
                prompt="Draft spec",
                out_path=Path("spec.md"),
                author=adapters.AgentChoice("claude"),
                reviewer=adapters.AgentChoice("agy"),
                fixer=adapters.AgentChoice("codex"),
                cwd=cwd,
                max_rounds=2,
                runner=fake_runner,
            )
            self.assertEqual(rc, 1)
            # author -> review 1 -> fix 1 (no resume!) -> review 2 -> stop
            self.assertEqual([c["agent"] for c in calls], ["claude", "agy", "codex", "agy"])
            self.assertIsNone(calls[2]["resume_id"])

    def test_code_verify_gate_routes_failure_to_fixer_before_ai_review(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            flag_file = cwd / "fixed.ok"
            calls: list[dict] = []

            def fake_runner(agent, role, prompt, run_cwd, *, schema_path=None, resume_id=None, **kw):
                calls.append({"agent": agent.name, "role": role, "prompt": prompt})
                if len(calls) == 1:
                    return adapters.RunResult(
                        agent.label(), [], 0, 0.1, "coded", structured=DONE, session_id="c-1"
                    )
                if len(calls) == 2:
                    # Fixer makes verify pass
                    flag_file.write_text("ok", encoding="utf-8")
                    return adapters.RunResult(
                        agent.label(), [], 0, 0.1, "fixed verify", structured=DONE, session_id="c-1"
                    )
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"approved": True, "summary": "Good", "blocking": [], "non_blocking": []},
                )

            rc = orchestrator.run_code(
                prompt="Add feature",
                spec_path=None,
                verify_cmd="test -f fixed.ok",
                author=adapters.AgentChoice("codex"),
                reviewer=adapters.AgentChoice("claude"),
                fixer=adapters.AgentChoice("codex"),
                cwd=cwd,
                max_rounds=3,
                runner=fake_runner,
            )
            self.assertEqual(rc, 0)
            # Round 1 verify fails -> fixer runs directly -> Round 2 verify passes -> AI reviewer approves
            self.assertEqual([c["role"] for c in calls], ["code", "code", "review"])
            self.assertIn("failed", calls[1]["prompt"].lower())

    def test_project_context_auto_load_override_and_extra_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = root / "billing-api"
            shared = root / "shared-proto"
            (proj / ".orchestrator").mkdir(parents=True)
            shared.mkdir()
            (proj / ".orchestrator" / "project.md").write_text("FastAPI billing service.", encoding="utf-8")
            custom_ctx = root / "custom.md"
            custom_ctx.write_text("Custom override context.", encoding="utf-8")

            # Auto-discovers <cwd>/.orchestrator/project.md + combines inline --project + extra dirs
            ctx, _ = orchestrator._load_project_context(
                proj, (shared,), project_text="No new deps.", project_file=None
            )
            self.assertIn(str(proj), ctx)
            self.assertIn(str(shared), ctx)
            self.assertIn("FastAPI billing service.", ctx)
            self.assertIn("No new deps.", ctx)

            # Explicit --project-file replaces default project.md
            ctx_override, _ = orchestrator._load_project_context(
                proj, (), project_text=None, project_file=custom_ctx
            )
            self.assertIn("Custom override context.", ctx_override)
            self.assertNotIn("FastAPI billing service.", ctx_override)

            # Missing --project-file fails loudly
            with self.assertRaises(FileNotFoundError):
                orchestrator._load_project_context(proj, (), project_file=Path("missing.md"))

            # End-to-end: context + extra_dirs reach both author and reviewer prompts
            seen: list[dict] = []

            def fake_runner(agent, role, prompt, run_cwd, *, extra_dirs=(), **kw):
                seen.append({"role": role, "prompt": prompt, "cwd": run_cwd, "extra_dirs": extra_dirs})
                if role == "spec":
                    (proj / "spec.md").write_text("# ok\n", encoding="utf-8")
                    return adapters.RunResult(
                        agent.label(), [], 0, 0.1, "ok", structured=DONE, session_id="s1"
                    )
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"approved": True, "summary": "ok", "blocking": [], "non_blocking": []},
                )

            rc = orchestrator.run_spec(
                prompt="Add idempotency keys",
                out_path=Path("spec.md"),
                author=adapters.AgentChoice("claude"),
                reviewer=adapters.AgentChoice("agy"),
                fixer=adapters.AgentChoice("claude"),
                cwd=proj,
                extra_dirs=(shared,),
                project_text="Postgres 16 backend.",
                runner=fake_runner,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(len(seen), 2)
            for call in seen:
                self.assertEqual(call["cwd"], proj)
                self.assertEqual(call["extra_dirs"], (shared,))
                self.assertIn("FastAPI billing service.", call["prompt"])
                self.assertIn("Postgres 16 backend.", call["prompt"])

    @staticmethod
    def _init_git_repo(repo: Path, files: dict[str, str]) -> None:
        repo.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(repo), check=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=str(repo), check=True)
        for rel, content in files.items():
            p = repo / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=str(repo), check=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo), check=True, capture_output=True)

    def test_default_review_includes_staged_unstaged_untracked_and_rejects_bad_base(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"a.txt": "v1\n", "b.txt": "v1\n"})
            # Staged-only change
            (repo / "a.txt").write_text("v2-staged\n", encoding="utf-8")
            subprocess.run(["git", "add", "a.txt"], cwd=str(repo), check=True)
            # Unstaged change
            (repo / "b.txt").write_text("v2-unstaged\n", encoding="utf-8")
            # Untracked file
            (repo / "new.txt").write_text("untracked\n", encoding="utf-8")

            ctx = orchestrator._collect_git_context(repo, None)
            self.assertIn("v2-staged", ctx)
            self.assertIn("v2-unstaged", ctx)
            self.assertIn("Untracked files", ctx)
            self.assertIn("new.txt", ctx)

            # Invalid --base ref must fail before spawning reviewer
            called = False

            def should_not_run(*args, **kwargs):
                nonlocal called
                called = True
                raise AssertionError("reviewer should not be invoked for invalid --base")

            with self.assertRaises(ValueError):
                orchestrator.run_review(
                    prompt=None,
                    spec_path=None,
                    base_ref="nonexistent-ref-xyz",
                    reviewer=adapters.AgentChoice("codex"),
                    cwd=repo,
                    runner=should_not_run,
                )
            self.assertFalse(called)

    def test_verify_timeout_kills_child_process_group(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            marker = cwd / "leaked.txt"
            # Background child ignores SIGTERM and inherits stdout/stderr pipes
            cmd = f"(trap '' TERM; sleep 1.0; echo leaked > {marker}) & wait"
            started = time.monotonic()
            with self.assertRaises(RuntimeError) as ctx:
                orchestrator._run_verify(cmd, cwd, timeout_s=0.1)
            elapsed = time.monotonic() - started
            self.assertIn("timed out", str(ctx.exception))
            self.assertLess(elapsed, 0.9, "timeout cleanup waited for child instead of SIGKILLing group")
            time.sleep(1.1)
            self.assertFalse(marker.exists(), "SIGTERM-ignoring child survived verification timeout")

    def test_verify_cleans_up_background_children_after_normal_exit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            for exit_code in (0, 1):
                marker = cwd / f"leaked-{exit_code}.txt"
                cmd = (
                    f"(trap '' TERM; sleep 0.6; echo leaked > {marker}) "
                    f"</dev/null >/dev/null 2>&1 & exit {exit_code}"
                )
                ok, _ = orchestrator._run_verify(cmd, cwd, timeout_s=2.0)
                self.assertEqual(ok, exit_code == 0)
                time.sleep(0.8)
                self.assertFalse(
                    marker.exists(), f"background child survived normal exit {exit_code}"
                )

    def test_verify_timeout_preserves_reason_with_verbose_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            cmd = (
                f"{sys.executable} -c "
                '"import sys, time; sys.stdout.write(\'A\' * 6000 + \'TAIL_MARKER\\n\'); '
                'sys.stdout.flush(); time.sleep(2)"'
            )
            with self.assertRaises(RuntimeError) as ctx:
                orchestrator._run_verify(cmd, cwd, timeout_s=0.1)
            err = str(ctx.exception)
            self.assertTrue(err.startswith("Verification command timed out after 0.1s"))
            self.assertIn("TAIL_MARKER", err)

    def test_empty_base_flag_is_rejected_even_on_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"a.txt": "v1\n"})
            rc = orchestrator.main(["review", "--base=", "--dry-run", "--dir", str(repo)])
            self.assertEqual(rc, 2)

    def test_corrupt_git_index_fails_before_invoking_reviewer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"a.txt": "v1\n"})
            (repo / ".git" / "index").write_bytes(b"corrupt-index-bytes")

            called = False

            def should_not_run(*args, **kwargs):
                nonlocal called
                called = True
                raise AssertionError("reviewer should not be invoked when git status fails")

            with self.assertRaises(RuntimeError):
                orchestrator.run_review(
                    prompt=None,
                    spec_path=None,
                    base_ref=None,
                    reviewer=adapters.AgentChoice("codex"),
                    cwd=repo,
                    runner=should_not_run,
                )
            self.assertFalse(called)

    def test_code_captures_first_commit_in_empty_added_git_repo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo_a = root / "app"
            repo_b = root / "fresh-lib"
            self._init_git_repo(repo_a, {"app.py": "x = 1\n"})
            # Empty Git repository with no HEAD commit
            repo_b.mkdir()
            subprocess.run(["git", "init"], cwd=str(repo_b), check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(repo_b), check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=str(repo_b), check=True)

            review_prompts: list[str] = []

            def fake_runner(agent, role, prompt, run_cwd, **kw):
                if role == "code":
                    # Author creates and commits the very first commit in repo_b
                    (repo_b / "first.py").write_text("VALUE = 42\n", encoding="utf-8")
                    subprocess.run(["git", "add", "first.py"], cwd=str(repo_b), check=True)
                    subprocess.run(
                        ["git", "commit", "-m", "initial"], cwd=str(repo_b), check=True, capture_output=True
                    )
                    return adapters.RunResult(
                        agent.label(), [], 0, 0.1, "committed", structured=DONE, session_id="s1"
                    )
                review_prompts.append(prompt)
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"approved": True, "summary": "ok", "blocking": [], "non_blocking": []},
                )

            rc = orchestrator.run_code(
                prompt="Bootstrap fresh-lib",
                spec_path=None,
                verify_cmd=None,
                author=adapters.AgentChoice("codex"),
                reviewer=adapters.AgentChoice("claude"),
                fixer=adapters.AgentChoice("codex"),
                cwd=repo_a,
                extra_dirs=(repo_b,),
                runner=fake_runner,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(len(review_prompts), 1)
            self.assertIn("first.py", review_prompts[0])
            self.assertIn("VALUE = 42", review_prompts[0])

    def test_code_captures_first_commit_in_author_initialized_added_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo_a = root / "app"
            extra_plain = root / "new-pkg"
            self._init_git_repo(repo_a, {"app.py": "x = 1\n"})
            extra_plain.mkdir()  # Not a git repository when run_code starts

            review_prompts: list[str] = []

            def fake_runner(agent, role, prompt, run_cwd, **kw):
                if role == "code":
                    subprocess.run(["git", "init"], cwd=str(extra_plain), check=True, capture_output=True)
                    subprocess.run(
                        ["git", "config", "user.email", "test@example.com"], cwd=str(extra_plain), check=True
                    )
                    subprocess.run(
                        ["git", "config", "user.name", "Test"], cwd=str(extra_plain), check=True
                    )
                    (extra_plain / "hello.py").write_text("HELLO = 1\n", encoding="utf-8")
                    subprocess.run(["git", "add", "hello.py"], cwd=str(extra_plain), check=True)
                    subprocess.run(
                        ["git", "commit", "-m", "first"], cwd=str(extra_plain), check=True, capture_output=True
                    )
                    return adapters.RunResult(
                        agent.label(), [], 0, 0.1, "initialized", structured=DONE, session_id="s1"
                    )
                review_prompts.append(prompt)
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"approved": True, "summary": "ok", "blocking": [], "non_blocking": []},
                )

            rc = orchestrator.run_code(
                prompt="Init new-pkg",
                spec_path=None,
                verify_cmd=None,
                author=adapters.AgentChoice("codex"),
                reviewer=adapters.AgentChoice("claude"),
                fixer=adapters.AgentChoice("codex"),
                cwd=repo_a,
                extra_dirs=(extra_plain,),
                runner=fake_runner,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(len(review_prompts), 1)
            self.assertIn("hello.py", review_prompts[0])
            self.assertIn("HELLO = 1", review_prompts[0])

    def test_malformed_git_config_fails_before_invoking_reviewer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"a.txt": "v1\n"})
            (repo / ".git" / "config").write_text("[core\n  broken = \n", encoding="utf-8")

            with self.assertRaises(RuntimeError):
                adapters.git_toplevel(repo)

            called = False

            def should_not_run(*args, **kwargs):
                nonlocal called
                called = True
                raise AssertionError("reviewer should not be invoked when git discovery fails")

            with self.assertRaises(RuntimeError):
                orchestrator.run_review(
                    prompt=None,
                    spec_path=None,
                    base_ref=None,
                    reviewer=adapters.AgentChoice("codex"),
                    cwd=repo,
                    runner=should_not_run,
                )
            self.assertFalse(called)

    def test_detached_child_bounds_timeout_drain_and_stops_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            # Spawns a child in a new session that inherits stdout/stderr and sleeps 3.5s
            verify_cmd = (
                f"{sys.executable} -c "
                '"import subprocess, sys, time; '
                "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(3.5)'], start_new_session=True); "
                'time.sleep(3.5)"'
            )
            calls: list[str] = []

            def fake_runner(agent, role, prompt, run_cwd, **kw):
                calls.append(role)
                return adapters.RunResult(
                    agent.label(), [], 0, 0.1, "coded", structured=DONE, session_id="s1"
                )

            started = time.monotonic()
            with self.assertRaises(RuntimeError) as ctx:
                orchestrator.run_code(
                    prompt="Implement task",
                    spec_path=None,
                    verify_cmd=verify_cmd,
                    author=adapters.AgentChoice("codex"),
                    reviewer=adapters.AgentChoice("claude"),
                    fixer=adapters.AgentChoice("codex"),
                    cwd=cwd,
                    timeout_s=0.1,
                    runner=fake_runner,
                )
            elapsed = time.monotonic() - started
            self.assertIn("detached child", str(ctx.exception))
            self.assertLess(elapsed, 2.5, "timeout drain blocked waiting for detached child")
            # Run must stop immediately without invoking fixer or reviewer
            self.assertEqual(calls, ["code"])
            ledgers = list((cwd / ".orchestrator" / "runs").glob("*.json"))
            self.assertEqual(len(ledgers), 1)
            saved = json.loads(ledgers[0].read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "failed")

    def test_verify_timeout_with_detached_redirected_child_stops_run_without_fixer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            # Detached child redirects all stdio to DEVNULL so pipe drain succeeds immediately
            verify_cmd = (
                f"{sys.executable} -c "
                '"import subprocess, sys, time; '
                "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(0.5)'], "
                "start_new_session=True, stdin=subprocess.DEVNULL, "
                "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
                'time.sleep(2)"'
            )
            calls: list[str] = []

            def fake_runner(agent, role, prompt, run_cwd, **kw):
                calls.append(role)
                return adapters.RunResult(
                    agent.label(), [], 0, 0.1, "coded", structured=DONE, session_id="s1"
                )

            with self.assertRaises(RuntimeError) as ctx:
                orchestrator.run_code(
                    prompt="Implement task",
                    spec_path=None,
                    verify_cmd=verify_cmd,
                    author=adapters.AgentChoice("codex"),
                    reviewer=adapters.AgentChoice("claude"),
                    fixer=adapters.AgentChoice("codex"),
                    cwd=cwd,
                    timeout_s=0.1,
                    runner=fake_runner,
                )
            self.assertIn("timed out", str(ctx.exception))
            self.assertEqual(calls, ["code"])
            ledgers = list((cwd / ".orchestrator" / "runs").glob("*.json"))
            self.assertEqual(len(ledgers), 1)
            saved = json.loads(ledgers[0].read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "failed")

    def test_repo_path_ending_in_space_reviews_correct_repository(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sibling = root / "target"
            trailing = root / "target "
            self._init_git_repo(sibling, {"f.txt": "clean-sibling\n"})
            self._init_git_repo(trailing, {"f.txt": "v1\n"})
            (trailing / "f.txt").write_text("TRAILING_SPACE_EDIT\n", encoding="utf-8")

            self.assertEqual(adapters.git_toplevel(trailing), trailing.resolve())
            seen_prompts: list[str] = []

            def fake_runner(agent, role, prompt, run_cwd, **kw):
                seen_prompts.append(prompt)
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"approved": True, "summary": "ok", "blocking": [], "non_blocking": []},
                )

            rc = orchestrator.run_review(
                prompt=None,
                spec_path=None,
                base_ref=None,
                reviewer=adapters.AgentChoice("codex"),
                cwd=trailing,
                runner=fake_runner,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(len(seen_prompts), 1)
            self.assertIn("TRAILING_SPACE_EDIT", seen_prompts[0])

    def test_broken_linked_worktree_fails_before_invoking_reviewer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            main_repo = root / "main"
            moved_repo = root / "main-moved"
            worktree = root / "wt"
            self._init_git_repo(main_repo, {"a.txt": "v1\n"})
            subprocess.run(
                ["git", "worktree", "add", "-b", "feat", str(worktree)],
                cwd=str(main_repo),
                check=True,
                capture_output=True,
            )
            main_repo.rename(moved_repo)

            with self.assertRaises(RuntimeError):
                adapters.git_toplevel(worktree)

            called = False

            def should_not_run(*args, **kwargs):
                nonlocal called
                called = True
                raise AssertionError("reviewer should not be invoked for broken linked worktree")

            with self.assertRaises(RuntimeError):
                orchestrator.run_review(
                    prompt=None,
                    spec_path=None,
                    base_ref=None,
                    reviewer=adapters.AgentChoice("codex"),
                    cwd=worktree,
                    runner=should_not_run,
                )
            self.assertFalse(called)

    def test_code_collects_diffs_across_additional_git_repositories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo_a = root / "app"
            repo_b = root / "shared"
            self._init_git_repo(repo_a, {"app.py": "x = 1\n"})
            self._init_git_repo(repo_b, {"lib.py": "y = 1\n"})

            review_prompts: list[str] = []

            def fake_runner(agent, role, prompt, run_cwd, **kw):
                if role == "code":
                    (repo_a / "app.py").write_text("x = 2\n", encoding="utf-8")
                    (repo_b / "lib.py").write_text("y = 99\n", encoding="utf-8")
                    return adapters.RunResult(
                        agent.label(), [], 0, 0.1, "edited both", structured=DONE, session_id="s1"
                    )
                review_prompts.append(prompt)
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"approved": True, "summary": "ok", "blocking": [], "non_blocking": []},
                )

            rc = orchestrator.run_code(
                prompt="Update app and shared lib",
                spec_path=None,
                verify_cmd=None,
                author=adapters.AgentChoice("codex"),
                reviewer=adapters.AgentChoice("claude"),
                fixer=adapters.AgentChoice("codex"),
                cwd=repo_a,
                extra_dirs=(repo_b,),
                runner=fake_runner,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(len(review_prompts), 1)
            self.assertIn("x = 2", review_prompts[0])
            self.assertIn("y = 99", review_prompts[0])

    def test_ledger_paths_are_unique_and_finalized_on_step_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            l1 = orchestrator.RunLedger(cwd, "code", "same-task", {})
            l2 = orchestrator.RunLedger(cwd, "code", "same-task", {})
            self.assertNotEqual(l1.path, l2.path)

            # Reviewer failure after author succeeds must mark ledger failed with error step
            calls = 0

            def failing_review_runner(agent, role, prompt, run_cwd, **kw):
                nonlocal calls
                calls += 1
                if calls == 1:
                    return adapters.RunResult(
                    agent.label(), [], 0, 0.1, "coded", structured=DONE, session_id="s1"
                )
                raise RuntimeError("reviewer timed out")

            with self.assertRaises(RuntimeError):
                orchestrator.run_code(
                    prompt="Implement thing",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=cwd,
                    runner=failing_review_runner,
                )

            ledgers = list((cwd / ".orchestrator" / "runs").glob("*.json"))
            self.assertEqual(len(ledgers), 1)
            saved = json.loads(ledgers[0].read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "failed")
            self.assertIn("finished_at", saved)
            self.assertEqual(saved["steps"][-1]["step"], "review-1")
            self.assertIn("reviewer timed out", saved["steps"][-1]["error"])

    def test_terminal_human_qa_relays_questions_and_resumes_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            calls: list[dict] = []
            answers = iter(["", "Use JWT with 15m TTL"])

            mid_run_ledgers: list[dict] = []

            def fake_runner(agent, role, prompt, run_cwd, *, resume_id=None, private_input=None, **kw):
                calls.append(
                    {"role": role, "prompt": prompt, "resume_id": resume_id, "private_input": private_input}
                )
                if len(calls) == 1:
                    # Author asks a question BEFORE creating the spec file
                    return adapters.RunResult(
                        agent.label(),
                        [],
                        0,
                        0.1,
                        "",
                        structured={
                            "status": "needs_human",
                            "summary": "Auth format undecided",
                            "questions": ["JWT or session cookies?"],
                        },
                        session_id="sess-qa",
                    )
                if len(calls) == 2:
                    (cwd / "spec.md").write_text("# JWT spec\n", encoding="utf-8")
                    return adapters.RunResult(
                        agent.label(), [], 0, 0.1, "", structured=DONE, session_id="sess-qa"
                    )
                ledgers = list((cwd / ".orchestrator" / "runs").glob("*.json"))
                self.assertEqual(len(ledgers), 1)
                mid_run_ledgers.append(json.loads(ledgers[0].read_text(encoding="utf-8")))
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"approved": True, "summary": "Good", "blocking": [], "non_blocking": []},
                )

            rc = orchestrator.run_spec(
                prompt="Write auth spec",
                out_path=Path("spec.md"),
                author=adapters.AgentChoice("claude"),
                reviewer=adapters.AgentChoice("codex"),
                fixer=adapters.AgentChoice("claude"),
                cwd=cwd,
                runner=fake_runner,
                input_fn=lambda _prompt: next(answers),
            )
            self.assertEqual(rc, 0)
            self.assertEqual([c["role"] for c in calls], ["spec", "spec", "review"])
            # Empty line was ignored; real reply resumed the exact author session via private_input
            self.assertEqual(calls[1]["resume_id"], "sess-qa")
            self.assertEqual(calls[1]["private_input"], "Use JWT with 15m TTL")

            saved = mid_run_ledgers[0]
            human_steps = [s for s in saved["steps"] if s["step"].startswith("author-human-")]
            self.assertEqual(len(human_steps), 1)
            self.assertTrue(human_steps[0]["reply_received"])
            self.assertNotIn("reply", human_steps[0])
            final_ledgers = list((cwd / ".orchestrator" / "runs").glob("*.json"))
            self.assertEqual(len(final_ledgers), 1)
            final_saved = json.loads(final_ledgers[0].read_text(encoding="utf-8"))
            self.assertEqual(final_saved["status"], "approved")
            self.assertNotIn("Use JWT with 15m TTL", final_ledgers[0].read_text(encoding="utf-8"))

    def test_human_qa_stateless_fallback_and_abort_marks_needs_human(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            prompts: list[tuple[str, str | None]] = []

            def stateless_runner(agent, role, prompt, run_cwd, *, resume_id=None, private_input=None, **kw):
                prompts.append((prompt, private_input))
                if len(prompts) == 1:
                    return adapters.RunResult(
                        agent.label(),
                        [],
                        0,
                        0.1,
                        "",
                        structured={
                            "status": "needs_human",
                            "summary": "Need confirmation",
                            "questions": ["Drop old column?"],
                        },
                        session_id=None,  # no session_id -> stateless Q&A fallback
                    )
                if len(prompts) == 2:
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id=None)
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"approved": True, "summary": "ok", "blocking": [], "non_blocking": []},
                )

            answers = iter(["Yes, drop it", ""])
            rc = orchestrator.run_code(
                prompt="Migrate schema",
                spec_path=None,
                verify_cmd=None,
                author=adapters.AgentChoice("claude"),
                reviewer=adapters.AgentChoice("codex"),
                fixer=adapters.AgentChoice("claude"),
                cwd=cwd,
                runner=stateless_runner,
                input_fn=lambda _p: next(answers),
            )
            self.assertEqual(rc, 0)
            self.assertIn("Drop old column?", prompts[1][1] or "")
            self.assertIn("Yes, drop it", prompts[1][1] or "")

        # Aborting on 'q' stops cleanly and marks ledger status as 'needs_human'
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)

            def asking_runner(agent, role, prompt, run_cwd, **kw):
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={
                        "status": "needs_human",
                        "summary": "Need API token",
                        "questions": ["Run aws sso login"],
                    },
                    session_id="sess-abort",
                )

            with self.assertRaises(orchestrator.HumanInputRequired):
                orchestrator.run_code(
                    prompt="Deploy check",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=cwd,
                    runner=asking_runner,
                    input_fn=lambda _p: "q",
                )
            ledgers = list((cwd / ".orchestrator" / "runs").glob("*.json"))
            saved = json.loads(ledgers[0].read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "needs_human")

    def test_human_reply_never_leaks_to_ledger_agy_cmd_or_review_git_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"app.py": "x = 1\n"})
            # Unmarked synthetic credential that does NOT match standard token regexes
            unmarked_secret = "opaque-private-value-994411"
            seen_prompts: list[tuple[str, str]] = []
            stderr_buf = io.StringIO()

            # Verify adapters.run_agent keeps private_input out of Antigravity's actual Popen argv
            spawned_argvs: list[list[str]] = []

            class _FakeProc:
                pid = 12345
                returncode = 0
                stdin = None
                stdout = None
                stderr = None

                def communicate(self, input=None, timeout=None):
                    return (
                        json.dumps({"conversation_id": "agy-real", "structured_output": DONE}),
                        "",
                    )

                def poll(self):
                    return 0

            def fake_popen(cmd, **kw):
                spawned_argvs.append(list(cmd))
                return _FakeProc()

            with mock.patch("adapters.shutil.which", return_value="agy"), mock.patch(
                "adapters.subprocess.Popen", side_effect=fake_popen
            ):
                adapters.run_agent(
                    adapters.AgentChoice("agy"),
                    "code",
                    "Continue task",
                    repo,
                    schema_path=orchestrator.TURN_SCHEMA,
                    private_input=unmarked_secret,
                )
            self.assertEqual(len(spawned_argvs), 1)
            self.assertNotIn(unmarked_secret, " ".join(spawned_argvs[0]))

            # End-to-end: even if the author echoes an unmarked private reply in summary,
            # it must not appear in terminal output, ledger, or the reviewer prompt.
            mid_run_ledger_text: list[str] = []

            def fake_runner(agent, role, prompt, run_cwd, *, private_input=None, **kw):
                seen_prompts.append((role, prompt))
                raw_cmd = ["agy", "-p", prompt, "--output-format", "json"] if agent.name == "agy" else [agent.name]
                if len(seen_prompts) == 1:
                    return adapters.RunResult(
                        agent.label(),
                        raw_cmd,
                        0,
                        0.1,
                        "",
                        structured={
                            "status": "needs_human",
                            "summary": "Need auth confirmation",
                            "questions": ["Confirm auth is ready"],
                        },
                        session_id="agy-1",
                    )
                if len(seen_prompts) == 2:
                    (repo / "app.py").write_text("x = 2\n", encoding="utf-8")
                    return adapters.RunResult(
                        agent.label(),
                        raw_cmd,
                        0,
                        0.1,
                        "",
                        structured={
                            "status": "done",
                            "summary": f"Applied {unmarked_secret} cleanly",
                            "questions": [],
                        },
                        session_id="agy-1",
                    )
                ledgers = list((repo / ".orchestrator" / "runs").glob("*.json"))
                self.assertEqual(len(ledgers), 1)
                mid_run_ledger_text.append(ledgers[0].read_text(encoding="utf-8"))
                return adapters.RunResult(
                    agent.label(),
                    raw_cmd,
                    0,
                    0.1,
                    "",
                    structured={"approved": True, "summary": "ok", "blocking": [], "non_blocking": []},
                )

            answers = iter([unmarked_secret, ""])  # blank share prompt -> keep reply strictly private
            with contextlib.redirect_stderr(stderr_buf):
                rc = orchestrator.run_code(
                    prompt="Update app",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("agy"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("agy"),
                    cwd=repo,
                    runner=fake_runner,
                    input_fn=lambda _p: next(answers),
                )
            self.assertEqual(rc, 0)
            self.assertIn("separate login/auth flow", seen_prompts[0][1])

            # Neither terminal output, mid-run ledger, nor reviewer prompt contains the private reply
            self.assertNotIn(unmarked_secret, stderr_buf.getvalue())
            ledger_text = mid_run_ledger_text[0]
            self.assertNotIn(unmarked_secret, ledger_text)
            saved = json.loads(ledger_text)
            agy_steps = [s for s in saved["steps"] if s.get("agent") == "agy"]
            for step in agy_steps:
                self.assertEqual(step["cmd"][:3], ["agy", "-p", "<prompt>"])
            final_ledgers = list((repo / ".orchestrator" / "runs").glob("*.json"))
            self.assertEqual(len(final_ledgers), 1)
            self.assertNotIn(unmarked_secret, final_ledgers[0].read_text(encoding="utf-8"))

            review_prompt = seen_prompts[2][1]
            self.assertNotIn(".orchestrator/runs", review_prompt)
            self.assertNotIn(unmarked_secret, review_prompt)

    def test_user_decisions_carry_forward_to_reviewer_cross_agent_fixer_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"routes.py": "ROUTES = ['/v1']\n"})
            recorded: list[dict] = []

            def fake_runner(agent, role, prompt, run_cwd, **kw):
                recorded.append({"agent": agent.name, "role": role, "prompt": prompt})
                if len(recorded) == 1:
                    return adapters.RunResult(
                        agent.label(),
                        [],
                        0,
                        0.1,
                        "",
                        structured={
                            "status": "needs_human",
                            "summary": "Route compatibility question",
                            "questions": ["Keep legacy /v1 compatibility route?"],
                        },
                        session_id="c-1",
                    )
                if len(recorded) == 2:
                    (repo / "routes.py").write_text("ROUTES = ['/v1', '/v2']\n", encoding="utf-8")
                    return adapters.RunResult(
                        agent.label(), [], 0, 0.1, "", structured=DONE, session_id="c-1"
                    )
                if len(recorded) == 3:
                    return adapters.RunResult(
                        agent.label(),
                        [],
                        0,
                        0.1,
                        "",
                        structured={
                            "approved": False,
                            "summary": "Add docstring",
                            "blocking": [
                                {
                                    "location": "routes.py:1",
                                    "issue": "Document /v1 deprecation",
                                    "suggested_fix": "Add comment",
                                }
                            ],
                            "non_blocking": [],
                        },
                    )
                if len(recorded) == 4:
                    (repo / "routes.py").write_text("# keep /v1\nROUTES = ['/v1', '/v2']\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="a-1")
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={
                        "approved": False,
                        "summary": "Still needs test",
                        "blocking": [{"location": "routes.py", "issue": "Add test", "suggested_fix": "Test /v1"}],
                        "non_blocking": [],
                    },
                )

            # User replies and explicitly approves sharing the decision summary
            answers = iter(["Keep the /v1 compatibility route", "Keep the /v1 compatibility route"])
            rc = orchestrator.run_code(
                prompt="Add /v2 route",
                spec_path=None,
                verify_cmd=None,
                author=adapters.AgentChoice("claude"),
                reviewer=adapters.AgentChoice("codex"),
                fixer=adapters.AgentChoice("agy"),
                cwd=repo,
                max_rounds=2,
                runner=fake_runner,
                input_fn=lambda _p: next(answers),
            )
            self.assertEqual(rc, 1)
            # Both fresh reviewer (codex) and cross-agent fixer (agy) receive the approved decision
            self.assertIn("Keep the /v1 compatibility route", recorded[2]["prompt"])
            self.assertIn("Keep the /v1 compatibility route", recorded[3]["prompt"])

            # Resume after max_rounds MUST restore the approved decision into the resumed review prompt
            ledgers = list((repo / ".orchestrator" / "runs").glob("*.json"))
            resumed_prompts: list[str] = []

            def resumed_runner(agent, role, prompt, run_cwd, **kw):
                resumed_prompts.append(prompt)
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"approved": True, "summary": "Good", "blocking": [], "non_blocking": []},
                )

            rc2 = orchestrator.run_resume(ledger_path=ledgers[0], max_rounds=3, runner=resumed_runner)
            self.assertEqual(rc2, 0)
            self.assertEqual(len(resumed_prompts), 1)
            self.assertIn("Keep the /v1 compatibility route", resumed_prompts[0])

    def test_resume_continues_pending_author_session_waiting_for_human_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)

            # Run 1: author asks a question and user aborts ('q'), leaving a pending session
            def ask_runner(agent, role, prompt, run_cwd, **kw):
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={
                        "status": "needs_human",
                        "summary": "Need DB choice",
                        "questions": ["Postgres or SQLite?"],
                    },
                    session_id="pending-sess-42",
                )

            with self.assertRaises(orchestrator.HumanInputRequired):
                orchestrator.run_spec(
                    prompt="Write storage spec",
                    out_path=Path("spec.md"),
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=cwd,
                    runner=ask_runner,
                    input_fn=lambda _p: "q",
                )

            ledgers = list((cwd / ".orchestrator" / "runs").glob("*.json"))
            self.assertEqual(len(ledgers), 1)

            # Run 2: resume with same author must prompt for the pending question directly
            # and resume `pending-sess-42` rather than starting a fresh author session
            resume_calls: list[dict] = []

            def continue_runner(agent, role, prompt, run_cwd, *, resume_id=None, private_input=None, **kw):
                resume_calls.append({"role": role, "resume_id": resume_id, "private_input": private_input})
                if role == "spec":
                    (cwd / "spec.md").write_text("# SQLite spec\n", encoding="utf-8")
                    return adapters.RunResult(
                        agent.label(), [], 0, 0.1, "", structured=DONE, session_id="pending-sess-42"
                    )
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"approved": True, "summary": "ok", "blocking": [], "non_blocking": []},
                )

            answers = iter(["Use SQLite", "Use SQLite for local storage"])
            rc = orchestrator.run_resume(
                ledger_path=ledgers[0],
                runner=continue_runner,
                input_fn=lambda _p: next(answers),
            )
            self.assertEqual(rc, 0)
            self.assertEqual([c["role"] for c in resume_calls], ["spec", "review"])
            self.assertEqual(resume_calls[0]["resume_id"], "pending-sess-42")
            self.assertEqual(resume_calls[0]["private_input"], "Use SQLite")

    def test_private_reply_redacted_in_ordinary_and_usage_limit_terminal_errors(self) -> None:
        unmarked_secret = "opaque-secret-echo-778899"

        # Subcase A: ordinary CLI RuntimeError echoing private reply
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            calls = 0

            def failing_runner(agent, role, prompt, run_cwd, **kw):
                nonlocal calls
                calls += 1
                if calls == 1:
                    return adapters.RunResult(
                        agent.label(),
                        [],
                        0,
                        0.1,
                        "",
                        structured={
                            "status": "needs_human",
                            "summary": "Need confirmation",
                            "questions": ["Ready?"],
                        },
                        session_id="s-err",
                    )
                raise RuntimeError(f"CLI exited 1 while processing {unmarked_secret}")

            answers = iter([unmarked_secret, ""])
            with self.assertRaises(RuntimeError) as ctx:
                orchestrator.run_code(
                    prompt="Task",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=cwd,
                    runner=failing_runner,
                    input_fn=lambda _p: next(answers),
                )
            self.assertNotIn(unmarked_secret, str(ctx.exception))
            self.assertIn("[REDACTED]", str(ctx.exception))
            ledgers = list((cwd / ".orchestrator" / "runs").glob("*.json"))
            self.assertNotIn(unmarked_secret, ledgers[0].read_text(encoding="utf-8"))

        # Subcase B: UsageLimitError echoing private reply in detail (checked via stderr handoff)
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            calls = 0
            stderr_buf = io.StringIO()

            def quota_runner(agent, role, prompt, run_cwd, **kw):
                nonlocal calls
                calls += 1
                if calls == 1:
                    return adapters.RunResult(
                        agent.label(),
                        [],
                        0,
                        0.1,
                        "",
                        structured={
                            "status": "needs_human",
                            "summary": "Need confirmation",
                            "questions": ["Ready?"],
                        },
                        session_id="s-quota",
                    )
                raise adapters.UsageLimitError(
                    agent.label(), role, f"Quota exceeded handling {unmarked_secret}"
                )

            answers = iter([unmarked_secret, ""])
            with contextlib.redirect_stderr(stderr_buf):
                with self.assertRaises(adapters.UsageLimitError) as ctx:
                    orchestrator.run_code(
                        prompt="Task",
                        spec_path=None,
                        verify_cmd=None,
                        author=adapters.AgentChoice("claude"),
                        reviewer=adapters.AgentChoice("codex"),
                        fixer=adapters.AgentChoice("claude"),
                        cwd=cwd,
                        runner=quota_runner,
                        input_fn=lambda _p: next(answers),
                    )
            self.assertNotIn(unmarked_secret, str(ctx.exception))
            self.assertNotIn(unmarked_secret, stderr_buf.getvalue())
            self.assertIn("[REDACTED]", stderr_buf.getvalue())
            ledgers = list((cwd / ".orchestrator" / "runs").glob("*.json"))
            self.assertNotIn(unmarked_secret, ledgers[0].read_text(encoding="utf-8"))

    def test_repausing_resumed_author_preserves_checkpoint_for_next_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)

            def ask_runner(agent, role, prompt, run_cwd, **kw):
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={
                        "status": "needs_human",
                        "summary": "Need DB choice",
                        "questions": ["Postgres or SQLite?"],
                    },
                    session_id="sess-repause",
                )

            # Pause #1
            with self.assertRaises(orchestrator.HumanInputRequired):
                orchestrator.run_spec(
                    prompt="Write storage spec",
                    out_path=Path("spec.md"),
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=cwd,
                    runner=ask_runner,
                    input_fn=lambda _p: "q",
                )
            ledger_1 = sorted((cwd / ".orchestrator" / "runs").glob("*.json"))[-1]

            # Pause #2 at the restored question (must NOT invoke runner and must persist checkpoint)
            with self.assertRaises(orchestrator.HumanInputRequired):
                orchestrator.run_resume(
                    ledger_path=ledger_1,
                    runner=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not run")),
                    input_fn=lambda _p: "q",
                )
            all_ledgers = sorted((cwd / ".orchestrator" / "runs").glob("*.json"))
            self.assertEqual(len(all_ledgers), 2)
            ledger_2 = [p for p in all_ledgers if p != ledger_1][0]

            # Resume #3 from ledger_2 must STILL restore session_id and pending question
            calls: list[dict] = []

            def final_runner(agent, role, prompt, run_cwd, *, resume_id=None, private_input=None, **kw):
                calls.append({"role": role, "resume_id": resume_id, "private_input": private_input})
                if role == "spec":
                    (cwd / "spec.md").write_text("# SQLite\n", encoding="utf-8")
                    return adapters.RunResult(
                        agent.label(), [], 0, 0.1, "", structured=DONE, session_id="sess-repause"
                    )
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"approved": True, "summary": "ok", "blocking": [], "non_blocking": []},
                )

            answers = iter(["Use SQLite", ""])
            rc = orchestrator.run_resume(
                ledger_path=ledger_2,
                runner=final_runner,
                input_fn=lambda _p: next(answers),
            )
            self.assertEqual(rc, 0)
            self.assertEqual([c["role"] for c in calls], ["spec", "review"])
            self.assertEqual(calls[0]["resume_id"], "sess-repause")
            self.assertEqual(calls[0]["private_input"], "Use SQLite")

    def test_resume_restores_pending_fixer_turn_and_session_before_review(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"db.py": "MIGRATE = False\n"})
            step_num = 0

            def first_runner(agent, role, prompt, run_cwd, **kw):
                nonlocal step_num
                step_num += 1
                if step_num == 1:
                    (repo / "db.py").write_text("MIGRATE = True\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="auth-1")
                if step_num == 2:
                    return adapters.RunResult(
                        agent.label(),
                        [],
                        0,
                        0.1,
                        "",
                        structured={
                            "approved": False,
                            "summary": "Clarify migration mode",
                            "blocking": [
                                {"location": "db.py:1", "issue": "Migration unsafe", "suggested_fix": "Fix"}
                            ],
                            "non_blocking": [],
                        },
                    )
                # Fixer pauses waiting for user input
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={
                        "status": "needs_human",
                        "summary": "Migration strategy needed",
                        "questions": ["Migrate table in place or create shadow table?"],
                    },
                    session_id="fix-sess-77",
                )

            with self.assertRaises(orchestrator.HumanInputRequired):
                orchestrator.run_code(
                    prompt="Add DB migration",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("agy"),
                    cwd=repo,
                    runner=first_runner,
                    input_fn=lambda _p: "q",
                )

            ledger = sorted((repo / ".orchestrator" / "runs").glob("*.json"))[-1]

            # Resume must prompt for the pending fixer question, resume fix-sess-77, and THEN review
            resume_calls: list[dict] = []

            def resume_runner(agent, role, prompt, run_cwd, *, resume_id=None, private_input=None, **kw):
                resume_calls.append(
                    {"agent": agent.name, "role": role, "resume_id": resume_id, "private_input": private_input}
                )
                if role == "code":
                    (repo / "db.py").write_text("MIGRATE = 'shadow'\n", encoding="utf-8")
                    return adapters.RunResult(
                        agent.label(), [], 0, 0.1, "", structured=DONE, session_id="fix-sess-77"
                    )
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"approved": True, "summary": "Safe", "blocking": [], "non_blocking": []},
                )

            answers = iter(["Use shadow table", "Use shadow table for DB migration"])
            rc = orchestrator.run_resume(
                ledger_path=ledger,
                runner=resume_runner,
                input_fn=lambda _p: next(answers),
            )
            self.assertEqual(rc, 0)
            self.assertEqual([(c["agent"], c["role"]) for c in resume_calls], [("agy", "code"), ("codex", "review")])
            self.assertEqual(resume_calls[0]["resume_id"], "fix-sess-77")
            self.assertEqual(resume_calls[0]["private_input"], "Use shadow table")

    def test_resumed_private_session_suppresses_echoed_summary_in_ledger_and_terminal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            prior_secret = "prior-private-secret-55511"
            turn_num = 0

            def run1_runner(agent, role, prompt, run_cwd, **kw):
                nonlocal turn_num
                turn_num += 1
                if turn_num == 1:
                    return adapters.RunResult(
                        agent.label(),
                        [],
                        0,
                        0.1,
                        "",
                        structured={"status": "needs_human", "summary": "Q1", "questions": ["First check?"]},
                        session_id="priv-sess-1",
                    )
                # Second question -> user pauses here after giving a private reply on turn 1
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"status": "needs_human", "summary": "Q2", "questions": ["Second check?"]},
                    session_id="priv-sess-1",
                )

            answers_1 = iter([prior_secret, "", "q"])
            with self.assertRaises(orchestrator.HumanInputRequired):
                orchestrator.run_spec(
                    prompt="Draft spec",
                    out_path=Path("spec.md"),
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=cwd,
                    runner=run1_runner,
                    input_fn=lambda _p: next(answers_1),
                )

            ledger_1 = sorted((cwd / ".orchestrator" / "runs").glob("*.json"))[-1]
            saved_1 = json.loads(ledger_1.read_text(encoding="utf-8"))
            self.assertTrue(saved_1["meta"]["has_private_replies"])

            # Run 2 resumes the session; agent echoes the earlier private reply in its summary
            stderr_buf = io.StringIO()
            mid_run_ledger_2: list[str] = []

            def run2_runner(agent, role, prompt, run_cwd, **kw):
                if role == "spec":
                    (cwd / "spec.md").write_text("# done\n", encoding="utf-8")
                    return adapters.RunResult(
                        agent.label(),
                        [],
                        0,
                        0.1,
                        "",
                        structured={
                            "status": "done",
                            "summary": f"Completed using {prior_secret}",
                            "questions": [],
                        },
                        session_id="priv-sess-1",
                    )
                all_ledgers = sorted((cwd / ".orchestrator" / "runs").glob("*.json"))
                ledger_2 = [p for p in all_ledgers if p != ledger_1][0]
                mid_run_ledger_2.append(ledger_2.read_text(encoding="utf-8"))
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"approved": True, "summary": "ok", "blocking": [], "non_blocking": []},
                )

            answers_2 = iter(["Proceed", ""])
            with contextlib.redirect_stderr(stderr_buf):
                rc = orchestrator.run_resume(
                    ledger_path=ledger_1,
                    runner=run2_runner,
                    input_fn=lambda _p: next(answers_2),
                )
            self.assertEqual(rc, 0)
            self.assertNotIn(prior_secret, stderr_buf.getvalue())
            self.assertNotIn(prior_secret, mid_run_ledger_2[0])
            remaining_ledgers = sorted((cwd / ".orchestrator" / "runs").glob("*.json"))
            self.assertEqual(len(remaining_ledgers), 2)
            for p in remaining_ledgers:
                self.assertNotIn(prior_secret, p.read_text(encoding="utf-8"))

    def test_replacement_fixer_receives_saved_review_findings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"query.py": "q = 'SELECT 1'\n"})
            step = 0

            def run1_runner(agent, role, prompt, run_cwd, **kw):
                nonlocal step
                step += 1
                if step == 1:
                    (repo / "query.py").write_text("q = f'SELECT {x}'\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="a-1")
                if step == 2:
                    return adapters.RunResult(
                        agent.label(),
                        [],
                        0,
                        0.1,
                        "",
                        structured={
                            "approved": False,
                            "summary": "SQL injection",
                            "blocking": [
                                {
                                    "location": "query.py:1",
                                    "issue": "Missing SQL parameterization",
                                    "suggested_fix": "Use bound parameters",
                                }
                            ],
                            "non_blocking": [],
                        },
                    )
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={
                        "status": "needs_human",
                        "summary": "Driver choice",
                        "questions": ["psycopg or sqlite3 placeholder style?"],
                    },
                    session_id="agy-fix-1",
                )

            with self.assertRaises(orchestrator.HumanInputRequired):
                orchestrator.run_code(
                    prompt="Add user lookup query",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("agy"),
                    cwd=repo,
                    runner=run1_runner,
                    input_fn=lambda _p: "q",
                )

            ledger = sorted((repo / ".orchestrator" / "runs").glob("*.json"))[-1]

            # Replace fixer agy -> claude on resume; replacement fixer must receive the saved finding
            seen: list[dict] = []

            def run2_runner(agent, role, prompt, run_cwd, *, resume_id=None, private_input=None, **kw):
                seen.append(
                    {"agent": agent.name, "role": role, "prompt": prompt, "resume_id": resume_id}
                )
                if role == "code":
                    (repo / "query.py").write_text("q = 'SELECT ?'\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="c-2")
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"approved": True, "summary": "Safe", "blocking": [], "non_blocking": []},
                )

            answers = iter(["Use sqlite3 ? placeholders", ""])
            rc = orchestrator.run_resume(
                ledger_path=ledger,
                fixer_override="claude",
                runner=run2_runner,
                input_fn=lambda _p: next(answers),
            )
            self.assertEqual(rc, 0)
            self.assertEqual(seen[0]["agent"], "claude")
            self.assertIsNone(seen[0]["resume_id"])
            self.assertIn("Missing SQL parameterization", seen[0]["prompt"])

    def test_resume_dry_run_skips_prompt_and_shows_pending_step(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)

            def ask_runner(agent, role, prompt, run_cwd, **kw):
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={
                        "status": "needs_human",
                        "summary": "Clarify target",
                        "questions": ["REST or gRPC?"],
                    },
                    session_id="sess-dry-9",
                )

            with self.assertRaises(orchestrator.HumanInputRequired):
                orchestrator.run_spec(
                    prompt="Write API spec",
                    out_path=Path("spec.md"),
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=cwd,
                    runner=ask_runner,
                    input_fn=lambda _p: "q",
                )

            ledger = sorted((cwd / ".orchestrator" / "runs").glob("*.json"))[-1]
            stderr_buf = io.StringIO()

            def must_not_prompt(_p: str) -> str:
                raise AssertionError("resume --dry-run must not prompt for human input")

            with contextlib.redirect_stderr(stderr_buf):
                rc = orchestrator.run_resume(
                    ledger_path=ledger,
                    dry_run=True,
                    input_fn=must_not_prompt,
                )
            self.assertEqual(rc, 0)
            out = stderr_buf.getvalue()
            self.assertIn("pending human input", out)
            self.assertIn("sess-dry-9", out)
            self.assertIn("REST or gRPC?", out)

    def test_attached_session_starts_review_loop_and_sends_fixes_to_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"feature.py": "v = 1\n"})
            # Simulate an already-started external session that committed a change
            (repo / "feature.py").write_text("v = 2  # from external session\n", encoding="utf-8")
            subprocess.run(["git", "add", "feature.py"], cwd=str(repo), check=True)
            subprocess.run(
                ["git", "commit", "-m", "external session draft"],
                cwd=str(repo),
                check=True,
                capture_output=True,
            )

            calls: list[dict] = []

            def fake_runner(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                calls.append({"agent": agent.name, "role": role, "prompt": prompt, "resume_id": resume_id})
                if len(calls) == 1:
                    return adapters.RunResult(
                        agent.label(),
                        [],
                        0,
                        0.1,
                        "",
                        structured={
                            "approved": False,
                            "summary": "Missing check",
                            "blocking": [
                                {"location": "feature.py:1", "issue": "Add guard", "suggested_fix": "Guard v"}
                            ],
                            "non_blocking": [],
                        },
                    )
                if len(calls) == 2:
                    (repo / "feature.py").write_text("v = 3\n", encoding="utf-8")
                    return adapters.RunResult(
                        agent.label(), [], 0, 0.1, "", structured=DONE, session_id="ext-codex-99"
                    )
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"approved": True, "summary": "Good", "blocking": [], "non_blocking": []},
                )

            with mock.patch("orchestrator.run_agent", side_effect=fake_runner):
                rc = orchestrator.main(
                    [
                        "code",
                        "Review external feature",
                        "--dir",
                        str(repo),
                        "--session",
                        "ext-codex-99",
                        "--base",
                        "HEAD~1",
                        "--fixer",
                        "codex",
                        "--reviewer",
                        "claude",
                        "--max-rounds",
                        "3",
                    ]
                )
            self.assertEqual(rc, 0)
            # Skipped author -> claude reviewed diff against HEAD~1 -> codex resumed ext-codex-99 -> claude approved
            self.assertEqual([(c["agent"], c["role"]) for c in calls], [("claude", "review"), ("codex", "code"), ("claude", "review")])
            self.assertIn("from external session", calls[0]["prompt"])
            self.assertEqual(calls[1]["resume_id"], "ext-codex-99")
            self.assertIn("Add guard", calls[1]["prompt"])

        # Also verify initial_session_id survives resume even if max_rounds=1 stopped before fixer ran
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            (cwd / "spec.md").write_text("# external draft\n", encoding="utf-8")

            rc1 = orchestrator.run_spec(
                prompt="Review external spec",
                out_path=Path("spec.md"),
                author=adapters.AgentChoice("claude"),
                reviewer=adapters.AgentChoice("codex"),
                fixer=adapters.AgentChoice("claude"),
                cwd=cwd,
                max_rounds=1,
                skip_author=True,
                initial_author_session="ext-claude-77",
                runner=lambda agent, role, prompt, run_cwd, **kw: adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={
                        "approved": False,
                        "summary": "Need edge cases",
                        "blocking": [{"location": "spec.md", "issue": "Missing errors", "suggested_fix": "Add"}],
                        "non_blocking": [],
                    },
                ),
            )
            self.assertEqual(rc1, 1)
            ledger = sorted((cwd / ".orchestrator" / "runs").glob("*.json"))[-1]

            resumed_calls: list[dict] = []

            def resume_runner(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                resumed_calls.append({"role": role, "resume_id": resume_id})
                if len(resumed_calls) == 1:
                    return adapters.RunResult(
                        agent.label(),
                        [],
                        0,
                        0.1,
                        "",
                        structured={
                            "approved": False,
                            "summary": "Still missing",
                            "blocking": [{"location": "spec.md", "issue": "Add errors", "suggested_fix": "Add"}],
                            "non_blocking": [],
                        },
                    )
                if len(resumed_calls) == 2:
                    return adapters.RunResult(
                        agent.label(), [], 0, 0.1, "", structured=DONE, session_id="ext-claude-77"
                    )
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"approved": True, "summary": "ok", "blocking": [], "non_blocking": []},
                )

            rc2 = orchestrator.run_resume(ledger_path=ledger, max_rounds=3, runner=resume_runner)
            self.assertEqual(rc2, 0)
            self.assertEqual(resumed_calls[1]["resume_id"], "ext-claude-77")

    def test_attached_session_cli_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            # Empty --session is rejected
            self.assertEqual(
                orchestrator.main(["code", "Task", "--dir", str(cwd), "--session", "   ", "--dry-run"]),
                2,
            )
            # Mismatched --author and --fixer with --session is rejected
            self.assertEqual(
                orchestrator.main(
                    [
                        "code",
                        "Task",
                        "--dir",
                        str(cwd),
                        "--session",
                        "sess-1",
                        "--author",
                        "claude",
                        "--fixer",
                        "codex",
                        "--dry-run",
                    ]
                ),
                2,
            )
            # Invalid --base on code is rejected before running any agent
            self.assertEqual(
                orchestrator.main(["code", "Task", "--dir", str(cwd), "--base", "HEAD~1", "--dry-run"]),
                2,
            )

    def test_resumed_private_session_suppresses_echoed_follow_up_questions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            prior_secret = "secret-in-question-33221"
            step = 0

            def run1_runner(agent, role, prompt, run_cwd, **kw):
                nonlocal step
                step += 1
                if step == 1:
                    return adapters.RunResult(
                        agent.label(),
                        [],
                        0,
                        0.1,
                        "",
                        structured={"status": "needs_human", "summary": "Q1", "questions": ["First?"]},
                        session_id="priv-q-1",
                    )
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"status": "needs_human", "summary": "Q2", "questions": ["Second?"]},
                    session_id="priv-q-1",
                )

            answers_1 = iter([prior_secret, "", "q"])
            with self.assertRaises(orchestrator.HumanInputRequired):
                orchestrator.run_spec(
                    prompt="Draft spec",
                    out_path=Path("spec.md"),
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=cwd,
                    runner=run1_runner,
                    input_fn=lambda _p: next(answers_1),
                )
            ledger_1 = sorted((cwd / ".orchestrator" / "runs").glob("*.json"))[-1]

            stderr_buf = io.StringIO()

            def run2_runner(agent, role, prompt, run_cwd, **kw):
                # Resumed session echoes the earlier private reply inside a follow-up question
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={
                        "status": "needs_human",
                        "summary": f"Need confirm on {prior_secret}",
                        "questions": [f"Still keep {prior_secret}?"],
                    },
                    session_id="priv-q-1",
                )

            answers_2 = iter(["Proceed", "", "q"])
            with contextlib.redirect_stderr(stderr_buf):
                with self.assertRaises(orchestrator.HumanInputRequired):
                    orchestrator.run_resume(
                        ledger_path=ledger_1,
                        runner=run2_runner,
                        input_fn=lambda _p: next(answers_2),
                    )
            self.assertNotIn(prior_secret, stderr_buf.getvalue())
            all_ledgers = sorted((cwd / ".orchestrator" / "runs").glob("*.json"))
            ledger_2 = [p for p in all_ledgers if p != ledger_1][0]
            self.assertNotIn(prior_secret, ledger_2.read_text(encoding="utf-8"))

    def test_attached_code_session_without_base_rejects_clean_repo_before_review(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"a.py": "x = 1\n"})
            # External session already committed its work; working tree is clean
            (repo / "a.py").write_text("x = 2\n", encoding="utf-8")
            subprocess.run(["git", "add", "a.py"], cwd=str(repo), check=True)
            subprocess.run(["git", "commit", "-m", "committed work"], cwd=str(repo), check=True, capture_output=True)

            called = False

            def should_not_run(*args, **kwargs):
                nonlocal called
                called = True
                raise AssertionError("reviewer must not run when attached code checkout has no visible diff")

            with self.assertRaises(ValueError) as ctx:
                orchestrator.run_code(
                    prompt="Review committed feature",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("codex"),
                    reviewer=adapters.AgentChoice("claude"),
                    fixer=adapters.AgentChoice("codex"),
                    cwd=repo,
                    skip_author=True,
                    initial_author_session="ext-clean-1",
                    runner=should_not_run,
                )
            self.assertIn("--base", str(ctx.exception))
            self.assertFalse(called)

    def test_first_fix_to_attached_session_includes_task_and_project_context(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"rl.py": "LIMIT = 10\n"})
            (repo / "rl.py").write_text("LIMIT = 20\n", encoding="utf-8")
            subprocess.run(["git", "add", "rl.py"], cwd=str(repo), check=True)
            subprocess.run(["git", "commit", "-m", "draft"], cwd=str(repo), check=True, capture_output=True)

            fix_prompts: list[str] = []
            round_idx = 0

            def fake_runner(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                nonlocal round_idx
                if role == "review":
                    round_idx += 1
                    if round_idx < 3:
                        return adapters.RunResult(
                            agent.label(),
                            [],
                            0,
                            0.1,
                            "",
                            structured={
                                "approved": False,
                                "summary": f"Fix round {round_idx}",
                                "blocking": [
                                    {"location": "rl.py:1", "issue": f"Issue {round_idx}", "suggested_fix": "Fix"}
                                ],
                                "non_blocking": [],
                            },
                        )
                    return adapters.RunResult(
                        agent.label(),
                        [],
                        0,
                        0.1,
                        "",
                        structured={"approved": True, "summary": "Good", "blocking": [], "non_blocking": []},
                    )
                fix_prompts.append(prompt)
                self.assertEqual(resume_id, "ext-ctx-1")
                return adapters.RunResult(
                    agent.label(), [], 0, 0.1, "", structured=DONE, session_id="ext-ctx-1"
                )

            rc = orchestrator.run_code(
                prompt="Add rate limiter",
                spec_path=None,
                verify_cmd=None,
                author=adapters.AgentChoice("codex"),
                reviewer=adapters.AgentChoice("claude"),
                fixer=adapters.AgentChoice("codex"),
                cwd=repo,
                project_text="Zero external dependencies.",
                base_ref="HEAD~1",
                max_rounds=3,
                skip_author=True,
                initial_author_session="ext-ctx-1",
                runner=fake_runner,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(len(fix_prompts), 2)
            # First fix sent to the attached session includes project constraints + current task
            self.assertIn("Zero external dependencies.", fix_prompts[0])
            self.assertIn("Add rate limiter", fix_prompts[0])
            self.assertIn("Issue 1", fix_prompts[0])
            # Second fix to the same session does not redundantly re-send project context
            self.assertNotIn("Zero external dependencies.", fix_prompts[1])
            self.assertIn("Issue 2", fix_prompts[1])

    def test_attached_review_without_base_includes_staged_patch_when_worktree_matches_head(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"a.txt": "v1\n"})
            # Stage v2, then revert working copy back to v1 so `git diff HEAD` would be empty
            (repo / "a.txt").write_text("v2-staged-only-patch\n", encoding="utf-8")
            subprocess.run(["git", "add", "a.txt"], cwd=str(repo), check=True)
            (repo / "a.txt").write_text("v1\n", encoding="utf-8")

            review_prompts: list[str] = []

            def fake_runner(agent, role, prompt, run_cwd, **kw):
                review_prompts.append(prompt)
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"approved": True, "summary": "ok", "blocking": [], "non_blocking": []},
                )

            rc = orchestrator.run_code(
                prompt="Review staged change",
                spec_path=None,
                verify_cmd=None,
                author=adapters.AgentChoice("codex"),
                reviewer=adapters.AgentChoice("claude"),
                fixer=adapters.AgentChoice("codex"),
                cwd=repo,
                skip_author=True,
                initial_author_session="ext-staged-1",
                runner=fake_runner,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(len(review_prompts), 1)
            self.assertIn("Staged diff (git diff --cached", review_prompts[0])
            self.assertIn("v2-staged-only-patch", review_prompts[0])

    def test_attached_review_on_non_git_primary_dir_not_blocked_by_clean_added_repo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            primary_non_git = root / "scripts"
            primary_non_git.mkdir()
            (primary_non_git / "tool.py").write_text("print('hi')\n", encoding="utf-8")
            clean_extra_repo = root / "shared"
            self._init_git_repo(clean_extra_repo, {"lib.py": "X = 1\n"})

            review_prompts: list[str] = []

            def fake_runner(agent, role, prompt, run_cwd, **kw):
                review_prompts.append(prompt)
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"approved": True, "summary": "ok", "blocking": [], "non_blocking": []},
                )

            rc = orchestrator.run_code(
                prompt="Review scripts/tool.py",
                spec_path=None,
                verify_cmd=None,
                author=adapters.AgentChoice("claude"),
                reviewer=adapters.AgentChoice("codex"),
                fixer=adapters.AgentChoice("claude"),
                cwd=primary_non_git,
                extra_dirs=(clean_extra_repo,),
                skip_author=True,
                initial_author_session="ext-nongit-1",
                runner=fake_runner,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(len(review_prompts), 1)
            self.assertIn("Non-git directory", review_prompts[0])

    def test_attached_review_without_base_retains_baseline_when_fixer_commits_during_loop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"a.py": "v = 1\n"})
            # Uncommitted edit from attached session
            (repo / "a.py").write_text("v = 2\n", encoding="utf-8")

            review_prompts: list[str] = []
            call_num = 0

            def fake_runner(agent, role, prompt, run_cwd, **kw):
                nonlocal call_num
                call_num += 1
                if role == "review":
                    review_prompts.append(prompt)
                    if len(review_prompts) == 1:
                        return adapters.RunResult(
                            agent.label(),
                            [],
                            0,
                            0.1,
                            "",
                            structured={
                                "approved": False,
                                "summary": "Needs v = 3",
                                "blocking": [{"location": "a.py:1", "issue": "Use 3", "suggested_fix": "Set 3"}],
                                "non_blocking": [],
                            },
                        )
                    return adapters.RunResult(
                        agent.label(),
                        [],
                        0,
                        0.1,
                        "",
                        structured={"approved": True, "summary": "Good", "blocking": [], "non_blocking": []},
                    )
                # Fixer updates a.py AND commits it, leaving working tree and index clean
                (repo / "a.py").write_text("v = 3  # committed fix\n", encoding="utf-8")
                subprocess.run(["git", "add", "a.py"], cwd=str(repo), check=True)
                subprocess.run(
                    ["git", "commit", "-m", "apply fix"], cwd=str(repo), check=True, capture_output=True
                )
                return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="ext-1")

            rc = orchestrator.run_code(
                prompt="Update value",
                spec_path=None,
                verify_cmd=None,
                author=adapters.AgentChoice("codex"),
                reviewer=adapters.AgentChoice("claude"),
                fixer=adapters.AgentChoice("codex"),
                cwd=repo,
                skip_author=True,
                initial_author_session="ext-1",
                runner=fake_runner,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(len(review_prompts), 2)
            # Round 2 review must still receive the committed fix diff against starting HEAD
            self.assertIn("v = 3  # committed fix", review_prompts[1])

    def test_attached_review_on_clean_git_primary_allows_non_git_added_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clean_primary_repo = root / "app"
            self._init_git_repo(clean_primary_repo, {"app.py": "X = 1\n"})
            non_git_extra = root / "external-work"
            non_git_extra.mkdir()
            (non_git_extra / "draft.py").write_text("WORK = True\n", encoding="utf-8")

            review_prompts: list[str] = []

            def fake_runner(agent, role, prompt, run_cwd, **kw):
                review_prompts.append(prompt)
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"approved": True, "summary": "ok", "blocking": [], "non_blocking": []},
                )

            rc = orchestrator.run_code(
                prompt="Review external-work/draft.py",
                spec_path=None,
                verify_cmd=None,
                author=adapters.AgentChoice("claude"),
                reviewer=adapters.AgentChoice("codex"),
                fixer=adapters.AgentChoice("claude"),
                cwd=clean_primary_repo,
                extra_dirs=(non_git_extra,),
                skip_author=True,
                initial_author_session="ext-rev-1",
                runner=fake_runner,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(len(review_prompts), 1)
            self.assertIn(f"Non-git directory `{non_git_extra}`", review_prompts[0])

    def test_diff_deduplicates_overlapping_staged_patch_and_preserves_later_unstaged_hunk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            # Base file with enough unchanged context lines between top and bottom to form two separate hunks
            base_lines = ["top-init\n"] + [f"ctx-{i}\n" for i in range(15)] + ["bottom-init\n"]
            self._init_git_repo(repo, {"a.txt": "".join(base_lines), "z.txt": "init\n"})

            # Large staged hunk at top of a.txt (~10KB), then unstaged hunk at bottom of a.txt + unstaged z.txt
            big_top = [f"staged-line-{i:04d}-" + "x" * 60 + "\n" for i in range(130)]
            staged_content = "".join(big_top + [f"ctx-{i}\n" for i in range(15)] + ["bottom-init\n"])
            (repo / "a.txt").write_text(staged_content, encoding="utf-8")
            subprocess.run(["git", "add", "a.txt"], cwd=str(repo), check=True)
            unstaged_content = "".join(
                big_top + [f"ctx-{i}\n" for i in range(15)] + ["SAME_FILE_UNSTAGED_HUNK\n"]
            )
            (repo / "a.txt").write_text(unstaged_content, encoding="utf-8")
            (repo / "z.txt").write_text("UNSTAGED_TAIL_HUNK_MARKER\n", encoding="utf-8")

            ctx = orchestrator._collect_git_context(repo, "HEAD")
            # Staged hunk is already verbatim in `git diff HEAD`, so it must not be duplicated
            self.assertNotIn("Staged diff (git diff --cached", ctx)
            self.assertEqual(ctx.count("staged-line-0000-"), 1)
            # Full combined diff (< 16KB) keeps both the same-file and cross-file unstaged hunks intact
            self.assertIn("SAME_FILE_UNSTAGED_HUNK", ctx)
            self.assertIn("UNSTAGED_TAIL_HUNK_MARKER", ctx)

    def test_staged_mode_change_preserved_when_text_hunks_match(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"run.sh": "#!/bin/sh\necho old\n"})
            script = repo / "run.sh"
            script.write_text("#!/bin/sh\necho new\n", encoding="utf-8")
            script.chmod(0o755)
            subprocess.run(["git", "add", "run.sh"], cwd=str(repo), check=True)
            # Revert executable bit in working tree only while keeping the same text edit
            script.chmod(0o644)

            ctx = orchestrator._collect_git_context(repo, "HEAD")
            self.assertIn("new mode 100755", ctx)
            self.assertIn("echo new", ctx)
            # Text hunk should not be duplicated
            self.assertEqual(ctx.count("+echo new"), 1)

    def test_small_edit_inside_large_staged_hunk_preserves_full_working_patch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"big.txt": "init\n"})
            # Single large ~10KB staged hunk, then one-line correction at the very end in working tree
            leading = [f"line-{i:04d}-" + "y" * 60 + "\n" for i in range(135)]
            (repo / "big.txt").write_text("".join(leading + ["OLD_END_LINE\n"]), encoding="utf-8")
            subprocess.run(["git", "add", "big.txt"], cwd=str(repo), check=True)
            (repo / "big.txt").write_text("".join(leading + ["FIXED_END_LINE_MARKER\n"]), encoding="utf-8")

            ctx = orchestrator._collect_git_context(repo, "HEAD")
            # Working-tree patch (~10KB <= 16KB) must remain untruncated so the end-of-hunk fix is visible
            self.assertIn("FIXED_END_LINE_MARKER", ctx)

    def test_crowded_out_or_truncated_staged_diff_directs_reviewer_to_git_diff_cached(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"w.txt": "init\n", "s.txt": "init\n"})
            subprocess.run(["git", "branch", "topic&notes"], cwd=str(repo), check=True)
            head_sha = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=str(repo), check=True, capture_output=True, text=True
            ).stdout.strip()
            # Staged-only edit in s.txt (reverted in working tree) + working-tree edit in w.txt
            (repo / "s.txt").write_text("staged-only-" + "s" * 200 + "\n", encoding="utf-8")
            subprocess.run(["git", "add", "s.txt"], cwd=str(repo), check=True)
            (repo / "s.txt").write_text("init\n", encoding="utf-8")
            (repo / "w.txt").write_text("working-" + "w" * 300 + "\n", encoding="utf-8")

            raw_w_len = len(
                subprocess.run(
                    ["git", "diff", "HEAD"], cwd=str(repo), check=True, capture_output=True, text=True
                ).stdout.strip()
            )
            # Case 1: budget exactly equals working diff -> staged patch omitted with shell-safe resolved SHA
            ctx_omitted = orchestrator._collect_git_context(repo, "topic&notes", diff_budget=raw_w_len)
            self.assertIn("omitted due to inline diff budget", ctx_omitted)
            self.assertIn(f"`git diff --cached {head_sha}`", ctx_omitted)

            # Case 2: small remaining budget -> staged patch truncated with resolved SHA
            ctx_partial = orchestrator._collect_git_context(repo, "topic&notes", diff_budget=raw_w_len + 40)
            self.assertIn(
                f"diff truncated; inspect staged changes directly with `git diff --cached {head_sha}`",
                ctx_partial,
            )

            # Case 3: base-relative diff truncated -> directs to `git diff <sha>` (never raw `topic&notes`)
            ctx_base_trunc = orchestrator._collect_git_context(repo, "topic&notes", diff_budget=40)
            self.assertIn(f"inspect remaining changes directly with `git diff {head_sha}`", ctx_base_trunc)

            # Case 4: default unstaged diff truncated -> directs to `git diff`
            ctx_unstaged_trunc = orchestrator._collect_git_context(repo, None, diff_budget=40)
            self.assertIn("inspect remaining unstaged changes directly with `git diff`", ctx_unstaged_trunc)

    def test_max_rounds_prints_handoff_and_resume_reruns_review_loop_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"app.py": "x = 1\n"})
            stderr_buf = io.StringIO()

            def first_run_runner(agent, role, prompt, run_cwd, **kw):
                if role == "code":
                    (repo / "app.py").write_text("x = 2\n", encoding="utf-8")
                    subprocess.run(["git", "add", "app.py"], cwd=str(repo), check=True)
                    subprocess.run(
                        ["git", "commit", "-m", "wip"], cwd=str(repo), check=True, capture_output=True
                    )
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="auth-7")
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={
                        "approved": False,
                        "summary": "Still missing edge-case guard",
                        "blocking": [
                            {
                                "location": "app.py:1",
                                "issue": "Zero value unhandled",
                                "suggested_fix": "Handle x == 0",
                            }
                        ],
                        "non_blocking": [],
                    },
                    session_id="rev-should-not-reuse",
                )

            with contextlib.redirect_stderr(stderr_buf):
                rc1 = orchestrator.run_code(
                    prompt="Update app",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("claude"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=repo,
                    max_rounds=1,
                    runner=first_run_runner,
                )
            self.assertEqual(rc1, 1)
            output = stderr_buf.getvalue()
            self.assertIn("[human-decision]", output)
            self.assertIn("Zero value unhandled", output)
            self.assertIn("resume", output)
            self.assertIn("--max-rounds 3", output)

            ledgers = list((repo / ".orchestrator" / "runs").glob("*.json"))
            self.assertEqual(len(ledgers), 1)
            ledger_path = ledgers[0]

            # Resume should skip initial author, preserve original baseline diff (x = 2),
            # reuse auth-7 (not rev-should-not-reuse), and run the new max_rounds limit.
            resume_calls: list[dict] = []

            def resume_runner(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                resume_calls.append({"agent": agent.name, "role": role, "prompt": prompt, "resume_id": resume_id})
                if len(resume_calls) == 1:
                    return adapters.RunResult(
                        agent.label(),
                        [],
                        0,
                        0.1,
                        "",
                        structured={
                            "approved": False,
                            "summary": "Needs fix",
                            "blocking": [{"location": "app.py:1", "issue": "Handle 0", "suggested_fix": "Fix"}],
                            "non_blocking": [],
                        },
                    )
                if len(resume_calls) == 2:
                    (repo / "app.py").write_text("x = 3\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="auth-7")
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"approved": True, "summary": "Fixed", "blocking": [], "non_blocking": []},
                )

            rc2 = orchestrator.run_resume(
                ledger_path=ledger_path,
                max_rounds=4,
                reviewer_override="codex",
                runner=resume_runner,
            )
            self.assertEqual(rc2, 0)
            self.assertEqual([c["role"] for c in resume_calls], ["review", "code", "review"])
            self.assertEqual(resume_calls[0]["agent"], "codex")
            self.assertIn("x = 2", resume_calls[0]["prompt"])
            self.assertEqual(resume_calls[1]["resume_id"], "auth-7")

            # Missing or malformed ledger fails cleanly
            with self.assertRaises(FileNotFoundError):
                orchestrator.run_resume(ledger_path=repo / "nope.json", max_rounds=2)

    def test_usage_limit_stops_with_rerun_command_and_resumes_with_another_agent(self) -> None:
        # Case 1: reviewer hits usage limit after author completes -> resume skips author
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"a.py": "v = 1\n"})
            buf = io.StringIO()

            def review_limit_runner(agent, role, prompt, run_cwd, **kw):
                if role == "code":
                    (repo / "a.py").write_text("v = 2\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="c-1")
                raise adapters.UsageLimitError(agent.label(), role, "insufficient_quota: exceeded quota")

            with contextlib.redirect_stderr(buf):
                with self.assertRaises(adapters.UsageLimitError):
                    orchestrator.run_code(
                        prompt="Update a.py",
                        spec_path=None,
                        verify_cmd=None,
                        author=adapters.AgentChoice("claude"),
                        reviewer=adapters.AgentChoice("codex"),
                        fixer=adapters.AgentChoice("claude"),
                        cwd=repo,
                        runner=review_limit_runner,
                    )

            err_out = buf.getvalue()
            self.assertIn("[usage-limit]", err_out)
            self.assertIn("insufficient_quota", err_out)
            # Prefers agy (different from author claude) over claude
            self.assertIn("--reviewer agy", err_out)

            ledgers = list((repo / ".orchestrator" / "runs").glob("*.json"))
            self.assertEqual(len(ledgers), 1)
            saved = json.loads(ledgers[0].read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "usage_limit_exceeded")

            seen_resume: list[tuple[str, str]] = []

            def resume_with_agy(agent, role, prompt, run_cwd, **kw):
                seen_resume.append((agent.name, role))
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"approved": True, "summary": "ok", "blocking": [], "non_blocking": []},
                )

            rc = orchestrator.run_resume(
                ledger_path=ledgers[0], reviewer_override="agy", runner=resume_with_agy
            )
            self.assertEqual(rc, 0)
            self.assertEqual(seen_resume, [("agy", "review")])

        # Case 2: author hits usage limit before completing -> resume runs author with new agent
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            buf = io.StringIO()

            def author_limit_runner(agent, role, prompt, run_cwd, **kw):
                raise adapters.UsageLimitError(agent.label(), role, "You've hit your usage limit")

            with contextlib.redirect_stderr(buf):
                with self.assertRaises(adapters.UsageLimitError):
                    orchestrator.run_spec(
                        prompt="Draft spec",
                        out_path=Path("spec.md"),
                        author=adapters.AgentChoice("claude"),
                        reviewer=adapters.AgentChoice("codex"),
                        fixer=adapters.AgentChoice("claude"),
                        cwd=cwd,
                        runner=author_limit_runner,
                    )

            err_out = buf.getvalue()
            self.assertIn("[usage-limit]", err_out)
            self.assertIn("--author agy --fixer agy", err_out)

            ledgers = list((cwd / ".orchestrator" / "runs").glob("*.json"))
            seen_roles: list[tuple[str, str]] = []

            def resume_author_runner(agent, role, prompt, run_cwd, **kw):
                seen_roles.append((agent.name, role))
                if role == "spec":
                    (cwd / "spec.md").write_text("# spec\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="a-1")
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"approved": True, "summary": "ok", "blocking": [], "non_blocking": []},
                )

            rc = orchestrator.run_resume(
                ledger_path=ledgers[0],
                author_override="agy",
                fixer_override="agy",
                runner=resume_author_runner,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(seen_roles, [("agy", "spec"), ("codex", "review")])

        # Case 3: one-shot review hits usage limit -> prints direct review rerun command
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"a.py": "1\n"})
            buf = io.StringIO()

            with contextlib.redirect_stderr(buf):
                with self.assertRaises(adapters.UsageLimitError):
                    orchestrator.run_review(
                        prompt="Focus on security",
                        spec_path=None,
                        base_ref=None,
                        reviewer=adapters.AgentChoice("codex"),
                        cwd=repo,
                        runner=lambda *a, **kw: (_ for _ in ()).throw(
                            adapters.UsageLimitError("codex", "review", "rate limit reached")
                        ),
                    )
            err_out = buf.getvalue()
            self.assertIn("[usage-limit]", err_out)
            self.assertIn("review", err_out)
            self.assertIn("--reviewer claude", err_out)

    def test_effort_change_preserves_session_continuity_and_at_model_ids(self) -> None:
        # 1. --session accepts author and fixer differing only in effort, rejects different models
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"a.py": "1\n"})
            (repo / "a.py").write_text("2\n", encoding="utf-8")
            rc_ok = orchestrator.main(
                [
                    "code",
                    "Check patch",
                    "--dir",
                    str(repo),
                    "--session",
                    "ext-1",
                    "--author",
                    "claude:sonnet",
                    "--author-effort",
                    "high",
                    "--fixer",
                    "claude:sonnet",
                    "--fixer-effort",
                    "low",
                    "--reviewer",
                    "codex:gpt-6.2-sol",
                    "--reviewer-effort",
                    "high",
                    "--dry-run",
                ]
            )
            self.assertEqual(rc_ok, 0)
            rc_bad = orchestrator.main(
                [
                    "code",
                    "Check patch",
                    "--dir",
                    str(repo),
                    "--session",
                    "ext-1",
                    "--author",
                    "claude:sonnet",
                    "--author-effort",
                    "high",
                    "--fixer",
                    "claude:opus",
                    "--fixer-effort",
                    "high",
                    "--dry-run",
                ]
            )
            self.assertEqual(rc_bad, 2)

        # 2. Normal code fix loop reuses author session when only effort differs
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"a.py": "v = 1\n"})
            calls: list[tuple[str, str | None, str | None]] = []
            review_count = 0

            def loop_runner(agent, role, prompt, run_cwd, **kw):
                nonlocal review_count
                calls.append((role, agent.effort, kw.get("resume_id")))
                if role == "code":
                    (repo / "a.py").write_text("v = 2\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="auth-1")
                review_count += 1
                if review_count == 1:
                    verdict = {
                        "approved": False,
                        "summary": "Fix value",
                        "blocking": [{"location": "a.py:1", "issue": "wrong", "suggested_fix": "fix"}],
                        "non_blocking": [],
                    }
                else:
                    verdict = {"approved": True, "summary": "Good", "blocking": [], "non_blocking": []}
                return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=verdict)

            rc = orchestrator.run_code(
                prompt="Update v",
                spec_path=None,
                verify_cmd=None,
                author=adapters.AgentChoice("claude", "sonnet", "high"),
                reviewer=adapters.AgentChoice("codex", "gpt-6.2-sol", "high"),
                fixer=adapters.AgentChoice("claude", "sonnet", "low"),
                cwd=repo,
                runner=loop_runner,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(
                calls,
                [
                    ("code", "high", None),
                    ("review", "high", None),
                    ("code", "low", "auth-1"),
                    ("review", "high", None),
                ],
            )

        # 3. run_resume with changed --author-effort preserves pending author turn + session_id
        #    and keeps literal @effort=... model IDs intact across ledger save/resume.
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            spec_path = cwd / "spec.md"
            asks_human = {
                "status": "needs_human",
                "summary": "Need region",
                "questions": ["Use us-central1?"],
            }

            def first_runner(agent, role, prompt, run_cwd, **kw):
                return adapters.RunResult(
                    agent.label(), [], 0, 0.1, "", structured=asks_human, session_id="sess-vtx-1"
                )

            with self.assertRaises(orchestrator.HumanInputRequired):
                orchestrator.run_spec(
                    prompt="Write deploy spec",
                    out_path=spec_path,
                    author=adapters.AgentChoice.parse("claude:custom-model@effort=preview", effort="max"),
                    reviewer=adapters.AgentChoice.parse("codex:custom-model@effort=high", effort="high"),
                    fixer=adapters.AgentChoice.parse("claude:custom-model@effort=preview", effort="max"),
                    cwd=cwd,
                    runner=first_runner,
                    input_fn=lambda _: "q",
                )

            ledger = next((cwd / ".orchestrator" / "runs").glob("*.json"))
            saved_text = ledger.read_text(encoding="utf-8")
            saved = json.loads(saved_text)
            self.assertEqual(saved["meta"]["author"], "claude:custom-model@effort=preview")
            self.assertEqual(saved["meta"]["author_effort"], "max")
            self.assertEqual(saved["meta"]["reviewer"], "codex:custom-model@effort=high")
            self.assertEqual(saved["meta"]["reviewer_effort"], "high")

            resumed_calls: list[tuple[str, str | None, str | None, str | None]] = []

            def resume_runner(agent, role, prompt, run_cwd, **kw):
                resumed_calls.append((role, agent.model, agent.effort, kw.get("resume_id")))
                if role == "spec":
                    spec_path.write_text("# Deploy\n", encoding="utf-8")
                    return adapters.RunResult(
                        agent.label(), [], 0, 0.1, "", structured=DONE, session_id="sess-vtx-1"
                    )
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"approved": True, "summary": "ok", "blocking": [], "non_blocking": []},
                )

            rc = orchestrator.run_resume(
                ledger_path=ledger,
                author_effort_override="low",
                fixer_effort_override="low",
                runner=resume_runner,
                input_fn=lambda _: "yes",
            )
            self.assertEqual(rc, 0)
            self.assertFalse((cwd / ".orchestrator" / "runs").exists())
            self.assertEqual(
                resumed_calls,
                [
                    ("spec", "custom-model@effort=preview", "low", "sess-vtx-1"),
                    ("review", "custom-model@effort=high", "high", None),
                ],
            )

            # Switching author backend on resume drops incompatible saved effort (claude max -> codex None)
            ledger_copy = cwd / "saved-ledger.json"
            ledger_copy.write_text(saved_text, encoding="utf-8")
            swapped_calls: list[tuple[str, str, str | None]] = []

            def swapped_runner(agent, role, prompt, run_cwd, **kw):
                swapped_calls.append((role, agent.name, agent.effort))
                if role == "spec":
                    spec_path.write_text("# Deploy\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="codex-1")
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"approved": True, "summary": "ok", "blocking": [], "non_blocking": []},
                )

            rc_swap = orchestrator.run_resume(
                ledger_path=ledger_copy,
                author_override="codex",
                fixer_override="codex",
                runner=swapped_runner,
                input_fn=lambda _: "y",
            )
            self.assertEqual(rc_swap, 0)
            self.assertEqual(swapped_calls, [("spec", "codex", None), ("review", "codex", "high")])
            self.assertTrue(ledger_copy.exists())
            self.assertFalse((cwd / ".orchestrator" / "runs").exists())

        # 4. run_resume with changed --fixer-effort preserves pending fixer session_id
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"a.py": "1\n"})
            (repo / "a.py").write_text("2\n", encoding="utf-8")
            ledger_dir = repo / ".orchestrator" / "runs"
            ledger_dir.mkdir(parents=True, exist_ok=True)
            ledger_file = ledger_dir / "pending-fixer.json"
            ledger_file.write_text(
                json.dumps(
                    {
                        "task": "code",
                        "status": "needs_human",
                        "meta": {
                            "cwd": str(repo),
                            "extra_dirs": [],
                            "prompt": "Fix bug",
                            "author": "claude:sonnet",
                            "author_effort": "high",
                            "reviewer": "codex",
                            "fixer": "claude:sonnet",
                            "fixer_effort": "high",
                            "max_rounds": 3,
                            "resumed_review": True,
                        },
                        "steps": [
                            {
                                "step": "review-1",
                                "agent": "codex",
                                "verdict": {
                                    "approved": False,
                                    "summary": "Clarify behavior",
                                    "blocking": [{"location": "a.py:1", "issue": "edge", "suggested_fix": "handle"}],
                                    "non_blocking": [],
                                },
                            },
                            {
                                "step": "fix-1",
                                "agent": "claude:sonnet",
                                "session_id": "fix-sess-9",
                                "turn": {
                                    "status": "needs_human",
                                    "summary": "Need decision",
                                    "questions": ["Return 0 or raise?"],
                                },
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            fixer_resumes: list[tuple[str, str | None, str | None]] = []

            def fix_resume_runner(agent, role, prompt, run_cwd, **kw):
                fixer_resumes.append((role, agent.effort, kw.get("resume_id")))
                if role == "code":
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="fix-sess-9")
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"approved": True, "summary": "ok", "blocking": [], "non_blocking": []},
                )

            rc = orchestrator.run_resume(
                ledger_path=ledger_file,
                fixer_effort_override="low",
                runner=fix_resume_runner,
                input_fn=lambda _: "return 0",
            )
            self.assertEqual(rc, 0)
            self.assertEqual(fixer_resumes, [("code", "low", "fix-sess-9"), ("review", None, None)])

    def test_approved_run_cleans_up_own_ledgers_and_preserves_unrelated_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"a.py": "1\n"})
            project_md = repo / ".orchestrator" / "project.md"
            project_md.parent.mkdir(parents=True)
            project_md.write_text("Keep this project context.\n", encoding="utf-8")

            # Task A pauses on needs_human, leaving its recovery ledger in .orchestrator/runs/
            def pause_a_runner(agent, role, prompt, run_cwd, **kw):
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"status": "needs_human", "summary": "Paused A", "questions": ["Proceed?"]},
                    session_id="sess-a",
                )

            with self.assertRaises(orchestrator.HumanInputRequired):
                orchestrator.run_code(
                    prompt="Task A",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=repo,
                    runner=pause_a_runner,
                    input_fn=lambda _: "q",
                )
            task_a_ledger = next((repo / ".orchestrator" / "runs").glob("*.json"))

            # dry-run must not remove Task A's ledger
            rc_dry = orchestrator.run_code(
                prompt="Preview",
                spec_path=None,
                verify_cmd=None,
                author=adapters.AgentChoice("claude"),
                reviewer=adapters.AgentChoice("codex"),
                fixer=adapters.AgentChoice("claude"),
                cwd=repo,
                dry_run=True,
            )
            self.assertEqual(rc_dry, 0)
            self.assertTrue(task_a_ledger.exists())

            # Task B finishes and is approved in non-interactive mode -> keeps its approved ledger
            # and suggests deletion instead of auto-deleting.
            def ok_runner(agent, role, prompt, run_cwd, **kw):
                if role == "code":
                    (repo / "a.py").write_text("2\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="s-b")
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"approved": True, "summary": "ok", "blocking": [], "non_blocking": []},
                )

            non_tty_stderr = io.StringIO()
            with contextlib.redirect_stderr(non_tty_stderr):
                rc_b = orchestrator.run_code(
                    prompt="Task B",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=repo,
                    runner=ok_runner,
                )
            self.assertEqual(rc_b, 0)
            ledgers_after_b = sorted((repo / ".orchestrator" / "runs").glob("*.json"))
            self.assertEqual(len(ledgers_after_b), 2)
            task_b_ledger = next(p for p in ledgers_after_b if p != task_a_ledger)
            self.assertEqual(json.loads(task_b_ledger.read_text(encoding="utf-8"))["status"], "approved")
            self.assertIn("Saved run file(s):", non_tty_stderr.getvalue())
            self.assertIn(str(task_b_ledger), non_tty_stderr.getvalue())
            self.assertIn("Suggested cleanup", non_tty_stderr.getvalue())
            self.assertTrue(project_md.exists())

            # Interactive decline ('n') keeps the newly approved ledger and does not touch Task A
            decline_stderr = io.StringIO()
            decline_prompts: list[str] = []
            with contextlib.redirect_stderr(decline_stderr):
                rc_b_decline = orchestrator.run_code(
                    prompt="Task B decline",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=repo,
                    runner=ok_runner,
                    input_fn=lambda p: (decline_prompts.append(p), "n")[1],
                )
            self.assertEqual(rc_b_decline, 0)
            self.assertEqual(decline_prompts, ["Delete finished run file(s)? [y/N]: "])
            self.assertIn("Kept run file(s).", decline_stderr.getvalue())
            ledgers_after_decline = sorted((repo / ".orchestrator" / "runs").glob("*.json"))
            self.assertEqual(len(ledgers_after_decline), 3)
            task_b_decline_ledger = next(
                p for p in ledgers_after_decline if p not in (task_a_ledger, task_b_ledger)
            )
            self.assertEqual(
                json.loads(task_b_decline_ledger.read_text(encoding="utf-8"))["status"], "approved"
            )

            # Interactive agreement ('y') removes ONLY this run's ledger; Task A and earlier ledgers stay intact.
            agree_stderr = io.StringIO()
            with contextlib.redirect_stderr(agree_stderr):
                rc_b_agree = orchestrator.run_code(
                    prompt="Task B agree",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=repo,
                    runner=ok_runner,
                    input_fn=lambda _: "y",
                )
            self.assertEqual(rc_b_agree, 0)
            self.assertIn("Deleted run file(s).", agree_stderr.getvalue())
            self.assertEqual(
                sorted((repo / ".orchestrator" / "runs").glob("*.json")),
                sorted([task_a_ledger, task_b_ledger, task_b_decline_ledger]),
            )

            # Remove the kept Task B ledgers before checking directory cleanup when Task A finishes.
            task_b_ledger.unlink()
            task_b_decline_ledger.unlink()

            # Now resume Task A to approval with user agreeing ('yes') -> removes both Task A's resumed
            # ledger and original recovery ledger, then removes now-empty .orchestrator/runs while keeping project.md.
            rc_a = orchestrator.run_resume(
                ledger_path=task_a_ledger,
                runner=ok_runner,
                input_fn=lambda _: "yes",
            )
            self.assertEqual(rc_a, 0)
            self.assertFalse((repo / ".orchestrator" / "runs").exists())
            self.assertTrue(project_md.exists())
            self.assertEqual(project_md.read_text(encoding="utf-8"), "Keep this project context.\n")

            # Real foreground TTY path (stderr TTY, stdout redirected) writes prompt to stderr, not stdout.
            class _TtyStringIO(io.StringIO):
                def isatty(self) -> bool:
                    return True

            tty_lines = iter(["\n", "y\n"])
            tty_stdout = io.StringIO()
            tty_stderr = _TtyStringIO()
            with (
                mock.patch.object(sys.stdin, "isatty", return_value=True),
                mock.patch.object(sys.stdin, "fileno", return_value=0),
                mock.patch("orchestrator.os.tcgetpgrp", return_value=4242),
                mock.patch("orchestrator.os.getpgrp", return_value=4242),
                mock.patch.object(sys.stdin, "readline", side_effect=lambda: next(tty_lines)),
                contextlib.redirect_stdout(tty_stdout),
                contextlib.redirect_stderr(tty_stderr),
            ):
                rc_tty_keep = orchestrator.run_code(
                    prompt="Task TTY keep",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=repo,
                    runner=ok_runner,
                )
                self.assertEqual(rc_tty_keep, 0)
                tty_kept = list((repo / ".orchestrator" / "runs").glob("*.json"))
                self.assertEqual(len(tty_kept), 1)
                self.assertEqual(json.loads(tty_kept[0].read_text(encoding="utf-8"))["status"], "approved")

                rc_tty_del = orchestrator.run_code(
                    prompt="Task TTY delete",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=repo,
                    runner=ok_runner,
                )
                self.assertEqual(rc_tty_del, 0)
                # Only the 'y' run's ledger was deleted; the previously kept ledger stays intact.
                self.assertEqual(list((repo / ".orchestrator" / "runs").glob("*.json")), tty_kept)
                tty_kept[0].unlink()
            self.assertEqual(tty_stdout.getvalue(), "")
            self.assertIn("Delete finished run file(s)? [y/N]: ", tty_stderr.getvalue())

            # Spec mode also suggests deletion and deletes only when the user agrees
            def spec_ok_runner(agent, role, prompt, run_cwd, **kw):
                if role == "spec":
                    (repo / "spec.md").write_text("# Spec\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="s-sp")
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"approved": True, "summary": "ok", "blocking": [], "non_blocking": []},
                )

            rc_spec_keep = orchestrator.run_spec(
                prompt="Write spec keep",
                out_path=Path("spec.md"),
                author=adapters.AgentChoice("claude"),
                reviewer=adapters.AgentChoice("codex"),
                fixer=adapters.AgentChoice("claude"),
                cwd=repo,
                runner=spec_ok_runner,
                input_fn=lambda _: "n",
            )
            self.assertEqual(rc_spec_keep, 0)
            spec_kept = list((repo / ".orchestrator" / "runs").glob("*.json"))
            self.assertEqual(len(spec_kept), 1)
            self.assertEqual(json.loads(spec_kept[0].read_text(encoding="utf-8"))["status"], "approved")
            spec_kept[0].unlink()

            rc_spec_del = orchestrator.run_spec(
                prompt="Write spec del",
                out_path=Path("spec.md"),
                author=adapters.AgentChoice("claude"),
                reviewer=adapters.AgentChoice("codex"),
                fixer=adapters.AgentChoice("claude"),
                cwd=repo,
                runner=spec_ok_runner,
                input_fn=lambda _: "y",
            )
            self.assertEqual(rc_spec_del, 0)
            self.assertFalse((repo / ".orchestrator" / "runs").exists())

            # Cleanup OSError after approval logs a warning and still returns 0 without marking failed
            warn_stderr = io.StringIO()
            with (
                mock.patch.object(orchestrator.RunLedger, "cleanup", side_effect=PermissionError("denied")),
                contextlib.redirect_stderr(warn_stderr),
            ):
                rc_warn = orchestrator.run_code(
                    prompt="Task perm warn",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=repo,
                    runner=ok_runner,
                    input_fn=lambda _: "y",
                )
            self.assertEqual(rc_warn, 0)
            self.assertIn("Warning: failed to delete run file(s)", warn_stderr.getvalue())
            warn_ledgers = list((repo / ".orchestrator" / "runs").glob("*.json"))
            self.assertEqual(len(warn_ledgers), 1)
            self.assertEqual(json.loads(warn_ledgers[0].read_text(encoding="utf-8"))["status"], "approved")
            warn_ledgers[0].unlink()

            # Untrusted resumed_ledgers entries inside a checkpoint JSON must never be deleted even when user agrees
            runs_dir = repo / ".orchestrator" / "runs"
            runs_dir.mkdir(parents=True, exist_ok=True)
            unrelated_ledger = runs_dir / "unrelated-task.json"
            unrelated_ledger.write_text('{"status": "needs_human"}\n', encoding="utf-8")
            crafted_ledger = runs_dir / "crafted.json"
            crafted_ledger.write_text(
                json.dumps(
                    {
                        "task": "code",
                        "status": "needs_human",
                        "meta": {
                            "cwd": str(repo),
                            "extra_dirs": [],
                            "prompt": "Crafted",
                            "author": "claude",
                            "reviewer": "codex",
                            "fixer": "claude",
                            "max_rounds": 3,
                            "resumed_ledgers": [str(unrelated_ledger)],
                        },
                        "steps": [],
                    }
                ),
                encoding="utf-8",
            )
            rc_crafted = orchestrator.run_resume(
                ledger_path=crafted_ledger, runner=ok_runner, input_fn=lambda _: "y"
            )
            self.assertEqual(rc_crafted, 0)
            self.assertFalse(crafted_ledger.exists())
            self.assertTrue(unrelated_ledger.exists())

    def test_cleanup_prompt_fg_bg_stderr_resume_guard_and_exact_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"a.py": "1\n"})

            def ok_runner(agent, role, prompt, run_cwd, **kw):
                if role == "code":
                    (repo / "a.py").write_text("2\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="s-ok")
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"approved": True, "summary": "ok", "blocking": [], "non_blocking": []},
                )

            # 1. Background job with TTY stdin (tcgetpgrp != getpgrp) must NOT prompt/read stdin
            bg_stderr = io.StringIO()
            bg_stdout = io.StringIO()
            with (
                mock.patch.object(sys.stdin, "isatty", return_value=True),
                mock.patch.object(sys.stdin, "fileno", return_value=0),
                mock.patch("orchestrator.os.tcgetpgrp", return_value=9999),
                mock.patch("orchestrator.os.getpgrp", return_value=4242),
                mock.patch.object(
                    sys.stdin, "readline", side_effect=AssertionError("background job must not read stdin")
                ),
                contextlib.redirect_stdout(bg_stdout),
                contextlib.redirect_stderr(bg_stderr),
            ):
                self.assertFalse(orchestrator._is_interactive_stdin())
                rc_bg = orchestrator.run_code(
                    prompt="Background approved run",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=repo,
                    runner=ok_runner,
                )
            self.assertEqual(rc_bg, 0)
            self.assertEqual(bg_stdout.getvalue(), "")
            self.assertIn("Suggested cleanup", bg_stderr.getvalue())
            self.assertNotIn("Delete finished run file(s)?", bg_stderr.getvalue())
            approved_ledger = next((repo / ".orchestrator" / "runs").glob("*.json"))
            self.assertEqual(json.loads(approved_ledger.read_text(encoding="utf-8"))["status"], "approved")

            # tcgetpgrp OSError (e.g. ENOTTY / detached terminal) also returns False
            with (
                mock.patch.object(sys.stdin, "isatty", return_value=True),
                mock.patch.object(sys.stdin, "fileno", return_value=0),
                mock.patch("orchestrator.os.tcgetpgrp", side_effect=OSError("ENOTTY")),
            ):
                self.assertFalse(orchestrator._is_interactive_stdin())

            # 2. Resuming an already-approved ledger is rejected before invoking any agent or verify step
            resume_called = False

            def should_not_run(*args, **kwargs):
                nonlocal resume_called
                resume_called = True
                raise AssertionError("agent must not be invoked for approved ledger")

            with self.assertRaisesRegex(ValueError, "already approved"):
                orchestrator.run_resume(ledger_path=approved_ledger, runner=should_not_run)
            self.assertFalse(resume_called)
            # CLI main() reports error and exits 2 (including --dry-run) without creating new ledgers
            ledgers_before = set((repo / ".orchestrator" / "runs").glob("*.json"))
            err_buf = io.StringIO()
            with (
                mock.patch("orchestrator.run_agent", side_effect=should_not_run),
                contextlib.redirect_stderr(err_buf),
            ):
                self.assertEqual(orchestrator.main(["resume", str(approved_ledger)]), 2)
                self.assertEqual(orchestrator.main(["resume", str(approved_ledger), "--dry-run"]), 2)
            self.assertIn("already approved", err_buf.getvalue())
            self.assertFalse(resume_called)
            self.assertEqual(set((repo / ".orchestrator" / "runs").glob("*.json")), ledgers_before)
            approved_ledger.unlink()

            # 3. Deleting on user confirmation removes ONLY the exact files displayed to the user:
            #    if a resumed checkpoint was missing when listed and reappears during the prompt, keep it.
            ledger = orchestrator.RunLedger(repo, "code", "exact-targets", {"cwd": str(repo)})
            ledger.finish("approved", flush=True)
            reappearing = repo / ".orchestrator" / "runs" / "reappearing-checkpoint.json"
            self.assertFalse(reappearing.exists())

            confirm_stderr = io.StringIO()

            def recreate_during_prompt(prompt: str) -> str:
                self.assertEqual(prompt, "Delete finished run file(s)? [y/N]: ")
                reappearing.write_text('{"status": "needs_human"}\n', encoding="utf-8")
                return "y"

            with contextlib.redirect_stderr(confirm_stderr):
                orchestrator._finish_approved_run(
                    ledger, resumed_ledger=reappearing, input_fn=recreate_during_prompt
                )
            self.assertNotIn(str(reappearing), confirm_stderr.getvalue())
            self.assertFalse(ledger.path.exists())
            self.assertTrue(reappearing.exists(), "unlisted file reappearing during prompt must not be deleted")
            reappearing.unlink()

            # 4. Foreground TTY stdin with stderr redirected (2>run.log):
            #    a) stdout is still a TTY -> file list and question appear on stdout and accept input.
            class _TtyStringIO(io.StringIO):
                def isatty(self) -> bool:
                    return True

            out_tty = _TtyStringIO()
            err_log = io.StringIO()
            with (
                mock.patch.object(sys.stdin, "isatty", return_value=True),
                mock.patch.object(sys.stdin, "fileno", return_value=0),
                mock.patch("orchestrator.os.tcgetpgrp", return_value=4242),
                mock.patch("orchestrator.os.getpgrp", return_value=4242),
                mock.patch.object(sys.stdin, "readline", return_value="y\n"),
                contextlib.redirect_stdout(out_tty),
                contextlib.redirect_stderr(err_log),
            ):
                rc_err_redir = orchestrator.run_code(
                    prompt="Stderr redirected stdout tty",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=repo,
                    runner=ok_runner,
                )
            self.assertEqual(rc_err_redir, 0)
            self.assertIn("Saved run file(s):", out_tty.getvalue())
            self.assertIn("Delete finished run file(s)? [y/N]: ", out_tty.getvalue())
            self.assertIn("Deleted run file(s).", out_tty.getvalue())
            self.assertFalse((repo / ".orchestrator" / "runs").exists())

            #    b) BOTH stdout and stderr redirected -> neither output stream is a TTY, so do NOT wait for stdin.
            out_redir = io.StringIO()
            err_redir = io.StringIO()
            with (
                mock.patch.object(sys.stdin, "isatty", return_value=True),
                mock.patch.object(sys.stdin, "fileno", return_value=0),
                mock.patch("orchestrator.os.tcgetpgrp", return_value=4242),
                mock.patch("orchestrator.os.getpgrp", return_value=4242),
                mock.patch.object(
                    sys.stdin, "readline", side_effect=AssertionError("must not wait when prompt is invisible")
                ),
                contextlib.redirect_stdout(out_redir),
                contextlib.redirect_stderr(err_redir),
            ):
                rc_both_redir = orchestrator.run_code(
                    prompt="Both redirected",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=repo,
                    runner=ok_runner,
                )
            self.assertEqual(rc_both_redir, 0)
            self.assertEqual(out_redir.getvalue(), "")
            self.assertIn("Suggested cleanup", err_redir.getvalue())
            self.assertNotIn("Delete finished run file(s)?", err_redir.getvalue())
            for p in (repo / ".orchestrator" / "runs").glob("*.json"):
                p.unlink()

            # 5. Resuming a stopped local checkpoint to approval (declining cleanup) prevents resuming
            #    both the original checkpoint AND earlier ancestor checkpoints in a multi-hop chain.
            def stop_on_review(agent, role, prompt, run_cwd, **kw):
                if role == "code":
                    (repo / "a.py").write_text("3\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="s-hop")
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={
                        "approved": False,
                        "summary": "Needs work",
                        "blocking": [{"location": "a.py:1", "issue": "bad", "suggested_fix": "fix"}],
                        "non_blocking": [],
                    },
                    session_id="r-hop",
                )

            rc_stop1 = orchestrator.run_code(
                prompt="Chain task",
                spec_path=None,
                verify_cmd=None,
                author=adapters.AgentChoice("claude"),
                reviewer=adapters.AgentChoice("codex"),
                fixer=adapters.AgentChoice("claude"),
                cwd=repo,
                max_rounds=1,
                runner=stop_on_review,
            )
            self.assertEqual(rc_stop1, 1)
            cp1 = next((repo / ".orchestrator" / "runs").glob("*.json"))

            # Hop 2 also stops at max_rounds=1
            before_hop2 = {cp1}
            rc_stop2 = orchestrator.run_resume(ledger_path=cp1, max_rounds=1, runner=stop_on_review)
            self.assertEqual(rc_stop2, 1)
            cp2 = next(iter(set((repo / ".orchestrator" / "runs").glob("*.json")) - before_hop2))

            # Hop 3 approves and user declines deletion -> cp2 is marked approved, cp3 links cp1+cp2
            before_hop3 = {cp1, cp2}
            rc_approve3 = orchestrator.run_resume(
                ledger_path=cp2, max_rounds=2, runner=ok_runner, input_fn=lambda _: "n"
            )
            self.assertEqual(rc_approve3, 0)
            cp3 = next(iter(set((repo / ".orchestrator" / "runs").glob("*.json")) - before_hop3))
            self.assertEqual(json.loads(cp2.read_text(encoding="utf-8"))["status"], "approved")
            self.assertEqual(json.loads(cp3.read_text(encoding="utf-8"))["status"], "approved")

            # Attempting to resume cp3, cp2, or ancestor cp1 must be rejected without invoking runner
            for finished_cp in (cp3, cp2, cp1):
                with self.assertRaisesRegex(ValueError, "already (approved|completed)"):
                    orchestrator.run_resume(ledger_path=finished_cp, runner=should_not_run)
            self.assertFalse(resume_called)

            # Even if cp3 is manually deleted later, cp2 and ancestor cp1 still record status='approved'
            cp3.unlink()
            for finished_cp in (cp2, cp1):
                with self.assertRaisesRegex(ValueError, "already approved"):
                    orchestrator.run_resume(ledger_path=finished_cp, runner=should_not_run)
            self.assertFalse(resume_called)
            cp2.unlink()
            cp1.unlink()

            # 5b. Multi-hop chain A -> B -> C approved WITH user accepting cleanup ('y'):
            #     C and B are deleted, while surviving ancestor A is marked approved before cleanup.
            self.assertEqual(
                orchestrator.run_code(
                    prompt="Chain cleanup task",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=repo,
                    max_rounds=1,
                    runner=stop_on_review,
                ),
                1,
            )
            chain_a = next((repo / ".orchestrator" / "runs").glob("*.json"))
            self.assertEqual(orchestrator.run_resume(ledger_path=chain_a, max_rounds=1, runner=stop_on_review), 1)
            chain_b = next(iter(set((repo / ".orchestrator" / "runs").glob("*.json")) - {chain_a}))
            self.assertEqual(
                orchestrator.run_resume(
                    ledger_path=chain_b, max_rounds=2, runner=ok_runner, input_fn=lambda _: "y"
                ),
                0,
            )
            self.assertFalse(chain_b.exists())
            self.assertEqual(list((repo / ".orchestrator" / "runs").glob("*.json")), [chain_a])
            self.assertEqual(json.loads(chain_a.read_text(encoding="utf-8"))["status"], "approved")
            with self.assertRaisesRegex(ValueError, "already approved"):
                orchestrator.run_resume(ledger_path=chain_a, runner=should_not_run)
            self.assertFalse(resume_called)
            chain_a.unlink()

            # 6. Replacing a checkpoint pathname with an unrelated stopped checkpoint during review
            #    must NOT mark the unrelated checkpoint as approved when cleanup is declined.
            self.assertEqual(
                orchestrator.run_code(
                    prompt="Original task",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=repo,
                    max_rounds=1,
                    runner=stop_on_review,
                ),
                1,
            )
            orig_cp = next((repo / ".orchestrator" / "runs").glob("*.json"))
            unrelated_payload = json.loads(orig_cp.read_text(encoding="utf-8"))
            unrelated_payload["run_id"] = "unrel999"
            unrelated_payload["status"] = "max_rounds_exceeded"
            unrelated_payload["meta"]["prompt"] = "Unrelated stopped task"

            def swap_checkpoint_during_review(agent, role, prompt, run_cwd, **kw):
                orig_cp.write_text(json.dumps(unrelated_payload, indent=2) + "\n", encoding="utf-8")
                return ok_runner(agent, role, prompt, run_cwd, **kw)

            # 6a. Replacing a checkpoint pathname with an unrelated stopped checkpoint during review
            #     must NOT mark it approved AND must NOT list or delete it even when user confirms 'y'.
            swap_stderr = io.StringIO()
            with contextlib.redirect_stderr(swap_stderr):
                self.assertEqual(
                    orchestrator.run_resume(
                        ledger_path=orig_cp,
                        max_rounds=2,
                        runner=swap_checkpoint_during_review,
                        input_fn=lambda _: "y",
                    ),
                    0,
                )
            # Replaced checkpoint was excluded from cleanup targets and kept intact; only the new ledger was deleted.
            self.assertNotIn(str(orig_cp), swap_stderr.getvalue())
            self.assertEqual(list((repo / ".orchestrator" / "runs").glob("*.json")), [orig_cp])
            self.assertEqual(json.loads(orig_cp.read_text(encoding="utf-8"))["run_id"], "unrel999")
            self.assertEqual(json.loads(orig_cp.read_text(encoding="utf-8"))["status"], "max_rounds_exceeded")

            # 6b. Replacing the checkpoint WHILE the cleanup prompt is open must skip deleting it on 'y'.
            prompt_swap_payload = json.loads(orig_cp.read_text(encoding="utf-8"))
            prompt_swap_payload["run_id"] = "unrel888"
            prompt_swap_payload["status"] = "max_rounds_exceeded"
            prompt_swap_payload["meta"]["prompt"] = "Swapped while prompt open"

            def swap_during_prompt(_prompt: str) -> str:
                orig_cp.write_text(json.dumps(prompt_swap_payload, indent=2) + "\n", encoding="utf-8")
                return "y"

            prompt_swap_stderr = io.StringIO()
            with contextlib.redirect_stderr(prompt_swap_stderr):
                self.assertEqual(
                    orchestrator.run_resume(
                        ledger_path=orig_cp,
                        max_rounds=2,
                        runner=ok_runner,
                        input_fn=swap_during_prompt,
                    ),
                    0,
                )
            self.assertIn("because its contents changed", prompt_swap_stderr.getvalue())
            self.assertEqual(list((repo / ".orchestrator" / "runs").glob("*.json")), [orig_cp])
            self.assertEqual(json.loads(orig_cp.read_text(encoding="utf-8"))["run_id"], "unrel888")
            self.assertEqual(json.loads(orig_cp.read_text(encoding="utf-8"))["status"], "max_rounds_exceeded")
            # Unrelated checkpoint can still be resumed cleanly
            self.assertEqual(
                orchestrator.run_resume(ledger_path=orig_cp, max_rounds=2, runner=ok_runner, input_fn=lambda _: "y"),
                0,
            )
            self.assertFalse((repo / ".orchestrator" / "runs").exists())

            # 7. Invalid UTF-8 sibling .json in .orchestrator/runs/ must not break resume or approval scan
            self.assertEqual(
                orchestrator.run_code(
                    prompt="UTF-8 resilience task",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=repo,
                    max_rounds=1,
                    runner=stop_on_review,
                ),
                1,
            )
            valid_cp = next((repo / ".orchestrator" / "runs").glob("*.json"))
            bad_utf8 = repo / ".orchestrator" / "runs" / "corrupt-bytes.json"
            bad_utf8.write_bytes(b"\xff\xfe\x00not-utf8")
            self.assertEqual(
                orchestrator.run_resume(ledger_path=valid_cp, max_rounds=2, runner=ok_runner, input_fn=lambda _: "y"),
                0,
            )
            self.assertFalse(valid_cp.exists())
            self.assertTrue(bad_utf8.exists())
            bad_utf8.unlink()

            # 8. Resuming a local checkpoint through a symlink tracks completion on the resolved target
            #    while preserving the symlink restriction against deleting it.
            self.assertEqual(
                orchestrator.run_code(
                    prompt="Symlink resume task",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=repo,
                    max_rounds=1,
                    runner=stop_on_review,
                ),
                1,
            )
            target_cp = next((repo / ".orchestrator" / "runs").glob("*.json"))
            link_cp = repo / "latest-checkpoint.json"
            link_cp.symlink_to(target_cp)
            self.assertEqual(
                orchestrator.run_resume(ledger_path=link_cp, max_rounds=2, runner=ok_runner, input_fn=lambda _: "y"),
                0,
            )
            # Symlink restriction: neither symlink nor resolved checkpoint deleted; only the new ledger was deleted.
            self.assertTrue(link_cp.is_symlink())
            self.assertTrue(target_cp.exists())
            self.assertEqual(list((repo / ".orchestrator" / "runs").glob("*.json")), [target_cp])
            # Completion WAS recorded on the resolved local checkpoint, blocking further resumes via either path.
            self.assertEqual(json.loads(target_cp.read_text(encoding="utf-8"))["status"], "approved")
            for finished_path in (link_cp, target_cp):
                with self.assertRaisesRegex(ValueError, "already approved"):
                    orchestrator.run_resume(ledger_path=finished_path, runner=should_not_run)
            self.assertFalse(resume_called)
            link_cp.unlink()
            target_cp.unlink()

            # 9. Read-only ancestor checkpoint: completion evidence is persisted independently of
            #    checkpoint permissions so confirmed cleanup ('y') can delete B and C while keeping
            #    read-only A unresumable both while read-only AND after write permission is restored.
            self.assertEqual(
                orchestrator.run_code(
                    prompt="Read-only ancestor task",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=repo,
                    max_rounds=1,
                    runner=stop_on_review,
                ),
                1,
            )
            ro_a = next((repo / ".orchestrator" / "runs").glob("*.json"))
            # Make A read-only BEFORE the very first resume and keep it read-only throughout!
            ro_a.chmod(0o444)
            try:
                self.assertEqual(orchestrator.run_resume(ledger_path=ro_a, max_rounds=1, runner=stop_on_review), 1)
                ro_b = next(iter(set((repo / ".orchestrator" / "runs").glob("*.json")) - {ro_a}))
                self.assertEqual(
                    orchestrator.run_resume(
                        ledger_path=ro_b, max_rounds=2, runner=ok_runner, input_fn=lambda _: "y"
                    ),
                    0,
                )
                # B and C were deleted on 'y'; only A remains among .json ledgers.
                self.assertFalse(ro_b.exists())
                self.assertEqual(list((repo / ".orchestrator" / "runs").glob("*.json")), [ro_a])
                # Resuming read-only A is rejected even after confirmed cleanup.
                with self.assertRaisesRegex(ValueError, "already completed"):
                    orchestrator.run_resume(ledger_path=ro_a, runner=should_not_run)
                self.assertFalse(resume_called)
            finally:
                ro_a.chmod(0o644)
            # Restoring write permission on A must STILL keep A unresumable!
            with self.assertRaisesRegex(ValueError, "already completed"):
                orchestrator.run_resume(ledger_path=ro_a, runner=should_not_run)
            self.assertFalse(resume_called)
            for p in (repo / ".orchestrator" / "runs").glob("*.json"):
                p.unlink()

            # 9b. Single-hop read-only checkpoint: restoring write permission after approval
            #     (even while the approval ledger remains or after deleting it) keeps it unresumable.
            self.assertEqual(
                orchestrator.run_code(
                    prompt="Single-hop read-only task",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=repo,
                    max_rounds=1,
                    runner=stop_on_review,
                ),
                1,
            )
            ro_single = next((repo / ".orchestrator" / "runs").glob("*.json"))
            ro_single.chmod(0o444)
            try:
                self.assertEqual(
                    orchestrator.run_resume(
                        ledger_path=ro_single, max_rounds=2, runner=ok_runner, input_fn=lambda _: "n"
                    ),
                    0,
                )
                ro_single_approved = next(
                    iter(set((repo / ".orchestrator" / "runs").glob("*.json")) - {ro_single})
                )
            finally:
                ro_single.chmod(0o644)
            # Writable again while approval ledger remains -> still rejected
            with self.assertRaisesRegex(ValueError, "already completed"):
                orchestrator.run_resume(ledger_path=ro_single, runner=should_not_run)
            self.assertFalse(resume_called)
            # Even if the approval ledger is manually removed -> still rejected via lineage store
            ro_single_approved.unlink()
            with self.assertRaisesRegex(ValueError, "already completed"):
                orchestrator.run_resume(ledger_path=ro_single, runner=should_not_run)
            self.assertFalse(resume_called)
            ro_single.unlink()

            # 9c. Fallback when BOTH an ancestor checkpoint AND .lineage are unwritable:
            #     the newly approved ledger itself is retained on 'y' as the completion record.
            self.assertEqual(
                orchestrator.run_code(
                    prompt="Double read-only fallback task",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=repo,
                    max_rounds=1,
                    runner=stop_on_review,
                ),
                1,
            )
            ro2_a = next((repo / ".orchestrator" / "runs").glob("*.json"))
            self.assertEqual(orchestrator.run_resume(ledger_path=ro2_a, max_rounds=1, runner=stop_on_review), 1)
            ro2_b = next(iter(set((repo / ".orchestrator" / "runs").glob("*.json")) - {ro2_a}))
            lineage_file = repo / ".orchestrator" / "runs" / orchestrator.LINEAGE_STORE_NAME
            ro2_a.chmod(0o444)
            lineage_file.chmod(0o444)
            try:
                ro2_stderr = io.StringIO()
                with contextlib.redirect_stderr(ro2_stderr):
                    self.assertEqual(
                        orchestrator.run_resume(
                            ledger_path=ro2_b, max_rounds=2, runner=ok_runner, input_fn=lambda _: "y"
                        ),
                        0,
                    )
                self.assertIn("Retaining ", ro2_stderr.getvalue())
                surviving_ro2 = sorted((repo / ".orchestrator" / "runs").glob("*.json"))
                self.assertEqual(len(surviving_ro2), 3)
                with self.assertRaisesRegex(ValueError, "already completed"):
                    orchestrator.run_resume(ledger_path=ro2_a, runner=should_not_run)
                self.assertFalse(resume_called)
            finally:
                if lineage_file.exists():
                    lineage_file.chmod(0o644)
                ro2_a.chmod(0o644)
            # Even after restoring write permission, retained ro2_b/ro2_c still block resuming ro2_a
            with self.assertRaisesRegex(ValueError, "already completed"):
                orchestrator.run_resume(ledger_path=ro2_a, runner=should_not_run)
            self.assertFalse(resume_called)
            for p in (repo / ".orchestrator" / "runs").glob("*.json"):
                p.unlink()

            # 10. Unverified ancestry in a checkpoint (incorrect ID in resumed_from_run_ids or forged
            #     resumed_from pointing at an unrelated workflow) must NOT mark the unrelated workflow approved.
            self.assertEqual(
                orchestrator.run_code(
                    prompt="Unrelated workflow U",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=repo,
                    max_rounds=1,
                    runner=stop_on_review,
                ),
                1,
            )
            unrelated_u = next((repo / ".orchestrator" / "runs").glob("*.json"))
            u_raw = unrelated_u.read_bytes()
            u_data = json.loads(u_raw.decode("utf-8"))
            u_rid = u_data["run_id"]
            u_digest = orchestrator.hashlib.sha256(u_raw).hexdigest()

            before_x = {unrelated_u}
            self.assertEqual(
                orchestrator.run_code(
                    prompt="Separate workflow X",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=repo,
                    max_rounds=1,
                    runner=stop_on_review,
                ),
                1,
            )
            cp_x = next(iter(set((repo / ".orchestrator" / "runs").glob("*.json")) - before_x))
            # Inject bogus legacy resumed_from_run_ids AND a forged resumed_from pointing at unrelated U
            x_data = json.loads(cp_x.read_text(encoding="utf-8"))
            x_data["meta"]["resumed_from_run_ids"] = [u_rid]
            x_data["meta"]["resumed_from"] = {"run_id": u_rid, "digest": u_digest}
            cp_x.write_text(json.dumps(x_data, indent=2) + "\n", encoding="utf-8")

            self.assertEqual(
                orchestrator.run_resume(ledger_path=cp_x, max_rounds=2, runner=ok_runner, input_fn=lambda _: "n"),
                0,
            )
            # Unrelated workflow U must remain untouched and still resumable!
            self.assertEqual(json.loads(unrelated_u.read_text(encoding="utf-8"))["status"], "max_rounds_exceeded")
            self.assertEqual(
                orchestrator.run_resume(
                    ledger_path=unrelated_u, max_rounds=2, runner=ok_runner, input_fn=lambda _: "y"
                ),
                0,
            )
            for p in (repo / ".orchestrator" / "runs").glob("*.json"):
                p.unlink()

            # 11. Four-run chain A -> B -> C -> D with intermediate B deleted before D runs,
            #     then user accepts cleanup ('y') on D: A must still be marked approved and unresumable.
            self.assertEqual(
                orchestrator.run_code(
                    prompt="Four-hop missing-middle task",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=repo,
                    max_rounds=1,
                    runner=stop_on_review,
                ),
                1,
            )
            hop_a = next((repo / ".orchestrator" / "runs").glob("*.json"))
            self.assertEqual(orchestrator.run_resume(ledger_path=hop_a, max_rounds=1, runner=stop_on_review), 1)
            hop_b = next(iter(set((repo / ".orchestrator" / "runs").glob("*.json")) - {hop_a}))
            self.assertEqual(orchestrator.run_resume(ledger_path=hop_b, max_rounds=1, runner=stop_on_review), 1)
            hop_c = next(iter(set((repo / ".orchestrator" / "runs").glob("*.json")) - {hop_a, hop_b}))
            # Delete intermediate B before resuming C into D
            hop_b.unlink()
            self.assertEqual(
                orchestrator.run_resume(
                    ledger_path=hop_c, max_rounds=2, runner=ok_runner, input_fn=lambda _: "y"
                ),
                0,
            )
            self.assertFalse(hop_c.exists())
            self.assertEqual(list((repo / ".orchestrator" / "runs").glob("*.json")), [hop_a])
            self.assertEqual(json.loads(hop_a.read_text(encoding="utf-8"))["status"], "approved")
            with self.assertRaisesRegex(ValueError, "already approved"):
                orchestrator.run_resume(ledger_path=hop_a, runner=should_not_run)
            self.assertFalse(resume_called)
            hop_a.unlink()

            # 12. Two independent runs with IDENTICAL task, directory, prompt, and output:
            #     even a forged parent link carrying the independent run's exact run_id and lineage hash
            #     must NOT mark the independent run approved because it lacks an orchestrator forward link.
            self.assertEqual(
                orchestrator.run_code(
                    prompt="Identical prompt task",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=repo,
                    max_rounds=1,
                    runner=stop_on_review,
                ),
                1,
            )
            indep_1 = next((repo / ".orchestrator" / "runs").glob("*.json"))
            indep_1_data = json.loads(indep_1.read_text(encoding="utf-8"))
            indep_1_rid = indep_1_data["run_id"]
            indep_1_ldig = orchestrator._checkpoint_lineage_digest(indep_1_data)

            self.assertEqual(
                orchestrator.run_code(
                    prompt="Identical prompt task",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=repo,
                    max_rounds=1,
                    runner=stop_on_review,
                ),
                1,
            )
            indep_2 = next(iter(set((repo / ".orchestrator" / "runs").glob("*.json")) - {indep_1}))
            indep_2_data = json.loads(indep_2.read_text(encoding="utf-8"))
            indep_2_data["meta"]["resumed_from"] = {"run_id": indep_1_rid, "digest": indep_1_ldig}
            indep_2_data["meta"]["resumed_chain"] = [{"run_id": indep_1_rid, "digest": indep_1_ldig}]
            indep_2.write_text(json.dumps(indep_2_data, indent=2) + "\n", encoding="utf-8")

            self.assertEqual(
                orchestrator.run_resume(
                    ledger_path=indep_2, max_rounds=2, runner=ok_runner, input_fn=lambda _: "n"
                ),
                0,
            )
            # Independent run 1 must remain stopped and resumable!
            self.assertEqual(json.loads(indep_1.read_text(encoding="utf-8"))["status"], "max_rounds_exceeded")
            self.assertEqual(
                orchestrator.run_resume(
                    ledger_path=indep_1, max_rounds=2, runner=ok_runner, input_fn=lambda _: "y"
                ),
                0,
            )
            for p in (repo / ".orchestrator" / "runs").glob("*.json"):
                p.unlink()

            # 13. Atomic checkpoint update: a simulated partial write failure during approval update
            #     must leave the original checkpoint intact as valid JSON with no leftover .tmp files,
            #     and retain the newly approved ledger as the completion record.
            self.assertEqual(
                orchestrator.run_code(
                    prompt="Atomic write test",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=repo,
                    max_rounds=1,
                    runner=stop_on_review,
                ),
                1,
            )
            atomic_cp = next((repo / ".orchestrator" / "runs").glob("*.json"))
            real_fdopen = orchestrator.os.fdopen
            real_atomic = orchestrator._atomic_write_bytes

            def fail_mid_write_on_atomic_cp(target: Path, data: bytes) -> None:
                if target.resolve() == atomic_cp.resolve() and b'"status": "approved"' in data:
                    class _PartialFailWriter:
                        def __init__(self, f):
                            self._f = f

                        def write(self, b: bytes) -> int:
                            self._f.write(b[:12])
                            raise OSError("simulated disk full mid-write")

                        def flush(self) -> None:
                            self._f.flush()

                        def fileno(self) -> int:
                            return self._f.fileno()

                        def __enter__(self):
                            return self

                        def __exit__(self, *args):
                            self._f.close()

                    with mock.patch("orchestrator.os.fdopen", side_effect=lambda fd, mode: _PartialFailWriter(real_fdopen(fd, mode))):
                        return real_atomic(target, data)
                return real_atomic(target, data)

            atomic_stderr = io.StringIO()
            with (
                mock.patch("orchestrator._atomic_write_bytes", side_effect=fail_mid_write_on_atomic_cp),
                contextlib.redirect_stderr(atomic_stderr),
            ):
                self.assertEqual(
                    orchestrator.run_resume(
                        ledger_path=atomic_cp, max_rounds=2, runner=ok_runner, input_fn=lambda _: "n"
                    ),
                    0,
                )
            # Original checkpoint must still be valid, un-truncated JSON with its stopped status
            parsed_atomic = json.loads(atomic_cp.read_text(encoding="utf-8"))
            self.assertEqual(parsed_atomic["status"], "max_rounds_exceeded")
            # No leftover .tmp files in .orchestrator/runs/
            self.assertEqual(list((repo / ".orchestrator" / "runs").glob("*.tmp")), [])
            # Completion evidence was persisted and blocks resuming atomic_cp
            self.assertIn("failed to update resumed checkpoint", atomic_stderr.getvalue())
            with self.assertRaisesRegex(ValueError, "already completed"):
                orchestrator.run_resume(ledger_path=atomic_cp, runner=should_not_run)
            self.assertFalse(resume_called)
            for p in (repo / ".orchestrator" / "runs").glob("*.json"):
                p.unlink()

            # 14. Full lineage verification before blocking resume: an unrelated approved ledger
            #     borrowing the run_id of a real stopped child (with an invalid digest OR even with
            #     the child's real digest, without a verified child -> approved link) must NOT block
            #     resuming the valid parent checkpoint — both with and without .lineage present.
            self.assertEqual(
                orchestrator.run_code(
                    prompt="Borrowed child link task",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=repo,
                    max_rounds=1,
                    runner=stop_on_review,
                ),
                1,
            )
            parent_a = next((repo / ".orchestrator" / "runs").glob("*.json"))
            self.assertEqual(orchestrator.run_resume(ledger_path=parent_a, max_rounds=1, runner=stop_on_review), 1)
            child_b = next(iter(set((repo / ".orchestrator" / "runs").glob("*.json")) - {parent_a}))
            parent_a_data = json.loads(parent_a.read_text(encoding="utf-8"))
            child_b_data = json.loads(child_b.read_text(encoding="utf-8"))
            a_rid = parent_a_data["run_id"]
            a_ldig = orchestrator._checkpoint_lineage_digest(parent_a_data)
            b_rid = child_b_data["run_id"]
            b_ldig = orchestrator._checkpoint_lineage_digest(child_b_data)
            self.assertIn(b_rid, parent_a_data.get("resumed_by", []))

            # Create an unrelated approved ledger for the exact same workflow/prompt
            before_unrel = {parent_a, child_b}
            self.assertEqual(
                orchestrator.run_code(
                    prompt="Borrowed child link task",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=repo,
                    max_rounds=1,
                    runner=ok_runner,
                    input_fn=lambda _: "n",
                ),
                0,
            )
            unrel_approved = next(iter(set((repo / ".orchestrator" / "runs").glob("*.json")) - before_unrel))
            unrel_data = json.loads(unrel_approved.read_text(encoding="utf-8"))

            # Case 14a: borrowed child_b run_id with an INVALID digest + valid parent_a link
            unrel_data["meta"]["resumed_from"] = {"run_id": b_rid, "digest": "0" * 64}
            unrel_data["meta"]["resumed_chain"] = [
                {"run_id": b_rid, "digest": "0" * 64},
                {"run_id": a_rid, "digest": a_ldig},
            ]
            unrel_approved.write_text(json.dumps(unrel_data, indent=2) + "\n", encoding="utf-8")
            self.assertEqual(
                orchestrator.run_resume(ledger_path=parent_a, max_rounds=1, dry_run=True, runner=ok_runner),
                0,
            )

            # Case 14b: borrowed child_b run_id with child_b's REAL digest (still no link from B -> unrel)
            unrel_data["meta"]["resumed_from"] = {"run_id": b_rid, "digest": b_ldig}
            unrel_data["meta"]["resumed_chain"] = [
                {"run_id": b_rid, "digest": b_ldig},
                {"run_id": a_rid, "digest": a_ldig},
            ]
            unrel_approved.write_text(json.dumps(unrel_data, indent=2) + "\n", encoding="utf-8")
            self.assertEqual(
                orchestrator.run_resume(ledger_path=parent_a, max_rounds=1, dry_run=True, runner=ok_runner),
                0,
            )

            # Case 14c: same check with .lineage removed (pure in-ledger verification)
            lineage_store = repo / ".orchestrator" / "runs" / orchestrator.LINEAGE_STORE_NAME
            if lineage_store.exists():
                lineage_store.unlink()
            self.assertEqual(
                orchestrator.run_resume(ledger_path=parent_a, max_rounds=1, dry_run=True, runner=ok_runner),
                0,
            )
            # And actual non-dry-run resume of parent_a succeeds cleanly!
            self.assertEqual(
                orchestrator.run_resume(ledger_path=parent_a, max_rounds=2, runner=ok_runner, input_fn=lambda _: "y"),
                0,
            )
            for p in (repo / ".orchestrator" / "runs").glob("*.json"):
                p.unlink()

            # 15. Both checkpoint and .lineage read-only FROM THE START: neither can record the
            #     resume link, so retaining the approved ledger cannot block resume. The CLI must
            #     report that completion could not be recorded instead of claiming retention preserves it.
            self.assertEqual(
                orchestrator.run_code(
                    prompt="Unrecordable read-only task",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=repo,
                    max_rounds=1,
                    runner=stop_on_review,
                ),
                1,
            )
            ro_start_cp = next((repo / ".orchestrator" / "runs").glob("*.json"))
            lineage_ro = repo / ".orchestrator" / "runs" / orchestrator.LINEAGE_STORE_NAME
            lineage_ro.write_text('{"version": 1, "edges": [], "completed": []}\n', encoding="utf-8")
            ro_start_cp.chmod(0o444)
            lineage_ro.chmod(0o444)
            try:
                ro_start_stderr = io.StringIO()
                with contextlib.redirect_stderr(ro_start_stderr):
                    self.assertEqual(
                        orchestrator.run_resume(
                            ledger_path=ro_start_cp, max_rounds=2, runner=ok_runner, input_fn=lambda _: "n"
                        ),
                        0,
                    )
                err_txt = ro_start_stderr.getvalue()
                self.assertIn("could not record completion for unwritable checkpoint(s)", err_txt)
                self.assertNotIn("Retaining ", err_txt)
            finally:
                lineage_ro.chmod(0o644)
                ro_start_cp.chmod(0o644)
            for p in (repo / ".orchestrator" / "runs").glob("*.json"):
                p.unlink()
            if lineage_ro.exists():
                lineage_ro.unlink()

            # 16. Concurrent cross-process approvals and cleanup pruning must serialize .lineage
            #     mutations so neither approval overwrites the other's completion record.
            for label in ("Concurrent task 1", "Concurrent task 2"):
                self.assertEqual(
                    orchestrator.run_code(
                        prompt=label,
                        spec_path=None,
                        verify_cmd=None,
                        author=adapters.AgentChoice("claude"),
                        reviewer=adapters.AgentChoice("codex"),
                        fixer=adapters.AgentChoice("claude"),
                        cwd=repo,
                        max_rounds=1,
                        runner=stop_on_review,
                    ),
                    1,
                )
            conc_a1, conc_a2 = sorted((repo / ".orchestrator" / "runs").glob("*.json"))
            conc_a1.chmod(0o444)
            conc_a2.chmod(0o444)
            try:
                before_b = {conc_a1, conc_a2}
                self.assertEqual(orchestrator.run_resume(ledger_path=conc_a1, max_rounds=1, runner=stop_on_review), 1)
                conc_b1 = next(iter(set((repo / ".orchestrator" / "runs").glob("*.json")) - before_b))
                before_b2 = {conc_a1, conc_a2, conc_b1}
                self.assertEqual(orchestrator.run_resume(ledger_path=conc_a2, max_rounds=1, runner=stop_on_review), 1)
                conc_b2 = next(iter(set((repo / ".orchestrator" / "runs").glob("*.json")) - before_b2))

                worker_code = (
                    "import pathlib, sys, time\n"
                    f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})\n"
                    "import adapters, orchestrator\n"
                    "orig_save = orchestrator._save_lineage_store\n"
                    "def slow_save(runs_dir, store):\n"
                    "    time.sleep(0.15)\n"
                    "    return orig_save(runs_dir, store)\n"
                    "orchestrator._save_lineage_store = slow_save\n"
                    "def ok_runner(agent, role, prompt, run_cwd, **kw):\n"
                    "    return adapters.RunResult(agent.label(), [], 0, 0.1, '', structured={'approved': True, 'summary': 'ok', 'blocking': [], 'non_blocking': []})\n"
                    "rc = orchestrator.run_resume(ledger_path=pathlib.Path(sys.argv[1]), max_rounds=2, runner=ok_runner, input_fn=lambda _: 'y')\n"
                    "raise SystemExit(rc)\n"
                )
                p1 = subprocess.Popen(
                    [sys.executable, "-c", worker_code, str(conc_b1)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                p2 = subprocess.Popen(
                    [sys.executable, "-c", worker_code, str(conc_b2)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                out1, err1 = p1.communicate(timeout=20)
                out2, err2 = p2.communicate(timeout=20)
                self.assertEqual(p1.returncode, 0, err1 or out1)
                self.assertEqual(p2.returncode, 0, err2 or out2)

                # Both intermediate/approved ledgers were cleaned up; both read-only ancestors remain closed.
                self.assertEqual(
                    sorted((repo / ".orchestrator" / "runs").glob("*.json")),
                    sorted([conc_a1, conc_a2]),
                )
                for anc in (conc_a1, conc_a2):
                    with self.assertRaisesRegex(ValueError, "already completed"):
                        orchestrator.run_resume(ledger_path=anc, runner=should_not_run)
                self.assertFalse(resume_called)
            finally:
                conc_a1.chmod(0o644)
                conc_a2.chmod(0o644)
            # Still closed after restoring write permission to both ancestors
            for anc in (conc_a1, conc_a2):
                with self.assertRaisesRegex(ValueError, "already completed"):
                    orchestrator.run_resume(ledger_path=anc, runner=should_not_run)
            self.assertFalse(resume_called)
            for p in (repo / ".orchestrator" / "runs").glob("*.json"):
                p.unlink()

            # 17. Temporarily unreadable checkpoint (mode 0000): an unrelated cleanup must skip
            #     pruning when the checkpoint scan is incomplete so restoring read permission
            #     still blocks resuming the completed checkpoint.
            self.assertEqual(
                orchestrator.run_code(
                    prompt="Temporarily unreadable task",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=repo,
                    max_rounds=1,
                    runner=stop_on_review,
                ),
                1,
            )
            unrd_a = next((repo / ".orchestrator" / "runs").glob("*.json"))
            unrd_a.chmod(0o444)
            try:
                self.assertEqual(orchestrator.run_resume(ledger_path=unrd_a, max_rounds=1, runner=stop_on_review), 1)
                unrd_b = next(iter(set((repo / ".orchestrator" / "runs").glob("*.json")) - {unrd_a}))
                self.assertEqual(
                    orchestrator.run_resume(
                        ledger_path=unrd_b, max_rounds=2, runner=ok_runner, input_fn=lambda _: "y"
                    ),
                    0,
                )
                # Make completed checkpoint temporarily unreadable before an unrelated run cleans up.
                unrd_a.chmod(0o000)
                self.assertEqual(
                    orchestrator.run_code(
                        prompt="Unrelated cleanup run",
                        spec_path=None,
                        verify_cmd=None,
                        author=adapters.AgentChoice("claude"),
                        reviewer=adapters.AgentChoice("codex"),
                        fixer=adapters.AgentChoice("claude"),
                        cwd=repo,
                        max_rounds=1,
                        runner=ok_runner,
                        input_fn=lambda _: "y",
                    ),
                    0,
                )
            finally:
                unrd_a.chmod(0o644)
            # Restoring read permission must still find the preserved completion entry.
            with self.assertRaisesRegex(ValueError, "already completed"):
                orchestrator.run_resume(ledger_path=unrd_a, runner=should_not_run)
            self.assertFalse(resume_called)
            unrd_a.unlink()

            # 18. Lock failures (e.g. flock ENOLCK) must abort .lineage updates and pruning
            #     without touching .lineage, and route through persistence-failure handling.
            if orchestrator.fcntl is not None:
                import errno as _errno

                enolck_err = OSError(_errno.ENOLCK, "No locks available")
                runs_dir_lock = repo / ".orchestrator" / "runs"
                lineage_lock_file = runs_dir_lock / orchestrator.LINEAGE_STORE_NAME
                self.assertEqual(
                    orchestrator.run_code(
                        prompt="ENOLCK ancestor task",
                        spec_path=None,
                        verify_cmd=None,
                        author=adapters.AgentChoice("claude"),
                        reviewer=adapters.AgentChoice("codex"),
                        fixer=adapters.AgentChoice("claude"),
                        cwd=repo,
                        max_rounds=1,
                        runner=stop_on_review,
                    ),
                    1,
                )
                lock_a = next(runs_dir_lock.glob("*.json"))
                self.assertEqual(orchestrator.run_resume(ledger_path=lock_a, max_rounds=1, runner=stop_on_review), 1)
                lock_b = next(iter(set(runs_dir_lock.glob("*.json")) - {lock_a}))
                snapshot_before_enolck = lineage_lock_file.read_bytes()

                # Direct lineage mutators and pruner must refuse to modify .lineage on ENOLCK
                with mock.patch("orchestrator.fcntl.flock", side_effect=enolck_err):
                    self.assertFalse(
                        orchestrator._record_lineage_edge(
                            runs_dir_lock,
                            parent_run_id="p1",
                            parent_digest="a" * 64,
                            child_run_id="c1",
                            child_digest="b" * 64,
                        )
                    )
                    self.assertFalse(
                        orchestrator._record_lineage_completions(
                            runs_dir_lock,
                            [("p1", "a" * 64)],
                            completed_by_run_id="c1",
                            completed_by_ledger="c1.json",
                            finished_at="20261218T000000Z",
                        )
                    )
                    orchestrator._prune_lineage_store(runs_dir_lock)
                self.assertEqual(lineage_lock_file.read_bytes(), snapshot_before_enolck)

                # Full resume approval on read-only ancestor with ENOLCK routes to fallback retention
                lock_a.chmod(0o444)
                try:
                    enolck_stderr = io.StringIO()
                    with (
                        mock.patch("orchestrator.fcntl.flock", side_effect=enolck_err),
                        contextlib.redirect_stderr(enolck_stderr),
                    ):
                        self.assertEqual(
                            orchestrator.run_resume(
                                ledger_path=lock_b, max_rounds=2, runner=ok_runner, input_fn=lambda _: "y"
                            ),
                            0,
                        )
                    self.assertIn("Retaining ", enolck_stderr.getvalue())
                    self.assertEqual(lineage_lock_file.read_bytes(), snapshot_before_enolck)
                    with self.assertRaisesRegex(ValueError, "already completed"):
                        orchestrator.run_resume(ledger_path=lock_a, runner=should_not_run)
                    self.assertFalse(resume_called)
                finally:
                    lock_a.chmod(0o644)
                for p in runs_dir_lock.glob("*.json"):
                    p.unlink()
                if lineage_lock_file.exists():
                    lineage_lock_file.unlink()

            # 19. Write-only or corrupt .lineage store must be preserved (never overwritten with
            #     an empty store) so earlier completion records survive until read permission is restored.
            runs_dir_wo = repo / ".orchestrator" / "runs"
            lineage_wo = runs_dir_wo / orchestrator.LINEAGE_STORE_NAME
            self.assertEqual(
                orchestrator.run_code(
                    prompt="Earlier completed task",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=repo,
                    max_rounds=1,
                    runner=stop_on_review,
                ),
                1,
            )
            wo_a1 = next(runs_dir_wo.glob("*.json"))
            wo_a1.chmod(0o444)
            try:
                self.assertEqual(orchestrator.run_resume(ledger_path=wo_a1, max_rounds=1, runner=stop_on_review), 1)
                wo_b1 = next(iter(set(runs_dir_wo.glob("*.json")) - {wo_a1}))
                self.assertEqual(
                    orchestrator.run_resume(
                        ledger_path=wo_b1, max_rounds=2, runner=ok_runner, input_fn=lambda _: "y"
                    ),
                    0,
                )
                saved_lineage_bytes = lineage_wo.read_bytes()

                # Start a second independent stopped checkpoint, then make .lineage write-only (0200).
                self.assertEqual(
                    orchestrator.run_code(
                        prompt="Second task while lineage write-only",
                        spec_path=None,
                        verify_cmd=None,
                        author=adapters.AgentChoice("claude"),
                        reviewer=adapters.AgentChoice("codex"),
                        fixer=adapters.AgentChoice("claude"),
                        cwd=repo,
                        max_rounds=1,
                        runner=stop_on_review,
                    ),
                    1,
                )
                wo_a2 = next(iter(set(runs_dir_wo.glob("*.json")) - {wo_a1}))
                lineage_wo.chmod(0o200)
                try:
                    # Resuming either wo_a1 (completed) or wo_a2 while .lineage is unreadable
                    # must stop before dispatching any agents.
                    for cp in (wo_a1, wo_a2):
                        with self.assertRaisesRegex(ValueError, "Cannot verify completion status"):
                            orchestrator.run_resume(ledger_path=cp, runner=should_not_run)
                    wo_cli_err = io.StringIO()
                    with (
                        mock.patch("orchestrator.run_agent", side_effect=should_not_run),
                        contextlib.redirect_stderr(wo_cli_err),
                    ):
                        self.assertEqual(orchestrator.main(["resume", str(wo_a1)]), 2)
                    self.assertIn("Cannot verify completion status", wo_cli_err.getvalue())
                    self.assertFalse(resume_called)
                finally:
                    lineage_wo.chmod(0o644)

                # If .lineage becomes write-only mid-run during wo_a2's review, approval + cleanup
                # must still preserve .lineage verbatim so wo_a1 remains closed once readable again.
                def chmod_lineage_write_only_then_approve(agent, role, prompt, run_cwd, **kw):
                    lineage_wo.chmod(0o200)
                    return ok_runner(agent, role, prompt, run_cwd, **kw)

                try:
                    self.assertEqual(
                        orchestrator.run_resume(
                            ledger_path=wo_a2,
                            max_rounds=2,
                            runner=chmod_lineage_write_only_then_approve,
                            input_fn=lambda _: "y",
                        ),
                        0,
                    )
                finally:
                    lineage_wo.chmod(0o644)
                # .lineage was preserved verbatim and still blocks resuming wo_a1!
                self.assertEqual(lineage_wo.read_bytes(), saved_lineage_bytes)
                with self.assertRaisesRegex(ValueError, "already completed"):
                    orchestrator.run_resume(ledger_path=wo_a1, runner=should_not_run)
                self.assertFalse(resume_called)

                # Corrupt / unparseable .lineage must block resume upfront AND abort updates/pruning.
                corrupt_bytes = b"{not valid json"
                lineage_wo.write_bytes(corrupt_bytes)
                with self.assertRaisesRegex(ValueError, "Cannot verify completion status"):
                    orchestrator.run_resume(ledger_path=wo_a1, runner=should_not_run)
                self.assertFalse(resume_called)
                self.assertFalse(
                    orchestrator._record_lineage_edge(
                        runs_dir_wo,
                        parent_run_id="p1",
                        parent_digest="a" * 64,
                        child_run_id="c1",
                        child_digest="b" * 64,
                    )
                )
                self.assertFalse(
                    orchestrator._record_lineage_completions(
                        runs_dir_wo,
                        [("p1", "a" * 64)],
                        completed_by_run_id="c1",
                        completed_by_ledger="c1.json",
                        finished_at="20261218T000000Z",
                    )
                )
                orchestrator._prune_lineage_store(runs_dir_wo)
                self.assertEqual(lineage_wo.read_bytes(), corrupt_bytes)

                # Malformed completion or edge entry inside otherwise valid JSON must be rejected
                # in strict mode before dispatch or update (never silently dropped).
                malformed_completed = (
                    json.dumps(
                        {
                            "version": 1,
                            "edges": [],
                            "completed": [{"run_id": "bad", "digest": "not-a-sha256", "completed_by_run_id": "x"}],
                        }
                    )
                    + "\n"
                ).encode("utf-8")
                lineage_wo.write_bytes(malformed_completed)
                with self.assertRaisesRegex(ValueError, "Malformed lineage store completed entry"):
                    orchestrator.run_resume(ledger_path=wo_a1, runner=should_not_run)
                self.assertFalse(resume_called)
                self.assertFalse(
                    orchestrator._record_lineage_completions(
                        runs_dir_wo,
                        [("p1", "a" * 64)],
                        completed_by_run_id="c1",
                        completed_by_ledger="c1.json",
                        finished_at="20261218T000000Z",
                    )
                )
                orchestrator._prune_lineage_store(runs_dir_wo)
                self.assertEqual(lineage_wo.read_bytes(), malformed_completed)

                malformed_edge = (
                    json.dumps(
                        {
                            "version": 1,
                            "edges": [{"parent_run_id": "p", "parent_digest": "short", "child_run_id": "c", "child_digest": "b" * 64}],
                            "completed": [],
                        }
                    )
                    + "\n"
                ).encode("utf-8")
                lineage_wo.write_bytes(malformed_edge)
                with self.assertRaisesRegex(ValueError, "Malformed lineage store edge entry"):
                    orchestrator.run_resume(ledger_path=wo_a1, runner=should_not_run)
                self.assertFalse(resume_called)
                self.assertFalse(
                    orchestrator._record_lineage_edge(
                        runs_dir_wo,
                        parent_run_id="p1",
                        parent_digest="a" * 64,
                        child_run_id="c1",
                        child_digest="b" * 64,
                    )
                )
                self.assertEqual(lineage_wo.read_bytes(), malformed_edge)

                # Missing or null `completed` / `edges` in an existing .lineage must be rejected in strict mode,
                # and missing `run_id` / `parent_run_id` keys must be rejected while explicit null remains valid.
                for bad_payload, err_pat in (
                    ({"version": 1, "edges": [], "completed": None}, "Malformed lineage store completed entries"),
                    ({"version": 1, "edges": []}, "Malformed lineage store completed entries"),
                    ({"version": 1, "edges": None, "completed": []}, "Malformed lineage store edges"),
                    ({"version": 1, "completed": []}, "Malformed lineage store edges"),
                    (
                        {
                            "version": 1,
                            "edges": [],
                            "completed": [{"digest": "a" * 64, "completed_by_run_id": "x"}],
                        },
                        "Malformed lineage store completed entry",
                    ),
                    (
                        {
                            "version": 1,
                            "edges": [{"parent_digest": "a" * 64, "child_run_id": "c", "child_digest": "b" * 64}],
                            "completed": [],
                        },
                        "Malformed lineage store edge entry",
                    ),
                ):
                    raw_bad = (json.dumps(bad_payload) + "\n").encode("utf-8")
                    lineage_wo.write_bytes(raw_bad)
                    with self.assertRaisesRegex(ValueError, err_pat):
                        orchestrator.run_resume(ledger_path=wo_a1, runner=should_not_run)
                    self.assertFalse(resume_called)
                    self.assertFalse(
                        orchestrator._record_lineage_completions(
                            runs_dir_wo,
                            [("p1", "a" * 64)],
                            completed_by_run_id="c1",
                            completed_by_ledger="c1.json",
                            finished_at="20261218T000000Z",
                        )
                    )
                    self.assertEqual(lineage_wo.read_bytes(), raw_bad)

                # Explicit null `run_id` and `parent_run_id` remain valid in strict mode (legacy checkpoints).
                explicit_null_payload = {
                    "version": 1,
                    "edges": [
                        {
                            "parent_run_id": None,
                            "parent_digest": "a" * 64,
                            "child_run_id": "c1",
                            "child_digest": "b" * 64,
                        }
                    ],
                    "completed": [
                        {"run_id": None, "digest": "a" * 64, "completed_by_run_id": "c1"}
                    ],
                }
                lineage_wo.write_text(json.dumps(explicit_null_payload) + "\n", encoding="utf-8")
                loaded_null = orchestrator._load_lineage_store(runs_dir_wo, strict=True)
                self.assertEqual(len(loaded_null["edges"]), 1)
                self.assertIsNone(loaded_null["edges"][0]["parent_run_id"])
                self.assertEqual(len(loaded_null["completed"]), 1)
                self.assertIsNone(loaded_null["completed"][0]["run_id"])

                # Non-regular .lineage file (named pipe / FIFO) must be rejected without blocking.
                if hasattr(orchestrator.os, "mkfifo"):
                    lineage_wo.unlink()
                    orchestrator.os.mkfifo(lineage_wo)
                    fifo_err = io.StringIO()
                    with (
                        mock.patch("orchestrator.run_agent", side_effect=should_not_run),
                        contextlib.redirect_stderr(fifo_err),
                    ):
                        self.assertEqual(
                            orchestrator.main(["resume", str(wo_a1), "--dry-run"]),
                            2,
                        )
                    self.assertIn("not a regular file", fifo_err.getvalue())
                    self.assertFalse(resume_called)
                    self.assertFalse(
                        orchestrator._record_lineage_completions(
                            runs_dir_wo,
                            [("p1", "a" * 64)],
                            completed_by_run_id="c1",
                            completed_by_ledger="c1.json",
                            finished_at="20261218T000000Z",
                        )
                    )
                    orchestrator._prune_lineage_store(runs_dir_wo)
                    self.assertTrue(orchestrator.stat.S_ISFIFO(lineage_wo.lstat().st_mode))
            finally:
                wo_a1.chmod(0o644)
                if lineage_wo.exists() or lineage_wo.is_symlink():
                    try:
                        if orchestrator.stat.S_ISREG(lineage_wo.lstat().st_mode):
                            lineage_wo.chmod(0o644)
                    except OSError:
                        pass
                    lineage_wo.unlink()
            for p in runs_dir_wo.glob("*.json"):
                p.unlink()

    def test_reviewer_session_reuse_default_and_fresh_reviewer_flag(self) -> None:
        reject = {
            "approved": False,
            "summary": "Fix edge case",
            "blocking": [{"location": "a.py:1", "issue": "Zero unhandled", "suggested_fix": "Handle 0"}],
            "non_blocking": [],
        }
        approve = {"approved": True, "summary": "Good", "blocking": [], "non_blocking": []}

        # 1. Default code loop reuses reviewer session across rounds with concise follow-up prompt
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"a.py": "v = 1\n"})
            calls: list[dict] = []

            def reuse_runner(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                calls.append({"role": role, "prompt": prompt, "resume_id": resume_id})
                if role == "code":
                    step_n = sum(1 for c in calls if c["role"] == "code")
                    (repo / "a.py").write_text(f"v = {step_n + 1}\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="auth-1")
                rev_n = sum(1 for c in calls if c["role"] == "review")
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured=reject if rev_n == 1 else approve,
                    session_id="rev-1",
                )

            rc = orchestrator.run_code(
                prompt="Update v",
                spec_path=None,
                verify_cmd=None,
                author=adapters.AgentChoice("claude"),
                reviewer=adapters.AgentChoice("codex"),
                fixer=adapters.AgentChoice("claude"),
                cwd=repo,
                project_text="UNIQUE_PROJECT_CTX",
                runner=reuse_runner,
            )
            self.assertEqual(rc, 0)
            reviews = [c for c in calls if c["role"] == "review"]
            self.assertEqual([r["resume_id"] for r in reviews], [None, "rev-1"])
            self.assertIn("UNIQUE_PROJECT_CTX", reviews[0]["prompt"])
            self.assertNotIn("UNIQUE_PROJECT_CTX", reviews[1]["prompt"])
            self.assertIn("v = 3", reviews[1]["prompt"])

        # 2. --fresh-reviewer via CLI forces a fresh reviewer session per round in both code and spec
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"a.py": "v = 1\n"})
            code_calls: list[dict] = []

            def fresh_code_runner(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                code_calls.append({"role": role, "prompt": prompt, "resume_id": resume_id})
                if role == "code":
                    (repo / "a.py").write_text("v = 2\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="auth-1")
                rev_n = sum(1 for c in code_calls if c["role"] == "review")
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured=reject if rev_n == 1 else approve,
                    session_id=f"rev-{rev_n}",
                )

            with mock.patch("orchestrator.run_agent", side_effect=fresh_code_runner):
                rc_code = orchestrator.main(
                    [
                        "code",
                        "Update v",
                        "--dir",
                        str(repo),
                        "--project",
                        "FRESH_CTX",
                        "--fresh-reviewer",
                    ]
                )
            self.assertEqual(rc_code, 0)
            code_reviews = [c for c in code_calls if c["role"] == "review"]
            self.assertEqual([r["resume_id"] for r in code_reviews], [None, None])
            self.assertIn("FRESH_CTX", code_reviews[0]["prompt"])
            self.assertIn("FRESH_CTX", code_reviews[1]["prompt"])

            spec_calls: list[dict] = []

            def fresh_spec_runner(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                spec_calls.append({"role": role, "prompt": prompt, "resume_id": resume_id})
                if role == "spec":
                    (repo / "spec.md").write_text("# Spec\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="auth-s")
                rev_n = sum(1 for c in spec_calls if c["role"] == "review")
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured=reject if rev_n == 1 else approve,
                    session_id=f"rev-s-{rev_n}",
                )

            with mock.patch("orchestrator.run_agent", side_effect=fresh_spec_runner):
                rc_spec = orchestrator.main(
                    [
                        "spec",
                        "Draft spec",
                        "--out",
                        "spec.md",
                        "--dir",
                        str(repo),
                        "--project",
                        "FRESH_SPEC_CTX",
                        "--fresh-reviewer",
                    ]
                )
            self.assertEqual(rc_spec, 0)
            spec_reviews = [c for c in spec_calls if c["role"] == "review"]
            self.assertEqual([r["resume_id"] for r in spec_reviews], [None, None])
            self.assertIn("FRESH_SPEC_CTX", spec_reviews[1]["prompt"])

        # 3. resume preserves reviewer session (and effort changes), drops it on agent/model switch,
        #    inherits fresh_reviewer from ledger, and respects --fresh-reviewer / --no-fresh-reviewer.
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"a.py": "v = 1\n"})

            def max_round_runner(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                if role == "code":
                    (repo / "a.py").write_text("v = 2\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="auth-9")
                return adapters.RunResult(
                    agent.label(), [], 0, 0.1, "", structured=reject, session_id="rev-9"
                )

            rc1 = orchestrator.run_code(
                prompt="Update v",
                spec_path=None,
                verify_cmd=None,
                author=adapters.AgentChoice("claude"),
                reviewer=adapters.AgentChoice("codex", "gpt-6.2-sol", "high"),
                fixer=adapters.AgentChoice("claude"),
                cwd=repo,
                max_rounds=1,
                runner=max_round_runner,
            )
            self.assertEqual(rc1, 1)
            orig_ledger = next((repo / ".orchestrator" / "runs").glob("*.json"))
            saved_reuse_text = orig_ledger.read_text(encoding="utf-8")

            # 3a. Same reviewer agent+model (even with changed effort) resumes rev-9
            seen: list[tuple[str, str | None, str | None]] = []

            def capture_approve(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                seen.append((agent.label(), agent.effort, resume_id))
                return adapters.RunResult(
                    agent.label(), [], 0, 0.1, "", structured=approve, session_id=resume_id or "rev-new"
                )

            copy_a = repo / "copy-a.json"
            copy_a.write_text(saved_reuse_text, encoding="utf-8")
            self.assertEqual(
                orchestrator.run_resume(
                    ledger_path=copy_a, reviewer_effort_override="medium", runner=capture_approve
                ),
                0,
            )
            self.assertEqual(seen, [("codex:gpt-6.2-sol", "medium", "rev-9")])

            # 3b. Switching reviewer model drops rev-9
            seen.clear()
            copy_b = repo / "copy-b.json"
            copy_b.write_text(saved_reuse_text, encoding="utf-8")
            self.assertEqual(
                orchestrator.run_resume(
                    ledger_path=copy_b, reviewer_override="codex:o3", runner=capture_approve
                ),
                0,
            )
            self.assertEqual(seen, [("codex:o3", "high", None)])

            # 3c. CLI `resume --fresh-reviewer` overrides reused-session ledger to fresh
            seen.clear()
            copy_c = repo / "copy-c.json"
            copy_c.write_text(saved_reuse_text, encoding="utf-8")
            with mock.patch("orchestrator.run_agent", side_effect=capture_approve):
                self.assertEqual(
                    orchestrator.main(["resume", str(copy_c), "--fresh-reviewer"]),
                    0,
                )
            self.assertEqual(seen, [("codex:gpt-6.2-sol", "high", None)])

            # 3d. Ledger recorded with fresh_reviewer=True stays fresh on resume,
            #     unless overridden with --no-fresh-reviewer
            fresh_data = json.loads(saved_reuse_text)
            fresh_data["meta"]["fresh_reviewer"] = True
            copy_d = repo / "copy-d.json"
            copy_d.write_text(json.dumps(fresh_data), encoding="utf-8")
            seen.clear()
            self.assertEqual(orchestrator.run_resume(ledger_path=copy_d, runner=capture_approve), 0)
            self.assertEqual(seen, [("codex:gpt-6.2-sol", "high", None)])

            seen.clear()
            with mock.patch("orchestrator.run_agent", side_effect=capture_approve):
                self.assertEqual(
                    orchestrator.main(["resume", str(copy_d), "--no-fresh-reviewer"]),
                    0,
                )
            self.assertEqual(seen, [("codex:gpt-6.2-sol", "high", "rev-9")])

            # 3e. Multi-hop resume: if fixer pauses before review runs, initial_reviewer_session_id persists
            hop1_data = json.loads(saved_reuse_text)
            hop1_data["steps"].append(
                {
                    "step": "fix-1",
                    "agent": "claude",
                    "session_id": "auth-9",
                    "turn": {"status": "needs_human", "summary": "Check", "questions": ["Proceed?"]},
                }
            )
            hop1_ledger = repo / "hop1.json"
            hop1_ledger.write_text(json.dumps(hop1_data), encoding="utf-8")

            def repause_fixer(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"status": "needs_human", "summary": "Again", "questions": ["Sure?"]},
                    session_id="auth-9",
                )

            before_ledgers = set((repo / ".orchestrator" / "runs").glob("*.json"))
            answers = iter(["yes", "", "q"])
            with self.assertRaises(orchestrator.HumanInputRequired):
                orchestrator.run_resume(
                    ledger_path=hop1_ledger,
                    runner=repause_fixer,
                    input_fn=lambda _: next(answers),
                )
            new_ledgers = set((repo / ".orchestrator" / "runs").glob("*.json")) - before_ledgers
            self.assertEqual(len(new_ledgers), 1)
            hop2_ledger = next(iter(new_ledgers))
            self.assertEqual(
                json.loads(hop2_ledger.read_text(encoding="utf-8"))["meta"]["initial_reviewer_session_id"],
                "rev-9",
            )

            hop3_seen: list[tuple[str, str | None]] = []

            def finish_hop3(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                hop3_seen.append((role, resume_id))
                if role == "code":
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="auth-9")
                return adapters.RunResult(
                    agent.label(), [], 0, 0.1, "", structured=approve, session_id="rev-9"
                )

            answers3 = iter(["yes", ""])
            rc_hop3 = orchestrator.run_resume(
                ledger_path=hop2_ledger,
                runner=finish_hop3,
                input_fn=lambda _: next(answers3),
            )
            self.assertEqual(rc_hop3, 0)
            self.assertEqual(hop3_seen, [("code", "auth-9"), ("review", "rev-9")])

    def test_resumed_reviewer_gets_updated_project_file_in_spec_and_code(self) -> None:
        reject = {
            "approved": False,
            "summary": "Needs work",
            "blocking": [{"location": "spec.md", "issue": "gap", "suggested_fix": "fix"}],
            "non_blocking": [],
        }
        approve = {"approved": True, "summary": "Good", "blocking": [], "non_blocking": []}

        # 1. Spec loop: editing --project-file before resume injects updated context on the first resumed review only
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            proj_file = cwd / "PROJECT.md"
            proj_file.write_text("RULE_V1: Python 3.10\n", encoding="utf-8")

            def spec_run1(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                if role == "spec":
                    (cwd / "spec.md").write_text("# v1\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="auth-1")
                return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=reject, session_id="rev-1")

            rc1 = orchestrator.run_spec(
                prompt="Write spec",
                out_path=Path("spec.md"),
                author=adapters.AgentChoice("claude"),
                reviewer=adapters.AgentChoice("codex"),
                fixer=adapters.AgentChoice("claude"),
                cwd=cwd,
                project_file=proj_file,
                max_rounds=1,
                runner=spec_run1,
            )
            self.assertEqual(rc1, 1)
            ledger = next((cwd / ".orchestrator" / "runs").glob("*.json"))

            proj_file.write_text("RULE_V2: Must support offline mode\n", encoding="utf-8")
            resumed_reviews: list[dict] = []

            def spec_run2(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                if role == "review":
                    resumed_reviews.append({"prompt": prompt, "resume_id": resume_id})
                    verdict = reject if len(resumed_reviews) == 1 else approve
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=verdict, session_id="rev-1")
                (cwd / "spec.md").write_text("# v2\n", encoding="utf-8")
                return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="auth-1")

            rc2 = orchestrator.run_resume(ledger_path=ledger, max_rounds=3, runner=spec_run2)
            self.assertEqual(rc2, 0)
            self.assertEqual([r["resume_id"] for r in resumed_reviews], ["rev-1", "rev-1"])
            self.assertIn("RULE_V2: Must support offline mode", resumed_reviews[0]["prompt"])
            self.assertNotIn("RULE_V2: Must support offline mode", resumed_reviews[1]["prompt"])

        # 2. Code loop: editing --project-file across multi-hop resume still reaches the resumed reviewer
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"a.py": "v = 1\n"})
            proj_file = repo / "PROJECT.md"
            proj_file.write_text("CODE_RULE_V1\n", encoding="utf-8")

            def code_run1(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                if role == "code":
                    (repo / "a.py").write_text("v = 2\n", encoding="utf-8")
                    if resume_id is None:
                        return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="auth-c")
                    return adapters.RunResult(
                        agent.label(),
                        [],
                        0,
                        0.1,
                        "",
                        structured={"status": "needs_human", "summary": "Confirm", "questions": ["Proceed?"]},
                        session_id="auth-c",
                    )
                return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=reject, session_id="rev-c")

            with self.assertRaises(orchestrator.HumanInputRequired):
                orchestrator.run_code(
                    prompt="Update v",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=repo,
                    project_file=proj_file,
                    max_rounds=2,
                    runner=code_run1,
                    input_fn=lambda _: "q",
                )
            ledger1 = next((repo / ".orchestrator" / "runs").glob("*.json"))

            # Edit project file, then resume and pause fixer again before review runs
            proj_file.write_text("CODE_RULE_V2: Zero allocations\n", encoding="utf-8")
            before = set((repo / ".orchestrator" / "runs").glob("*.json"))
            answers_hop2 = iter(["yes", "", "q"])
            with self.assertRaises(orchestrator.HumanInputRequired):
                orchestrator.run_resume(
                    ledger_path=ledger1,
                    runner=lambda agent, role, prompt, run_cwd, **kw: adapters.RunResult(
                        agent.label(),
                        [],
                        0,
                        0.1,
                        "",
                        structured={"status": "needs_human", "summary": "Again", "questions": ["Sure?"]},
                        session_id="auth-c",
                    ),
                    input_fn=lambda _: next(answers_hop2),
                )
            new_ledgers = set((repo / ".orchestrator" / "runs").glob("*.json")) - before
            self.assertEqual(len(new_ledgers), 1)
            ledger2 = next(iter(new_ledgers))

            code_reviews: list[dict] = []

            def code_run3(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                if role == "code":
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="auth-c")
                code_reviews.append({"prompt": prompt, "resume_id": resume_id})
                return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=approve, session_id="rev-c")

            answers_hop3 = iter(["yes", ""])
            rc3 = orchestrator.run_resume(
                ledger_path=ledger2,
                runner=code_run3,
                input_fn=lambda _: next(answers_hop3),
            )
            self.assertEqual(rc3, 0)
            self.assertEqual(len(code_reviews), 1)
            self.assertEqual(code_reviews[0]["resume_id"], "rev-c")
            self.assertIn("CODE_RULE_V2: Zero allocations", code_reviews[0]["prompt"])

    def test_reviewer_session_mismatch_discards_verdict_and_reruns_fresh(self) -> None:
        reject = {
            "approved": False,
            "summary": "Fix bug",
            "blocking": [{"location": "a.py:1", "issue": "bug", "suggested_fix": "fix"}],
            "non_blocking": [],
        }
        approve = {"approved": True, "summary": "Approved", "blocking": [], "non_blocking": []}

        # 1. Code loop: deleted reviewer thread silently starts a new session and returns approved=True;
        #    orchestrator MUST discard that approval and re-run fresh with full task & project context.
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"a.py": "v = 1\n"})
            review_calls: list[dict] = []

            def code_runner(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                if role == "code":
                    (repo / "a.py").write_text("v = 2\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="auth-1")
                review_calls.append({"prompt": prompt, "resume_id": resume_id})
                n = len(review_calls)
                if n == 1:
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=reject, session_id="rev-1")
                if n == 2:
                    # Stale resume attempt silently gets a new thread ID and falsely approves
                    return adapters.RunResult(
                        agent.label(), [], 0, 0.1, "", structured=approve, session_id="rev-unexpected"
                    )
                if n == 3:
                    # Fresh full-context fallback catches a remaining bug and creates rev-fresh
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=reject, session_id="rev-fresh")
                # Round 3 resumes the valid rev-fresh session
                return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=approve, session_id="rev-fresh")

            rc = orchestrator.run_code(
                prompt="MUST_KEEP_INVARIANT",
                spec_path=None,
                verify_cmd=None,
                author=adapters.AgentChoice("claude"),
                reviewer=adapters.AgentChoice("codex"),
                fixer=adapters.AgentChoice("claude"),
                cwd=repo,
                project_text="CRITICAL_PROJECT_RULE",
                max_rounds=3,
                runner=code_runner,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(
                [c["resume_id"] for c in review_calls],
                [None, "rev-1", None, "rev-fresh"],
            )
            # The fresh retry (call #3) got full task + project context; round 3 resumed rev-fresh
            self.assertIn("MUST_KEEP_INVARIANT", review_calls[2]["prompt"])
            self.assertIn("CRITICAL_PROJECT_RULE", review_calls[2]["prompt"])
            self.assertNotIn("CRITICAL_PROJECT_RULE", review_calls[3]["prompt"])

        # 2. Spec loop: returning session_id=None on resume also discards verdict and retries fresh
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            spec_reviews: list[dict] = []

            def spec_runner(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                if role == "spec":
                    (cwd / "spec.md").write_text("# Spec\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="auth-s")
                spec_reviews.append({"prompt": prompt, "resume_id": resume_id})
                n = len(spec_reviews)
                if n == 1:
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=reject, session_id="rev-s1")
                if n == 2:
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=approve, session_id=None)
                return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=approve, session_id="rev-s2")

            rc_spec = orchestrator.run_spec(
                prompt="SPEC_REQUIREMENT_X",
                out_path=Path("spec.md"),
                author=adapters.AgentChoice("claude"),
                reviewer=adapters.AgentChoice("codex"),
                fixer=adapters.AgentChoice("claude"),
                cwd=cwd,
                project_text="SPEC_PROJECT_RULE",
                max_rounds=3,
                runner=spec_runner,
            )
            self.assertEqual(rc_spec, 0)
            self.assertEqual([c["resume_id"] for c in spec_reviews], [None, "rev-s1", None])
            self.assertIn("SPEC_REQUIREMENT_X", spec_reviews[2]["prompt"])
            self.assertIn("SPEC_PROJECT_RULE", spec_reviews[2]["prompt"])

    def test_missing_reviewer_session_error_falls_back_to_fresh_review(self) -> None:
        reject = {
            "approved": False,
            "summary": "Fix bug",
            "blocking": [{"location": "a.py:1", "issue": "bug", "suggested_fix": "fix"}],
            "non_blocking": [],
        }
        approve = {"approved": True, "summary": "Good", "blocking": [], "non_blocking": []}

        # 1. Code loop: Codex "no rollout found" on resume falls back to fresh full-context review
        #    and if that fresh review later fails, the saved ledger does NOT retry the dead session.
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"a.py": "v = 1\n"})

            def init_code_runner(agent, role, prompt, run_cwd, **kw):
                if role == "code":
                    (repo / "a.py").write_text("v = 2\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="auth-1")
                return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=reject, session_id="rev-deleted")

            rc1 = orchestrator.run_code(
                prompt="TASK_KEEP_INVARIANT",
                spec_path=None,
                verify_cmd=None,
                author=adapters.AgentChoice("claude"),
                reviewer=adapters.AgentChoice("codex"),
                fixer=adapters.AgentChoice("claude"),
                cwd=repo,
                project_text="PROJ_RULE_1",
                max_rounds=1,
                runner=init_code_runner,
            )
            self.assertEqual(rc1, 1)
            orig_ledger = next((repo / ".orchestrator" / "runs").glob("*.json"))

            # First resume: rev-deleted raises "no rollout found", fresh fallback hits a transient error
            before = set((repo / ".orchestrator" / "runs").glob("*.json"))
            attempt1_calls: list[dict] = []

            def fail_after_fallback(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                attempt1_calls.append({"resume_id": resume_id, "prompt": prompt})
                if resume_id == "rev-deleted":
                    raise RuntimeError("codex exited 1 during review step: Error: no rollout found for thread rev-deleted")
                raise RuntimeError("transient network failure")

            with self.assertRaises(RuntimeError):
                orchestrator.run_resume(ledger_path=orig_ledger, max_rounds=2, runner=fail_after_fallback)

            self.assertEqual([c["resume_id"] for c in attempt1_calls], ["rev-deleted", None])
            self.assertIn("TASK_KEEP_INVARIANT", attempt1_calls[1]["prompt"])
            self.assertIn("PROJ_RULE_1", attempt1_calls[1]["prompt"])

            # Resuming the resulting ledger must NOT retry rev-deleted again
            new_ledgers = set((repo / ".orchestrator" / "runs").glob("*.json")) - before
            self.assertEqual(len(new_ledgers), 1)
            failed_ledger = next(iter(new_ledgers))
            self.assertIsNone(
                json.loads(failed_ledger.read_text(encoding="utf-8"))["meta"]["initial_reviewer_session_id"]
            )

            attempt2_calls: list[dict] = []

            def succeed_fresh(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                attempt2_calls.append({"resume_id": resume_id, "prompt": prompt})
                return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=approve, session_id="rev-new")

            self.assertEqual(
                orchestrator.run_resume(ledger_path=failed_ledger, max_rounds=2, runner=succeed_fresh),
                0,
            )
            self.assertEqual([c["resume_id"] for c in attempt2_calls], [None])

        # 2. Spec loop: SessionNotFoundError on resume falls back to fresh review and adopts new session
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            spec_reviews: list[dict] = []

            def spec_missing_runner(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                if role == "spec":
                    (cwd / "spec.md").write_text("# Spec\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="auth-s")
                spec_reviews.append({"resume_id": resume_id, "prompt": prompt})
                if len(spec_reviews) == 1:
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=reject, session_id="rev-gone")
                if resume_id == "rev-gone":
                    raise adapters.SessionNotFoundError(agent.label(), role, resume_id, "no rollout found")
                return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=approve, session_id="rev-fresh")

            rc_spec = orchestrator.run_spec(
                prompt="SPEC_GOAL_Z",
                out_path=Path("spec.md"),
                author=adapters.AgentChoice("claude"),
                reviewer=adapters.AgentChoice("codex"),
                fixer=adapters.AgentChoice("claude"),
                cwd=cwd,
                project_text="SPEC_CTX_Z",
                max_rounds=3,
                runner=spec_missing_runner,
            )
            self.assertEqual(rc_spec, 0)
            self.assertEqual([c["resume_id"] for c in spec_reviews], [None, "rev-gone", None])
            self.assertIn("SPEC_GOAL_Z", spec_reviews[2]["prompt"])
            self.assertIn("SPEC_CTX_Z", spec_reviews[2]["prompt"])

        # 3. Mid-run invalidation: review-1 succeeds with rev-vanished, review-2 hits missing session
        #    and fresh fallback fails -> resuming that ledger must start fresh (not retry rev-vanished).
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve() / "repo"
            self._init_git_repo(repo, {"a.py": "v = 1\n"})
            mid_calls: list[str | None] = []

            def vanish_mid_run(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                if role == "code":
                    (repo / "a.py").write_text("v = 2\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="auth-m")
                mid_calls.append(resume_id)
                if len(mid_calls) == 1:
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=reject, session_id="rev-vanished")
                if resume_id == "rev-vanished":
                    raise RuntimeError("codex exited 1 during review step: Error: no rollout found for thread rev-vanished")
                raise RuntimeError("transient outage on fresh retry")

            with self.assertRaises(RuntimeError):
                orchestrator.run_code(
                    prompt="TASK_MID",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=repo,
                    max_rounds=3,
                    runner=vanish_mid_run,
                )
            self.assertEqual(mid_calls, [None, "rev-vanished", None])
            mid_ledger = next((repo / ".orchestrator" / "runs").glob("*.json"))

            resumed_ids: list[str | None] = []

            def approve_fresh(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                resumed_ids.append(resume_id)
                return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=approve, session_id="rev-new")

            self.assertEqual(
                orchestrator.run_resume(ledger_path=mid_ledger, max_rounds=2, runner=approve_fresh),
                0,
            )
            self.assertEqual(resumed_ids, [None])

    def test_retained_ledger_refreshes_project_context_and_code_rereads_external_spec(self) -> None:
        reject = {
            "approved": False,
            "summary": "Needs fix",
            "blocking": [{"location": "a.py:1", "issue": "gap", "suggested_fix": "fix"}],
            "non_blocking": [],
        }
        approve = {"approved": True, "summary": "Good", "blocking": [], "non_blocking": []}

        # 1. Retained ledger scenario (A -> resume with B -> restore A -> resume original ledger):
        #    first review on EVERY resumed run must resend the current project context even when it matches the ledger.
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp).resolve()
            proj_file = cwd / "PROJECT.md"
            proj_file.write_text("REQ_A\n", encoding="utf-8")

            def init_spec_runner(agent, role, prompt, run_cwd, **kw):
                if role == "spec":
                    (cwd / "spec.md").write_text("# v1\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="auth-1")
                return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=reject, session_id="rev-1")

            rc1 = orchestrator.run_spec(
                prompt="Write spec",
                out_path=Path("spec.md"),
                author=adapters.AgentChoice("claude"),
                reviewer=adapters.AgentChoice("codex"),
                fixer=adapters.AgentChoice("claude"),
                cwd=cwd,
                project_file=proj_file,
                max_rounds=1,
                runner=init_spec_runner,
            )
            self.assertEqual(rc1, 1)
            orig_ledger = next((cwd / ".orchestrator" / "runs").glob("*.json"))
            # Retain a copy outside .orchestrator/runs so resuming doesn't delete it
            retained_ledger = cwd / "retained-a.json"
            retained_ledger.write_text(orig_ledger.read_text(encoding="utf-8"), encoding="utf-8")

            # Resume with REQ_B (stops at max_rounds=1)
            proj_file.write_text("REQ_B\n", encoding="utf-8")
            seen_b: list[str] = []
            self.assertEqual(
                orchestrator.run_resume(
                    ledger_path=retained_ledger,
                    max_rounds=1,
                    runner=lambda agent, role, prompt, run_cwd, **kw: (
                        seen_b.append(prompt)
                        or adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=reject, session_id="rev-1")
                    ),
                ),
                1,
            )
            self.assertIn("REQ_B", seen_b[0])

            # Restore REQ_A and resume the original retained ledger -> MUST still send REQ_A!
            proj_file.write_text("REQ_A\n", encoding="utf-8")
            seen_a: list[str] = []
            self.assertEqual(
                orchestrator.run_resume(
                    ledger_path=retained_ledger,
                    max_rounds=1,
                    runner=lambda agent, role, prompt, run_cwd, **kw: (
                        seen_a.append(prompt)
                        or adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=approve, session_id="rev-1")
                    ),
                ),
                0,
            )
            self.assertEqual(len(seen_a), 1)
            self.assertIn("REQ_A", seen_a[0])

        # 2. Code loop with external --spec: resumed reviewer prompt reminds reviewer to reread the spec path
        #    and also refreshes restored project context on resume.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            repo = root / "repo"
            self._init_git_repo(repo, {"a.py": "v = 1\n"})
            ext_spec = root / "external-spec.md"
            ext_spec.write_text("# Spec v1\n", encoding="utf-8")
            proj_file = repo / "PROJECT.md"
            proj_file.write_text("CODE_REQ_A\n", encoding="utf-8")

            run1_reviews: list[dict] = []

            def run1(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                if role == "code":
                    (repo / "a.py").write_text("v = 2\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="auth-c")
                run1_reviews.append({"prompt": prompt, "resume_id": resume_id})
                return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=reject, session_id="rev-c")

            rc1 = orchestrator.run_code(
                prompt="Implement spec",
                spec_path=ext_spec,
                verify_cmd=None,
                author=adapters.AgentChoice("claude"),
                reviewer=adapters.AgentChoice("codex"),
                fixer=adapters.AgentChoice("claude"),
                cwd=repo,
                project_file=proj_file,
                max_rounds=2,
                runner=run1,
            )
            self.assertEqual(rc1, 1)
            # Round 2 follow-up prompt in the same run reminds reviewer to reread external spec
            self.assertEqual([r["resume_id"] for r in run1_reviews], [None, "rev-c"])
            self.assertIn(str(ext_spec), run1_reviews[1]["prompt"])
            self.assertIn("Re-read the specification", run1_reviews[1]["prompt"])
            self.assertNotIn("CODE_REQ_A", run1_reviews[1]["prompt"])

            # On resume (even with unchanged CODE_REQ_A), first resumed review gets both CODE_REQ_A and spec path
            ledger = next((repo / ".orchestrator" / "runs").glob("*.json"))
            ext_spec.write_text("# Spec v2\n", encoding="utf-8")
            run2_reviews: list[dict] = []

            def run2(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                run2_reviews.append({"prompt": prompt, "resume_id": resume_id})
                return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=approve, session_id="rev-c")

            rc2 = orchestrator.run_resume(ledger_path=ledger, max_rounds=2, runner=run2)
            self.assertEqual(rc2, 0)
            self.assertEqual([r["resume_id"] for r in run2_reviews], ["rev-c"])
            self.assertIn("CODE_REQ_A", run2_reviews[0]["prompt"])
            self.assertIn(str(ext_spec), run2_reviews[0]["prompt"])
            self.assertIn("Re-read the specification", run2_reviews[0]["prompt"])

    def test_fixer_session_reuse_default_and_fresh_fixer_flag(self) -> None:
        reject = {
            "approved": False,
            "summary": "Fix edge case",
            "blocking": [{"location": "a.py:1", "issue": "Zero unhandled", "suggested_fix": "Handle 0"}],
            "non_blocking": [],
        }
        approve = {"approved": True, "summary": "Good", "blocking": [], "non_blocking": []}

        # 1. --skip-author code loop reuses one fixer session across multiple rounds (verify-fix + review-fix)
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"a.py": "v = 1\n"})
            (repo / "a.py").write_text("v = 2\n", encoding="utf-8")
            flag_file = repo / "ok.flag"
            calls: list[dict] = []

            def skip_author_runner(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                calls.append({"agent": agent.label(), "role": role, "prompt": prompt, "resume_id": resume_id})
                if role == "code":
                    fix_n = sum(1 for c in calls if c["role"] == "code")
                    if fix_n == 1:
                        flag_file.write_text("ok", encoding="utf-8")
                    (repo / "a.py").write_text(f"v = {fix_n + 2}\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="fix-1")
                rev_n = sum(1 for c in calls if c["role"] == "review")
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured=reject if rev_n < 3 else approve,
                    session_id="rev-1",
                )

            rc = orchestrator.run_code(
                prompt="Fix existing changes",
                spec_path=None,
                verify_cmd="test -f ok.flag",
                author=adapters.AgentChoice("claude"),
                reviewer=adapters.AgentChoice("codex"),
                fixer=adapters.AgentChoice("claude"),
                cwd=repo,
                project_text="SKIP_AUTHOR_CTX",
                max_rounds=5,
                skip_author=True,
                runner=skip_author_runner,
            )
            self.assertEqual(rc, 0)
            fix_calls = [c for c in calls if c["role"] == "code"]
            # fix-verify-1 creates fix-1; fix-2 and fix-3 reuse fix-1 without repeating full project context
            self.assertEqual([c["resume_id"] for c in fix_calls], [None, "fix-1", "fix-1"])
            self.assertIn("SKIP_AUTHOR_CTX", fix_calls[0]["prompt"])
            self.assertNotIn("SKIP_AUTHOR_CTX", fix_calls[1]["prompt"])
            self.assertNotIn("SKIP_AUTHOR_CTX", fix_calls[2]["prompt"])

        # 2. Cross-agent fixer does NOT reuse author's session on fix-1, DOES reuse its own session on fix-2
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            spec_calls: list[dict] = []

            def cross_agent_runner(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                spec_calls.append({"agent": agent.name, "role": role, "prompt": prompt, "resume_id": resume_id})
                if role == "spec":
                    (cwd / "spec.md").write_text("# spec\n", encoding="utf-8")
                    sid = "auth-claude" if agent.name == "claude" else "fix-codex"
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id=sid)
                rev_n = sum(1 for c in spec_calls if c["role"] == "review")
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured=reject if rev_n < 3 else approve,
                    session_id="rev-agy",
                )

            rc = orchestrator.run_spec(
                prompt="Write spec",
                out_path=Path("spec.md"),
                author=adapters.AgentChoice("claude"),
                reviewer=adapters.AgentChoice("agy"),
                fixer=adapters.AgentChoice("codex"),
                cwd=cwd,
                project_text="CROSS_AGENT_CTX",
                max_rounds=4,
                runner=cross_agent_runner,
            )
            self.assertEqual(rc, 0)
            codex_fixes = [c for c in spec_calls if c["agent"] == "codex"]
            self.assertEqual([c["resume_id"] for c in codex_fixes], [None, "fix-codex"])
            self.assertIn("CROSS_AGENT_CTX", codex_fixes[0]["prompt"])
            self.assertNotIn("CROSS_AGENT_CTX", codex_fixes[1]["prompt"])

        # 3. --fresh-fixer via CLI forces a fresh fixer session + full context every round in code and spec,
        #    and rejects combining --fresh-fixer with --session.
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"a.py": "v = 1\n"})
            (repo / "a.py").write_text("v = 2\n", encoding="utf-8")

            self.assertEqual(
                orchestrator.main(
                    ["code", "Fix", "--dir", str(repo), "--session", "ext-1", "--fresh-fixer"]
                ),
                2,
            )

            fresh_code_calls: list[dict] = []

            def fresh_code_runner(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                fresh_code_calls.append({"role": role, "prompt": prompt, "resume_id": resume_id})
                if role == "code":
                    (repo / "a.py").write_text(f"v = {len(fresh_code_calls)}\n", encoding="utf-8")
                    return adapters.RunResult(
                        agent.label(), [], 0, 0.1, "", structured=DONE, session_id=f"c-{len(fresh_code_calls)}"
                    )
                rev_n = sum(1 for c in fresh_code_calls if c["role"] == "review")
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured=reject if rev_n < 3 else approve,
                    session_id="rev-1",
                )

            with mock.patch("orchestrator.run_agent", side_effect=fresh_code_runner):
                rc_code = orchestrator.main(
                    [
                        "code",
                        "Update v",
                        "--dir",
                        str(repo),
                        "--project",
                        "FRESH_FIX_CTX",
                        "--fresh-fixer",
                        "--max-rounds",
                        "4",
                    ]
                )
            self.assertEqual(rc_code, 0)
            code_writes = [c for c in fresh_code_calls if c["role"] == "code"]
            # author + fix-1 + fix-2 all start with resume_id=None and full project context
            self.assertEqual([c["resume_id"] for c in code_writes], [None, None, None])
            self.assertIn("FRESH_FIX_CTX", code_writes[1]["prompt"])
            self.assertIn("FRESH_FIX_CTX", code_writes[2]["prompt"])

            fresh_spec_calls: list[dict] = []

            def fresh_spec_runner(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                fresh_spec_calls.append({"role": role, "prompt": prompt, "resume_id": resume_id})
                if role == "spec":
                    (repo / "spec.md").write_text("# Spec\n", encoding="utf-8")
                    return adapters.RunResult(
                        agent.label(), [], 0, 0.1, "", structured=DONE, session_id=f"s-{len(fresh_spec_calls)}"
                    )
                rev_n = sum(1 for c in fresh_spec_calls if c["role"] == "review")
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured=reject if rev_n < 3 else approve,
                    session_id="rev-s",
                )

            with mock.patch("orchestrator.run_agent", side_effect=fresh_spec_runner):
                rc_spec = orchestrator.main(
                    [
                        "spec",
                        "Draft spec",
                        "--out",
                        "spec.md",
                        "--dir",
                        str(repo),
                        "--project",
                        "FRESH_SPEC_FIX_CTX",
                        "--fresh-fixer",
                        "--max-rounds",
                        "4",
                    ]
                )
            self.assertEqual(rc_spec, 0)
            spec_writes = [c for c in fresh_spec_calls if c["role"] == "spec"]
            self.assertEqual([c["resume_id"] for c in spec_writes], [None, None, None])
            self.assertIn("FRESH_SPEC_FIX_CTX", spec_writes[1]["prompt"])
            self.assertIn("FRESH_SPEC_FIX_CTX", spec_writes[2]["prompt"])

        # 4. resume preserves fixer session (cross-agent and effort changes), drops on agent/model switch,
        #    inherits fresh_fixer from ledger, and respects --fresh-fixer / --no-fresh-fixer.
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            self._init_git_repo(repo, {"a.py": "v = 1\n"})
            (repo / "a.py").write_text("v = 2\n", encoding="utf-8")

            def stop_after_fix1(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                if role == "code":
                    (repo / "a.py").write_text("v = 3\n", encoding="utf-8")
                    sid = "auth-claude" if agent.name == "claude" else "fix-agy-9"
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id=sid)
                return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=reject, session_id="rev-9")

            rc1 = orchestrator.run_code(
                prompt="Update v",
                spec_path=None,
                verify_cmd=None,
                author=adapters.AgentChoice("claude"),
                reviewer=adapters.AgentChoice("codex"),
                fixer=adapters.AgentChoice("agy", "gemini-4-neon", "high"),
                cwd=repo,
                max_rounds=2,
                runner=stop_after_fix1,
            )
            self.assertEqual(rc1, 1)
            orig_ledger = next((repo / ".orchestrator" / "runs").glob("*.json"))
            saved_text = orig_ledger.read_text(encoding="utf-8")

            def make_capture_runner(seen_fixes: list[tuple[str, str | None, str | None]]):
                rev_n = 0

                def _runner(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                    nonlocal rev_n
                    if role == "code":
                        seen_fixes.append((agent.label(), agent.effort, resume_id))
                        return adapters.RunResult(
                            agent.label(), [], 0, 0.1, "", structured=DONE, session_id=resume_id or "fix-new"
                        )
                    rev_n += 1
                    return adapters.RunResult(
                        agent.label(),
                        [],
                        0,
                        0.1,
                        "",
                        structured=reject if rev_n == 1 else approve,
                        session_id="rev-9",
                    )

                return _runner

            # 4a. Same cross-agent fixer + model (with effort override) resumes fix-agy-9
            seen_a: list[tuple[str, str | None, str | None]] = []
            copy_a = repo / "copy-a.json"
            copy_a.write_text(saved_text, encoding="utf-8")
            self.assertEqual(
                orchestrator.run_resume(
                    ledger_path=copy_a,
                    max_rounds=2,
                    fixer_effort_override="medium",
                    runner=make_capture_runner(seen_a),
                ),
                0,
            )
            self.assertEqual(seen_a, [("agy:gemini-4-neon", "medium", "fix-agy-9")])

            # 4b. Switching fixer model drops fix-agy-9
            seen_b: list[tuple[str, str | None, str | None]] = []
            copy_b = repo / "copy-b.json"
            copy_b.write_text(saved_text, encoding="utf-8")
            self.assertEqual(
                orchestrator.run_resume(
                    ledger_path=copy_b,
                    max_rounds=2,
                    fixer_override="agy:other-model",
                    runner=make_capture_runner(seen_b),
                ),
                0,
            )
            self.assertEqual(seen_b, [("agy:other-model", "high", None)])

            # 4c. CLI `resume --fresh-fixer` overrides reused-session ledger to fresh
            seen_c: list[tuple[str, str | None, str | None]] = []
            copy_c = repo / "copy-c.json"
            copy_c.write_text(saved_text, encoding="utf-8")
            with mock.patch("orchestrator.run_agent", side_effect=make_capture_runner(seen_c)):
                self.assertEqual(
                    orchestrator.main(["resume", str(copy_c), "--max-rounds", "2", "--fresh-fixer"]),
                    0,
                )
            self.assertEqual(seen_c, [("agy:gemini-4-neon", "high", None)])

            # 4d. Ledger recorded with fresh_fixer=True stays fresh on resume,
            #     unless overridden with --no-fresh-fixer
            fresh_data = json.loads(saved_text)
            fresh_data["meta"]["fresh_fixer"] = True
            copy_d = repo / "copy-d.json"
            copy_d.write_text(json.dumps(fresh_data), encoding="utf-8")
            seen_d: list[tuple[str, str | None, str | None]] = []
            self.assertEqual(
                orchestrator.run_resume(
                    ledger_path=copy_d, max_rounds=2, runner=make_capture_runner(seen_d)
                ),
                0,
            )
            self.assertEqual(seen_d, [("agy:gemini-4-neon", "high", None)])

            seen_e: list[tuple[str, str | None, str | None]] = []
            with mock.patch("orchestrator.run_agent", side_effect=make_capture_runner(seen_e)):
                self.assertEqual(
                    orchestrator.main(["resume", str(copy_d), "--max-rounds", "2", "--no-fresh-fixer"]),
                    0,
                )
            self.assertEqual(seen_e, [("agy:gemini-4-neon", "high", "fix-agy-9")])

    def test_missing_fixer_session_falls_back_on_resume_but_fails_loudly_for_explicit_session(self) -> None:
        reject = {
            "approved": False,
            "summary": "Fix bug",
            "blocking": [{"location": "a.py:1", "issue": "bug", "suggested_fix": "fix"}],
            "non_blocking": [],
        }
        approve = {"approved": True, "summary": "Good", "blocking": [], "non_blocking": []}

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve() / "repo"
            self._init_git_repo(repo, {"a.py": "v = 1\n"})
            (repo / "a.py").write_text("v = 2\n", encoding="utf-8")

            # 1. Explicit CLI --session <missing> must fail loudly (no silent fallback)
            def missing_explicit(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                if role == "review":
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=reject, session_id="rev-1")
                raise adapters.SessionNotFoundError(agent.label(), role, str(resume_id), "no rollout found")

            with mock.patch("orchestrator.run_agent", side_effect=missing_explicit):
                rc_explicit = orchestrator.main(
                    ["code", "Fix", "--dir", str(repo), "--session", "bad-ext-id", "--max-rounds", "2"]
                )
            self.assertEqual(rc_explicit, 2)

            # 2. Resumed ledger whose fixer session vanished falls back to fresh fix with full context,
            #    records session_reset, and adopts the new session for subsequent rounds.
            for p in (repo / ".orchestrator" / "runs").glob("*.json"):
                p.unlink()

            def init_runner(agent, role, prompt, run_cwd, **kw):
                if role == "code":
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="fix-gone")
                return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=reject, session_id="rev-1")

            rc1 = orchestrator.run_code(
                prompt="KEEP_FIX_TASK",
                spec_path=None,
                verify_cmd=None,
                author=adapters.AgentChoice("claude"),
                reviewer=adapters.AgentChoice("codex"),
                fixer=adapters.AgentChoice("claude"),
                cwd=repo,
                project_text="KEEP_FIX_PROJ",
                max_rounds=2,
                skip_author=True,
                runner=init_runner,
            )
            self.assertEqual(rc1, 1)
            ledger = next((repo / ".orchestrator" / "runs").glob("*.json"))

            fix_attempts: list[dict] = []
            rev_count = 0

            def resume_with_missing_fix(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                nonlocal rev_count
                if role == "review":
                    rev_count += 1
                    return adapters.RunResult(
                        agent.label(),
                        [],
                        0,
                        0.1,
                        "",
                        structured=reject if rev_count < 3 else approve,
                        session_id="rev-1",
                    )
                fix_attempts.append({"resume_id": resume_id, "prompt": prompt})
                if resume_id == "fix-gone":
                    raise adapters.SessionNotFoundError(agent.label(), role, resume_id, "session expired")
                return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="fix-fresh")

            rc2 = orchestrator.run_resume(ledger_path=ledger, max_rounds=3, runner=resume_with_missing_fix)
            self.assertEqual(rc2, 0)
            self.assertEqual([a["resume_id"] for a in fix_attempts], ["fix-gone", None, "fix-fresh"])
            self.assertIn("KEEP_FIX_TASK", fix_attempts[1]["prompt"])
            self.assertIn("KEEP_FIX_PROJ", fix_attempts[1]["prompt"])
            self.assertNotIn("KEEP_FIX_PROJ", fix_attempts[2]["prompt"])

            # 3. Shared author/fixer session: if author's session is missing on fix-1 and the fresh
            #    fallback fails (e.g. UsageLimitError) before returning a new session ID, subsequent
            #    resumes (in both code and spec) must start fresh instead of resurrecting auth-gone.
            for p in (repo / ".orchestrator" / "runs").glob("*.json"):
                p.unlink()

            def shared_code_fail_after_reset(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                if role == "review":
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=reject, session_id="rev-s")
                if resume_id is None and (repo / "a.py").read_text(encoding="utf-8") == "v = 2\n":
                    (repo / "a.py").write_text("v = 3\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="auth-gone")
                if resume_id == "auth-gone":
                    raise adapters.SessionNotFoundError(agent.label(), role, resume_id, "no rollout found")
                raise adapters.UsageLimitError(agent.label(), role, "usage limit reached")

            with self.assertRaises(adapters.UsageLimitError):
                orchestrator.run_code(
                    prompt="SHARED_CODE_TASK",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=repo,
                    project_text="SHARED_CODE_PROJ",
                    max_rounds=2,
                    runner=shared_code_fail_after_reset,
                )
            failed_code_ledger = next((repo / ".orchestrator" / "runs").glob("*.json"))

            # Hop 2: fails during review before fixer runs -> must still not resurrect auth-gone on Hop 3
            before_hop2 = set((repo / ".orchestrator" / "runs").glob("*.json"))
            with self.assertRaises(RuntimeError):
                orchestrator.run_resume(
                    ledger_path=failed_code_ledger,
                    max_rounds=2,
                    runner=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("transient review error")),
                )
            hop2_ledger = next(iter(set((repo / ".orchestrator" / "runs").glob("*.json")) - before_hop2))
            hop2_meta = json.loads(hop2_ledger.read_text(encoding="utf-8"))["meta"]
            self.assertIsNone(hop2_meta["initial_session_id"])
            self.assertIsNone(hop2_meta["initial_fixer_session_id"])

            hop3_fix_ids: list[str | None] = []
            hop3_rev = 0

            def hop3_runner(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                nonlocal hop3_rev
                if role == "review":
                    hop3_rev += 1
                    return adapters.RunResult(
                        agent.label(),
                        [],
                        0,
                        0.1,
                        "",
                        structured=reject if hop3_rev == 1 else approve,
                        session_id="rev-s",
                    )
                hop3_fix_ids.append(resume_id)
                return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="fix-new")

            self.assertEqual(
                orchestrator.run_resume(ledger_path=hop2_ledger, max_rounds=2, runner=hop3_runner),
                0,
            )
            self.assertEqual(hop3_fix_ids, [None])

            # Same check for run_spec when a shared session resets and fallback fails before a new ID
            spec_dir = Path(tmp).resolve() / "spec_reset"
            spec_dir.mkdir()
            spec_fix_step = 0

            def shared_spec_fail_after_reset(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                nonlocal spec_fix_step
                if role == "review":
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=reject, session_id="rev-sp")
                spec_fix_step += 1
                if spec_fix_step == 1:
                    (spec_dir / "s.md").write_text("# v1\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="spec-gone")
                if resume_id == "spec-gone":
                    raise adapters.SessionNotFoundError(agent.label(), role, resume_id, "session expired")
                raise RuntimeError("transient fallback failure")

            with self.assertRaises(RuntimeError):
                orchestrator.run_spec(
                    prompt="SHARED_SPEC_TASK",
                    out_path=Path("s.md"),
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=spec_dir,
                    max_rounds=2,
                    runner=shared_spec_fail_after_reset,
                )
            failed_spec_ledger = next((spec_dir / ".orchestrator" / "runs").glob("*.json"))

            # Even if initial_session_id were still populated in a ledger, explicit reset must not resurrect it
            spec_fix_ids: list[str | None] = []
            spec_rev = 0

            def spec_resume_runner(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                nonlocal spec_rev
                if role == "review":
                    spec_rev += 1
                    return adapters.RunResult(
                        agent.label(),
                        [],
                        0,
                        0.1,
                        "",
                        structured=reject if spec_rev == 1 else approve,
                        session_id="rev-sp",
                    )
                spec_fix_ids.append(resume_id)
                return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="spec-fresh")

            self.assertEqual(
                orchestrator.run_resume(ledger_path=failed_spec_ledger, max_rounds=2, runner=spec_resume_runner),
                0,
            )
            self.assertEqual(spec_fix_ids, [None])

            # 4. Switching fixer temporarily to another agent and then back to the author must
            #    recover the author's still-valid session ID.
            switch_repo = Path(tmp).resolve() / "switch_back"
            self._init_git_repo(switch_repo, {"a.py": "v = 1\n"})

            def run1_author_then_limit(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                if role == "code" and resume_id is None:
                    (switch_repo / "a.py").write_text("v = 2\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="auth-valid-1")
                if role == "review":
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=reject, session_id="rev-sw")
                raise adapters.UsageLimitError(agent.label(), role, "claude quota reached")

            with self.assertRaises(adapters.UsageLimitError):
                orchestrator.run_code(
                    prompt="SWITCH_BACK_TASK",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=switch_repo,
                    max_rounds=2,
                    runner=run1_author_then_limit,
                )
            sw_ledger1 = next((switch_repo / ".orchestrator" / "runs").glob("*.json"))

            # Hop 2: resume with temporary fixer agy (stops at max_rounds=2)
            before_sw2 = set((switch_repo / ".orchestrator" / "runs").glob("*.json"))
            temp_fix_ids: list[str | None] = []

            def run2_temp_fixer(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                if role == "code":
                    temp_fix_ids.append(resume_id)
                    (switch_repo / "a.py").write_text("v = 3\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="agy-temp-1")
                return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=reject, session_id="rev-sw")

            self.assertEqual(
                orchestrator.run_resume(
                    ledger_path=sw_ledger1, max_rounds=2, fixer_override="agy", runner=run2_temp_fixer
                ),
                1,
            )
            self.assertEqual(temp_fix_ids, [None])
            sw_ledger2 = next(iter(set((switch_repo / ".orchestrator" / "runs").glob("*.json")) - before_sw2))

            # Hop 3: switch --fixer back to claude -> must recover auth-valid-1
            back_fix_ids: list[str | None] = []
            sw3_rev = 0

            def run3_back_to_author(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                nonlocal sw3_rev
                if role == "review":
                    sw3_rev += 1
                    return adapters.RunResult(
                        agent.label(),
                        [],
                        0,
                        0.1,
                        "",
                        structured=reject if sw3_rev == 1 else approve,
                        session_id="rev-sw",
                    )
                back_fix_ids.append(resume_id)
                return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="auth-valid-1")

            self.assertEqual(
                orchestrator.run_resume(
                    ledger_path=sw_ledger2, max_rounds=2, fixer_override="claude", runner=run3_back_to_author
                ),
                0,
            )
            self.assertEqual(back_fix_ids, ["auth-valid-1"])

            # 5. Explicit --session strictness survives resume when reviewer hits a usage limit
            #    before the attached session is first used.
            strict_repo = Path(tmp).resolve() / "strict_resume"
            self._init_git_repo(strict_repo, {"a.py": "v = 1\n"})
            (strict_repo / "a.py").write_text("v = 2\n", encoding="utf-8")

            def rev_limit_before_fix(agent, role, prompt, run_cwd, **kw):
                raise adapters.UsageLimitError(agent.label(), role, "reviewer quota reached")

            with mock.patch("orchestrator.run_agent", side_effect=rev_limit_before_fix):
                rc_s1 = orchestrator.main(
                    ["code", "Fix", "--dir", str(strict_repo), "--session", "ext-strict-1", "--max-rounds", "2"]
                )
            self.assertEqual(rc_s1, 2)
            strict_ledger = next((strict_repo / ".orchestrator" / "runs").glob("*.json"))

            strict_fix_calls: list[str | None] = []

            def expired_attached_on_resume(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                if role == "review":
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=reject, session_id="rev-alt")
                strict_fix_calls.append(resume_id)
                raise adapters.SessionNotFoundError(agent.label(), role, str(resume_id), "no rollout found")

            with mock.patch("orchestrator.run_agent", side_effect=expired_attached_on_resume):
                rc_s2 = orchestrator.main(["resume", str(strict_ledger), "--reviewer", "agy"])
            self.assertEqual(rc_s2, 2)
            self.assertEqual(strict_fix_calls, ["ext-strict-1"])

            # 6. Explicit --session strictness survives a temporary --fixer switch and switch back
            before_temp = set((strict_repo / ".orchestrator" / "runs").glob("*.json"))

            def temp_fixer_stop(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                if role == "review":
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=reject, session_id="rev-t")
                (strict_repo / "a.py").write_text("v = 3\n", encoding="utf-8")
                return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="agy-temp-s")

            with mock.patch("orchestrator.run_agent", side_effect=temp_fixer_stop):
                rc_t1 = orchestrator.main(
                    ["resume", str(strict_ledger), "--reviewer", "codex", "--fixer", "agy", "--max-rounds", "2"]
                )
            self.assertEqual(rc_t1, 1)
            temp_ledger = next(iter(set((strict_repo / ".orchestrator" / "runs").glob("*.json")) - before_temp))

            back_strict_calls: list[str | None] = []

            def expired_after_switch_back(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                if role == "review":
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=reject, session_id="rev-t")
                back_strict_calls.append(resume_id)
                raise adapters.SessionNotFoundError(agent.label(), role, str(resume_id), "no rollout found")

            with mock.patch("orchestrator.run_agent", side_effect=expired_after_switch_back):
                rc_t2 = orchestrator.main(["resume", str(temp_ledger), "--fixer", "claude"])
            self.assertEqual(rc_t2, 2)
            self.assertEqual(back_strict_calls, ["ext-strict-1"])

            # 6b. Explicit --session strictness also survives `resume --author agy` when fixer stays claude
            author_override_calls: list[str | None] = []

            def expired_after_author_override(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                if role == "review":
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=reject, session_id="rev-ao")
                author_override_calls.append(resume_id)
                raise adapters.SessionNotFoundError(agent.label(), role, str(resume_id), "no rollout found")

            with mock.patch("orchestrator.run_agent", side_effect=expired_after_author_override):
                rc_ao = orchestrator.main(
                    ["resume", str(strict_ledger), "--author", "agy", "--reviewer", "codex"]
                )
            self.assertEqual(rc_ao, 2)
            self.assertEqual(author_override_calls, ["ext-strict-1"])

            # 7. --author-session where author omits session_id and reviewer hits usage limit before
            #    first fix must still recover the supplied author session on resume (code & spec).
            omit_repo = Path(tmp).resolve() / "author_omit_sid"
            self._init_git_repo(omit_repo, {"a.py": "v = 1\n"})

            def author_omits_sid_then_rev_limit(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                if role == "code":
                    (omit_repo / "a.py").write_text("v = 2\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id=None)
                raise adapters.UsageLimitError(agent.label(), role, "reviewer limit")

            with mock.patch("orchestrator.run_agent", side_effect=author_omits_sid_then_rev_limit):
                rc_o1 = orchestrator.main(
                    [
                        "code",
                        "Task",
                        "--dir",
                        str(omit_repo),
                        "--author",
                        "claude",
                        "--author-session",
                        "ext-auth-omit",
                        "--reviewer",
                        "codex",
                    ]
                )
            self.assertEqual(rc_o1, 2)
            omit_ledger = next((omit_repo / ".orchestrator" / "runs").glob("*.json"))

            omit_fix_ids: list[str | None] = []
            omit_rev = 0

            def resume_after_omitted_sid(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                nonlocal omit_rev
                if role == "review":
                    omit_rev += 1
                    return adapters.RunResult(
                        agent.label(),
                        [],
                        0,
                        0.1,
                        "",
                        structured=reject if omit_rev == 1 else approve,
                        session_id="rev-o",
                    )
                omit_fix_ids.append(resume_id)
                return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="ext-auth-omit")

            self.assertEqual(
                orchestrator.run_resume(
                    ledger_path=omit_ledger, reviewer_override="agy", runner=resume_after_omitted_sid
                ),
                0,
            )
            self.assertEqual(omit_fix_ids, ["ext-auth-omit"])

            # Same for spec when author omits session_id (and also when ledger had null initial_fixer_session_id)
            omit_spec_dir = Path(tmp).resolve() / "spec_omit_sid"
            omit_spec_dir.mkdir()

            def spec_author_omits_sid(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                if role == "spec":
                    (omit_spec_dir / "s.md").write_text("# v1\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id=None)
                raise adapters.UsageLimitError(agent.label(), role, "reviewer limit")

            with mock.patch("orchestrator.run_agent", side_effect=spec_author_omits_sid):
                rc_so1 = orchestrator.main(
                    [
                        "spec",
                        "Write spec",
                        "--out",
                        "s.md",
                        "--dir",
                        str(omit_spec_dir),
                        "--author",
                        "claude",
                        "--author-session",
                        "ext-spec-omit",
                        "--reviewer",
                        "codex",
                    ]
                )
            self.assertEqual(rc_so1, 2)
            omit_spec_ledger = next((omit_spec_dir / ".orchestrator" / "runs").glob("*.json"))

            # Verify both direct ledger and a ledger whose initial_fixer_session_id is null (not reset)
            spec_omit_ids: list[str | None] = []
            spec_omit_rev = 0

            def resume_spec_omit(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                nonlocal spec_omit_rev
                if role == "review":
                    spec_omit_rev += 1
                    return adapters.RunResult(
                        agent.label(),
                        [],
                        0,
                        0.1,
                        "",
                        structured=reject if spec_omit_rev == 1 else approve,
                        session_id="rev-so",
                    )
                spec_omit_ids.append(resume_id)
                return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="ext-spec-omit")

            self.assertEqual(
                orchestrator.run_resume(
                    ledger_path=omit_spec_ledger, reviewer_override="agy", runner=resume_spec_omit
                ),
                0,
            )
            self.assertEqual(spec_omit_ids, ["ext-spec-omit"])

            # 8. Pending fixer reply restores the active session ID even when the needs_human
            #    response omits session_id (both --session and a separate fixer reusing its session).
            pending_repo = Path(tmp).resolve() / "pending_omit_sid"
            self._init_git_repo(pending_repo, {"a.py": "v = 1\n"})
            (pending_repo / "a.py").write_text("v = 2\n", encoding="utf-8")

            def session_fixer_needs_human_no_sid(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                if role == "review":
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=reject, session_id="rev-p1")
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"status": "needs_human", "summary": "Confirm", "questions": ["Proceed?"]},
                    session_id=None,
                )

            with self.assertRaises(orchestrator.HumanInputRequired):
                orchestrator.run_code(
                    prompt="Fix with attached session",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("claude"),
                    cwd=pending_repo,
                    skip_author=True,
                    initial_author_session="ext-pending-1",
                    strict_session_id="ext-pending-1",
                    runner=session_fixer_needs_human_no_sid,
                    input_fn=lambda _: "q",
                )
            pending_ledger1 = next((pending_repo / ".orchestrator" / "runs").glob("*.json"))

            reply_resume_ids1: list[str | None] = []

            def finish_pending1(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                if role == "code":
                    reply_resume_ids1.append(resume_id)
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id=None)
                return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=approve, session_id="rev-p1")

            ans1 = iter(["yes", ""])
            self.assertEqual(
                orchestrator.run_resume(
                    ledger_path=pending_ledger1, runner=finish_pending1, input_fn=lambda _: next(ans1)
                ),
                0,
            )
            self.assertEqual(reply_resume_ids1, ["ext-pending-1"])

            # Separate fixer (author=claude, fixer=agy): fix-1 gets agy-sess-1, fix-2 asks for
            # human input without echoing session_id -> resume sends reply to agy-sess-1.
            sep_repo = Path(tmp).resolve() / "sep_pending_omit_sid"
            self._init_git_repo(sep_repo, {"a.py": "v = 1\n"})
            agy_fix_turn = 0

            def sep_fixer_needs_human_no_sid(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                nonlocal agy_fix_turn
                if role == "review":
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=reject, session_id="rev-p2")
                if agent.name == "claude":
                    (sep_repo / "a.py").write_text("v = 2\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="auth-c2")
                agy_fix_turn += 1
                if agy_fix_turn == 1:
                    (sep_repo / "a.py").write_text("v = 3\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="agy-sess-1")
                return adapters.RunResult(
                    agent.label(),
                    [],
                    0,
                    0.1,
                    "",
                    structured={"status": "needs_human", "summary": "Confirm", "questions": ["Keep?"]},
                    session_id=None,
                )

            with self.assertRaises(orchestrator.HumanInputRequired):
                orchestrator.run_code(
                    prompt="Implement and fix",
                    spec_path=None,
                    verify_cmd=None,
                    author=adapters.AgentChoice("claude"),
                    reviewer=adapters.AgentChoice("codex"),
                    fixer=adapters.AgentChoice("agy"),
                    cwd=sep_repo,
                    max_rounds=3,
                    runner=sep_fixer_needs_human_no_sid,
                    input_fn=lambda _: "q",
                )
            pending_ledger2 = next((sep_repo / ".orchestrator" / "runs").glob("*.json"))

            reply_resume_ids2: list[str | None] = []

            def finish_pending2(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                if role == "code":
                    reply_resume_ids2.append(resume_id)
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="agy-sess-1")
                return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=approve, session_id="rev-p2")

            ans2 = iter(["keep it", ""])
            self.assertEqual(
                orchestrator.run_resume(
                    ledger_path=pending_ledger2, runner=finish_pending2, input_fn=lambda _: next(ans2)
                ),
                0,
            )
            self.assertEqual(reply_resume_ids2, ["agy-sess-1"])

            # 9. Legacy pre-upgrade --session checkpoint (has resumed_review=True and
            #    initial_session_id, but no strict_session_id / strict_initial_session /
            #    initial_fixer_session_id) must still fail loudly when the attachment expired.
            legacy_data = json.loads(strict_ledger.read_text(encoding="utf-8"))
            for key in ("strict_session_id", "strict_initial_session", "initial_fixer_session_id", "fresh_fixer", "fixer_session_reset"):
                legacy_data["meta"].pop(key, None)
            legacy_ledger = strict_repo / "legacy-attached.json"
            legacy_ledger.write_text(json.dumps(legacy_data), encoding="utf-8")

            legacy_fix_calls: list[str | None] = []

            def expired_legacy_attachment(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                if role == "review":
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=reject, session_id="rev-leg")
                legacy_fix_calls.append(resume_id)
                raise adapters.SessionNotFoundError(agent.label(), role, str(resume_id), "no rollout found")

            with mock.patch("orchestrator.run_agent", side_effect=expired_legacy_attachment):
                rc_leg = orchestrator.main(["resume", str(legacy_ledger), "--reviewer", "agy"])
            self.assertEqual(rc_leg, 2)
            self.assertEqual(legacy_fix_calls, ["ext-strict-1"])

    def test_author_session_reuses_session_for_spec_and_code_author_and_validates_conflicts(self) -> None:
        reject = {
            "approved": False,
            "summary": "Needs fix",
            "blocking": [{"location": "a.py:1", "issue": "gap", "suggested_fix": "fix"}],
            "non_blocking": [],
        }
        approve = {"approved": True, "summary": "Good", "blocking": [], "non_blocking": []}

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve() / "repo"
            self._init_git_repo(repo, {"a.py": "v = 1\n"})

            # 1. Invalid combinations are rejected loudly
            for bad_argv in (
                ["code", "Task", "--dir", str(repo), "--author-session", "   ", "--dry-run"],
                ["code", "Task", "--dir", str(repo), "--session", "s1", "--author-session", "s2", "--dry-run"],
                ["code", "Task", "--dir", str(repo), "--skip-author", "--author-session", "s2", "--dry-run"],
                ["spec", "Task", "--out", "s.md", "--dir", str(repo), "--skip-author", "--author-session", "s2", "--dry-run"],
            ):
                self.assertEqual(orchestrator.main(bad_argv), 2, bad_argv)

            # 2. `spec --author-session` runs author in existing session and reuses it for fixer by default
            spec_calls: list[dict] = []

            def spec_runner(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                spec_calls.append({"agent": agent.name, "role": role, "resume_id": resume_id})
                if role == "spec":
                    (repo / "spec.md").write_text("# Spec\n", encoding="utf-8")
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id="shared-s1")
                rev_n = sum(1 for c in spec_calls if c["role"] == "review")
                return adapters.RunResult(
                    agent.label(), [], 0, 0.1, "", structured=reject if rev_n == 1 else approve, session_id="rev-s"
                )

            with mock.patch("orchestrator.run_agent", side_effect=spec_runner):
                rc_spec = orchestrator.main(
                    [
                        "spec",
                        "Write auth spec",
                        "--out",
                        "spec.md",
                        "--dir",
                        str(repo),
                        "--author",
                        "claude",
                        "--author-session",
                        "shared-s1",
                        "--reviewer",
                        "codex",
                    ]
                )
            self.assertEqual(rc_spec, 0)
            self.assertEqual(
                [(c["role"], c["resume_id"]) for c in spec_calls],
                [("spec", "shared-s1"), ("review", None), ("spec", "shared-s1"), ("review", "rev-s")],
            )

            # 3. `code --author-session` runs coder in the same session, and supports --fresh-fixer
            code_calls: list[dict] = []

            def code_runner(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                code_calls.append({"agent": agent.name, "role": role, "resume_id": resume_id})
                if role == "code":
                    (repo / "a.py").write_text(f"v = {len(code_calls)}\n", encoding="utf-8")
                    return adapters.RunResult(
                        agent.label(),
                        [],
                        0,
                        0.1,
                        "",
                        structured=DONE,
                        session_id=resume_id or f"fresh-{len(code_calls)}",
                    )
                rev_n = sum(1 for c in code_calls if c["role"] == "review")
                return adapters.RunResult(
                    agent.label(), [], 0, 0.1, "", structured=reject if rev_n == 1 else approve, session_id="rev-c"
                )

            with mock.patch("orchestrator.run_agent", side_effect=code_runner):
                rc_code = orchestrator.main(
                    [
                        "code",
                        "--spec",
                        "spec.md",
                        "--dir",
                        str(repo),
                        "--author",
                        "claude",
                        "--author-session",
                        "shared-s1",
                        "--reviewer",
                        "codex",
                    ]
                )
            self.assertEqual(rc_code, 0)
            self.assertEqual(
                [(c["role"], c["resume_id"]) for c in code_calls],
                [("code", "shared-s1"), ("review", None), ("code", "shared-s1"), ("review", "rev-c")],
            )

            # With --fresh-fixer, author still resumes shared-s1 while fixer starts fresh
            code_calls.clear()
            with mock.patch("orchestrator.run_agent", side_effect=code_runner):
                rc_fresh = orchestrator.main(
                    [
                        "code",
                        "--spec",
                        "spec.md",
                        "--dir",
                        str(repo),
                        "--author",
                        "claude",
                        "--author-session",
                        "shared-s1",
                        "--fresh-fixer",
                        "--reviewer",
                        "codex",
                    ]
                )
            self.assertEqual(rc_fresh, 0)
            self.assertEqual(
                [(c["role"], c["resume_id"]) for c in code_calls],
                [("code", "shared-s1"), ("review", None), ("code", None), ("review", "rev-c")],
            )

            # With cross-agent fixer, author resumes shared-s1 while fixer uses its own session across rounds
            cross_calls: list[dict] = []

            def cross_runner(agent, role, prompt, run_cwd, *, resume_id=None, **kw):
                cross_calls.append({"agent": agent.name, "role": role, "resume_id": resume_id})
                if role == "code":
                    (repo / "a.py").write_text(f"v = {len(cross_calls)}\n", encoding="utf-8")
                    sid = "shared-s1" if agent.name == "claude" else "agy-fix-1"
                    return adapters.RunResult(agent.label(), [], 0, 0.1, "", structured=DONE, session_id=sid)
                rev_n = sum(1 for c in cross_calls if c["role"] == "review")
                return adapters.RunResult(
                    agent.label(), [], 0, 0.1, "", structured=reject if rev_n < 3 else approve, session_id="rev-x"
                )

            with mock.patch("orchestrator.run_agent", side_effect=cross_runner):
                rc_cross = orchestrator.main(
                    [
                        "code",
                        "--spec",
                        "spec.md",
                        "--dir",
                        str(repo),
                        "--author",
                        "claude",
                        "--author-session",
                        "shared-s1",
                        "--fixer",
                        "agy",
                        "--reviewer",
                        "codex",
                    ]
                )
            self.assertEqual(rc_cross, 0)
            self.assertEqual(
                [(c["agent"], c["role"], c["resume_id"]) for c in cross_calls if c["role"] == "code"],
                [
                    ("claude", "code", "shared-s1"),
                    ("agy", "code", None),
                    ("agy", "code", "agy-fix-1"),
                ],
            )


if __name__ == "__main__":
    unittest.main()
