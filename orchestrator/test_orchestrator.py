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


class OrchestratorLoopTests(unittest.TestCase):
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
            # Reviewer is always fresh; same-agent fixer resumes author's session
            self.assertIsNone(calls[1]["resume_id"])
            self.assertEqual(calls[2]["resume_id"], "s-auth")
            self.assertIsNone(calls[3]["resume_id"])

            self.assertFalse((cwd / ".orchestrator" / "runs").exists())
            self.assertFalse((cwd / ".orchestrator").exists())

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
            self.assertFalse((cwd / ".orchestrator" / "runs").exists())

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
            self.assertFalse((repo / ".orchestrator" / "runs").exists())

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
            self.assertFalse((cwd / ".orchestrator" / "runs").exists())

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

            # Task B finishes and is approved in the same repo -> removes only Task B's ledger;
            # Task A's recovery ledger and .orchestrator/project.md must stay intact.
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
            self.assertEqual(list((repo / ".orchestrator" / "runs").glob("*.json")), [task_a_ledger])
            self.assertTrue(project_md.exists())

            # Now resume Task A to approval -> removes both Task A's resumed ledger and original
            # recovery ledger, then removes the now-empty .orchestrator/runs while keeping project.md.
            rc_a = orchestrator.run_resume(
                ledger_path=task_a_ledger,
                runner=ok_runner,
                input_fn=lambda _: "yes",
            )
            self.assertEqual(rc_a, 0)
            self.assertFalse((repo / ".orchestrator" / "runs").exists())
            self.assertTrue(project_md.exists())
            self.assertEqual(project_md.read_text(encoding="utf-8"), "Keep this project context.\n")

            # Untrusted resumed_ledgers entries inside a checkpoint JSON must never be deleted
            runs_dir = repo / ".orchestrator" / "runs"
            runs_dir.mkdir(parents=True)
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
            rc_crafted = orchestrator.run_resume(ledger_path=crafted_ledger, runner=ok_runner)
            self.assertEqual(rc_crafted, 0)
            self.assertFalse(crafted_ledger.exists())
            self.assertTrue(unrelated_ledger.exists())


if __name__ == "__main__":
    unittest.main()
