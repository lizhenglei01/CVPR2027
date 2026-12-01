"""Run limits stop roles before grading, including nested rollback cleanup."""
import json
import os
from pathlib import Path
import signal
import tempfile
import time
from types import ModuleType
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from core.grading import run_until_success
from core.run_budget import (AgentBudget, AgentBudgetStop, bounded_guest_action,
                             budget_cleanup, budgeted_attempt, current_budget)
from core.loop import _call_with_transport_pause
from llm.client import LLMTransportError
from core.trace import ArtifactSink


class RunBudgetTests(unittest.TestCase):
    def result(self):
        return SimpleNamespace(status="budget", wall_secs=0)

    def test_alarm_unwinds_nested_verifier_before_scoring(self):
        events = []

        @budget_cleanup
        def rollback():
            events.append("rollback")

        @budgeted_attempt
        def verifier():
            try:
                time.sleep(.15)
            finally:
                rollback()

        @budgeted_attempt
        def actor():
            budget = current_budget()
            result, history = self.result(), [{"role": "assistant", "content": "partial"}]
            budget.track(result, history)
            verifier()
            self.fail("Actor resumed after expiration")

        with AgentBudget(time.time() + .03):
            result, history = actor()
        self.assertEqual(result.status, "timeout")
        self.assertEqual(len(history), 1)
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL)[0], 0)
        with tempfile.TemporaryDirectory() as directory:
            sink = ArtifactSink(directory)
            def grade():
                self.assertIsNone(current_budget())
                self.assertEqual(events, ["rollback"])
                events.append("grade")
                return .4
            sink.save_result({"status": result.status,
                              "score": run_until_success(grade)})
            saved = json.loads((Path(directory) / "result.json").read_text())
        self.assertEqual(events, ["rollback", "grade"])
        self.assertEqual(saved, {"status": "timeout", "score": .4})

    def test_round_limit_combines_roles_and_keeps_last_action(self):
        events = []
        @budgeted_attempt
        def verifier():
            budget = current_budget()
            budget.check()
            budget.turns += 1
            events.append("verifier_action")
            budget.check()

        @budgeted_attempt
        def actor():
            budget = current_budget()
            result = self.result()
            budget.track(result, [])
            budget.turns += 1
            events.append("actor_action")
            verifier()

        with AgentBudget(time.time() + 10, rounds=2):
            result, _ = actor()
        self.assertEqual(result.status, "round_limit")
        self.assertEqual(events, ["actor_action", "verifier_action"])

    def test_round_only_budget_has_no_alarm_and_preserves_guest_timeout(self):
        seen = []

        class VM:
            @bounded_guest_action
            def run_script(self, lang, code, timeout=600, cap=0):
                seen.append(timeout)

        @budgeted_attempt
        def actor():
            budget = current_budget()
            budget.track(self.result(), [])
            self.assertEqual(signal.getitimer(signal.ITIMER_REAL)[0], 0)
            VM().run_script("bash", "work", timeout=123)
            budget.turns += 1
            budget.check()

        with AgentBudget(None, rounds=1):
            result, _ = actor()
        self.assertEqual(result.status, "round_limit")
        self.assertEqual(seen, [123])

    def test_round_only_mode_stops_persistent_403_without_agent_turns(self):
        attempts = []

        def rejected():
            attempts.append(1)
            raise LLMTransportError("model", RuntimeError("denied"),
                                    recoverable=True, status_code=403)

        with patch.dict(os.environ, {"RSIAGENT_NO_TIME_LIMIT": "1"}):
            with self.assertRaises(LLMTransportError):
                _call_with_transport_pause(
                    rejected, SimpleNamespace(llm_infra_retry_secs=0))
        self.assertEqual(len(attempts), 3)

    def test_guest_action_finishes_before_stop_and_is_bounded(self):
        events = []
        class VM:
            @bounded_guest_action
            def run_script(self, lang, code, timeout=600, cap=0):
                events.append(timeout)
                os.kill(os.getpid(), signal.SIGTERM)
                events.append("action_finished")
        @budgeted_attempt
        def actor():
            budget = current_budget()
            budget.track(self.result(), [])
            VM().run_script("bash", "work")
            budget.check()
        with AgentBudget(time.time() + 10):
            result, _ = actor()
        self.assertLessEqual(events[0], 40)
        self.assertEqual(events[1], "action_finished")
        self.assertEqual(result.status, "timeout")

    def test_stop_during_cleanup_does_not_interrupt_rollback(self):
        events = []
        @budget_cleanup
        def cleanup():
            os.kill(os.getpid(), signal.SIGTERM)
            events.append("restored")
        @budgeted_attempt
        def actor():
            budget = current_budget()
            budget.track(self.result(), [])
            cleanup()
            budget.check()
        with AgentBudget(time.time() + 10):
            result, _ = actor()
        self.assertEqual(events, ["restored"])
        self.assertEqual(result.status, "timeout")

    def test_cleanup_failure_is_never_converted_into_a_score(self):
        @budgeted_attempt
        def actor():
            budget = current_budget()
            budget.track(self.result(), [])
            try:
                budget.request_stop("timeout")
            finally:
                raise RuntimeError("rollback failed")
        with self.assertRaisesRegex(RuntimeError, "rollback failed"):
            with AgentBudget(time.time() + 10):
                actor()

    def test_without_budget_preserves_existing_behavior(self):
        @budgeted_attempt
        def attempt():
            raise AgentBudgetStop("operator")
        with self.assertRaises(AgentBudgetStop):
            attempt()

    def test_osworld_runner_grades_partial_candidate_on_each_limit(self):
        from benchmarks.osworld import task as runner
        from config.settings import Config
        from core import loop
        from env.vm import Trace

        for reason in ("timeout", "round_limit"):
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as directory:
                events = []
                cfg = Config(independent_verify=False, max_iters=500,
                             wall_clock_secs=1000, max_resumes=0)
                candidate = {"written": False}
                class Desktop:
                    controller = SimpleNamespace(http_server="http://unused")
                    provider = SimpleNamespace(container=None)
                    user_simulator = None
                    def __init__(self, **kwargs):
                        pass
                    def reset(self, **kwargs):
                        pass
                    def evaluate(self):
                        self_test.assertIsNone(current_budget())
                        self_test.assertEqual(signal.getitimer(signal.ITIMER_REAL)[0], 0)
                        self_test.assertTrue(candidate["written"])
                        events.append("grade")
                        return {"score": .5}
                    def close(self):
                        events.append("close")
                class VM:
                    def run_script(self, *args, **kwargs):
                        candidate["written"] = True
                        return Trace("partial saved\n[exit 0]", exit_code=0)
                self_test = self
                calls = 0
                def chat(*args, **kwargs):
                    nonlocal calls
                    calls += 1
                    if calls == 1:
                        return '{"program":{"lang":"bash","code":"save partial"}}'
                    time.sleep(.5)
                    self.fail("Agent continued past deadline")
                loader = ModuleType("task_loader")
                loader.resolve_task_json_path = lambda **kw: "unused"
                loader.load_task_config = lambda *a, **kw: {"instruction": "work"}
                desktop_module = ModuleType("desktop_env.desktop_env")
                desktop_module.DesktopEnv = Desktop
                desktop_package = ModuleType("desktop_env")
                desktop_package.__path__ = []
                evaluators_package = ModuleType("desktop_env.evaluators")
                evaluators_package.__path__ = []
                evaluator_guard = ModuleType("desktop_env.evaluators.model_client")
                evaluator_guard.evaluate_with_model_guard = lambda evaluate, **kwargs: evaluate()
                argv = ["task", "task_test", "--tag", reason, "--time-limit", ".15"]
                if reason == "round_limit":
                    argv += ["--total-round-limit", "1"]
                with patch.dict(os.environ, {}, clear=True), \
                     patch.dict("sys.modules", {"task_loader": loader,
                                                "desktop_env": desktop_package,
                                                "desktop_env.desktop_env": desktop_module,
                                                "desktop_env.evaluators": evaluators_package,
                                                "desktop_env.evaluators.model_client": evaluator_guard}), \
                     patch("sys.argv", argv), \
                     patch.object(runner, "RSIAGENT_ROOT", Path(directory)), \
                     patch.object(runner, "load_config", return_value=cfg), \
                     patch.object(runner, "configure_associated_benchmark_lock", return_value=None), \
                     patch.object(runner, "normalize_verifier_config_paths"), \
                     patch.object(runner, "VM", return_value=VM()), \
                     patch("benchmarks.osworld.runtime._install_paths"), \
                     patch("benchmarks.osworld.provider.prepare_checkpointable_docker_provider"), \
                     patch.object(loop, "_snapshot", return_value={}), \
                     patch.object(loop, "chat", side_effect=chat):
                    runner.main()
                saved = json.loads((Path(directory) / "results/task_test" /
                                    ("seed0_" + reason) / "result.json").read_text())
                self.assertEqual(saved["status"], reason)
                self.assertEqual(saved["score"], .5)
                self.assertEqual(saved["official_evaluator_successful_calls"], 1)
                self.assertEqual(events, ["grade", "close"])


if __name__ == "__main__":
    unittest.main()
