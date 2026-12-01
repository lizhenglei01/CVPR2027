"""Continuous scheduling with unfinished tasks and independent experiments."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts/python'
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location('rsi_queue_scheduler', SCRIPTS / 'rsi_queue_scheduler.py')
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)


def results(candidates):
    return {t: {'candidate_next_round': t in candidates, 'score': None if t in candidates else 1.0}
            for t in queue.BENCHMARK_TASKS}


class ContinuousSchedulingTests(unittest.TestCase):
    def test_excludes_passed_running_and_grading_tasks(self):
        jobs = {'task_007': {'status': 'grading', 'started_at': 1},
                'task_008': {'status': 'grading_blocked', 'started_at': 2}}
        chosen = queue.select_continuous_candidate(
            results({'task_005', 'task_007', 'task_008', 'task_010'}), jobs, [], {'task_005'})
        self.assertEqual(chosen, 'task_010')

    def test_fewer_attempts_then_oldest_for_fair_retries(self):
        jobs = {t: {'status': 'scored', 'started_at': at}
                for t, at in [('task_005', 1), ('task_007', 3), ('task_010', 2)]}
        self.assertEqual(queue.select_continuous_candidate(
            results(set(jobs)), jobs, [{'task': 'task_005'}], set()), 'task_010')

    def test_no_candidate_when_all_passed(self):
        self.assertIsNone(queue.select_continuous_candidate(results(set()), {}, [], set()))

    def make_scheduler(self, root, candidates, running_count=2):
        scheduler = queue.Scheduler.__new__(queue.Scheduler)
        scheduler.root = Path(root)
        scheduler.children = {}
        scheduler.state = {'tasks': ['task_005', 'task_007', 'task_008'],
                           'jobs': {}, 'continuous': True, 'max_parallel': 7,
                           'previous_attempts': []}
        for i, t in enumerate(scheduler.state['tasks']):
            scheduler.state['jobs'][t] = {
                'task': t, 'status': 'running' if i < running_count else 'scored',
                'started_at': i + 1, 'pid': 100 + i,
                'run_dir': str(Path(root) / t), 'result_path': str(Path(root) / t / 'result.json'),
                'container_ids': [], 'managed': False}
        scheduler.adopt = lambda _: None
        scheduler.containers = lambda: []
        scheduler.owned_containers = lambda *args: []
        scheduler.persist = lambda: None
        launched = []

        def launch(t, retry=False):
            launched.append((t, retry))
            scheduler.state['jobs'][t] = {
                'task': t, 'status': 'running', 'pid': 200 + len(launched),
                'started_at': 100, 'container_ids': [], 'managed': False,
                'run_dir': str(Path(root) / t),
                'result_path': str(Path(root) / t / 'result.json')}

        scheduler.launch = launch

        def report():
            data = results(candidates)
            scheduler.state['next_candidate_queue'] = [t for t in data if data[t]['candidate_next_round']]
            queue.atomic_json(Path(root) / 'benchmark_summary_82.json', {'tasks': data})

        scheduler.finalize_benchmark = report
        scheduler._test_results = results(candidates)
        return scheduler, launched

    def test_fills_seven_without_waiting_for_unfinished_round(self):
        with tempfile.TemporaryDirectory() as root:
            scheduler, launched = self.make_scheduler(root, {'task_008', 'task_010', 'task_015', 'task_018', 'task_019'})
            # Independent experiment booting without a container also uses a slot.
            foreign = {'task': 'task_058', 'pid': 999}
            with patch.object(queue, 'running_tasks', return_value=[foreign]), \
                    patch.object(queue, 'process_alive', return_value=True), \
                    patch.object(queue, 'benchmark_results', return_value=scheduler._test_results):
                scheduler.tick()
            self.assertEqual(len(launched), 4)
            self.assertEqual(scheduler.state['occupied_slots'], 7)
            self.assertEqual({t for t, _ in launched},
                             {'task_010', 'task_015', 'task_018', 'task_019'})
            self.assertFalse(scheduler.state['complete'])

    def test_excludes_same_task_running_in_another_campaign(self):
        with tempfile.TemporaryDirectory() as root:
            scheduler, launched = self.make_scheduler(root, {'task_008'})
            with patch.object(queue, 'running_tasks', return_value=[{'task': 'task_008', 'pid': 999}]), \
                    patch.object(queue, 'process_alive', return_value=True):
                scheduler.tick()
            self.assertEqual(launched, [])
            self.assertFalse(scheduler.state['complete'])

    def test_new_launch_not_mistaken_for_queue_completion(self):
        with tempfile.TemporaryDirectory() as root:
            scheduler, launched = self.make_scheduler(root, {'task_008'}, running_count=0)
            with patch.object(queue, 'running_tasks', return_value=[]), \
                    patch.object(queue, 'benchmark_results', return_value=scheduler._test_results):
                scheduler.tick()
            self.assertEqual(launched, [('task_008', True)])
            self.assertFalse(scheduler.state['complete'])

    def test_stops_when_all_reach_threshold_and_no_active_jobs(self):
        with tempfile.TemporaryDirectory() as root:
            scheduler, launched = self.make_scheduler(root, set(), running_count=0)
            with patch.object(queue, 'running_tasks', return_value=[]):
                scheduler.tick()
            self.assertEqual(launched, [])
            self.assertTrue(scheduler.state['complete'])

    def test_full_slots_do_not_generate_candidates(self):
        with tempfile.TemporaryDirectory() as root:
            scheduler, launched = self.make_scheduler(root, {'task_010'})
            scheduler.state['max_parallel'] = 2
            with patch.object(queue, 'running_tasks', return_value=[]), \
                    patch.object(queue, 'process_alive', return_value=True), \
                    patch.object(scheduler, 'finalize_benchmark') as generate, \
                    patch.object(queue, 'benchmark_results') as scan:
                scheduler.tick()
            generate.assert_not_called()
            scan.assert_not_called()
            self.assertEqual(launched, [])

    def test_sufficient_cached_candidates_are_consumed_without_regeneration(self):
        with tempfile.TemporaryDirectory() as root:
            scheduler, launched = self.make_scheduler(root, {'task_010', 'task_015'})
            scheduler.state.update(max_parallel=3,
                                   pending_candidates=['task_010', 'task_015'],
                                   next_candidate_queue=['task_010', 'task_015'])
            with patch.object(queue, 'running_tasks', return_value=[]), \
                    patch.object(queue, 'process_alive', return_value=True), \
                    patch.object(scheduler, 'finalize_benchmark') as generate, \
                    patch.object(queue, 'benchmark_results', return_value=scheduler._test_results) as scan:
                scheduler.tick()
                scheduler.tick()
            generate.assert_not_called()
            self.assertEqual(launched, [('task_010', False)])
            self.assertEqual(scheduler.state['pending_candidates'], ['task_015'])
            self.assertEqual(scan.call_args.kwargs['task_scope'], ('task_010',))
            self.assertEqual(scan.call_count, 1)

    def test_cached_candidate_that_passed_elsewhere_is_skipped(self):
        with tempfile.TemporaryDirectory() as root:
            scheduler, launched = self.make_scheduler(root, {'task_010'})
            scheduler.state.update(max_parallel=3, pending_candidates=['task_010'],
                                   next_candidate_queue=['task_010'])
            with patch.object(queue, 'running_tasks', return_value=[]), \
                    patch.object(queue, 'process_alive', return_value=True), \
                    patch.object(scheduler, 'finalize_benchmark') as generate, \
                    patch.object(queue, 'benchmark_results', return_value=results(set())):
                scheduler.tick()
            generate.assert_not_called()
            self.assertEqual(launched, [])
            self.assertEqual(scheduler.state['pending_candidates'], [])


if __name__ == '__main__':
    unittest.main()
