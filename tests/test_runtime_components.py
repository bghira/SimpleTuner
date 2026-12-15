"""
Component tests for data backend runtime components.

This test suite validates the runtime components that handle dataloader
iteration, batch fetching, and other dynamic aspects of the data backend
system during training.
"""

import queue
import random
import threading
import time
import unittest
from contextvars import ContextVar
from types import SimpleNamespace
from typing import Any, Dict
from unittest.mock import MagicMock, Mock, patch

import torch

from simpletuner.helpers.data_backend.runtime import BatchFetcher
from simpletuner.helpers.data_backend.runtime import batch_fetcher as batch_fetcher_module
from simpletuner.helpers.data_backend.runtime import dataloader_iterator as dataloader_module
from simpletuner.helpers.data_backend.runtime import get_backend_weight, random_dataloader_iterator, select_dataloader_index


class TestDatasetMixer(unittest.TestCase):
    def test_rank_agreed_limits_keep_selection_and_resume_in_sync(self):
        from simpletuner.helpers.training.exceptions import MultiDatasetExhausted
        from simpletuner.helpers.training.state_tracker import StateTracker

        counts_by_rank = [{"a": 4, "b": 3}, {"a": 3, "b": 3}]

        def create_fetcher(counts, consumed, saved=None):
            backends = {}
            for name, count in counts.items():
                remaining = iter(range(consumed.count(name), count))

                def read(remaining=remaining, name=name):
                    try:
                        return {"dataset": name, "position": next(remaining)}
                    except StopIteration as exc:
                        raise MultiDatasetExhausted() from exc

                backends[name] = SimpleNamespace(
                    config={}, training_batch_count=lambda count=count: count, get_data_loader=read
                )
            mixer = dataloader_module.DatasetMixer(backends, 1, 0, saved)
            fetcher = BatchFetcher(step=mixer.step, max_size=8, datasets=backends, mixer=mixer)
            fetcher.fetch_responses()
            return fetcher

        args = SimpleNamespace(seed=17, data_backend_sampling="auto-weighting")
        results_by_rank = []
        with (
            patch.object(StateTracker, "get_args", return_value=args),
            patch.object(dataloader_module, "gather_across_processes", return_value=counts_by_rank),
        ):
            for counts in counts_by_rank:
                initial = create_fetcher(counts, [])
                batches = [initial.next_response(step) for step in range(1, 7)]
                self.assertIs(initial.next_response(7), False)
                self.assertCountEqual((batch["dataset"] for batch in batches), ["a"] * 3 + ["b"] * 3)
                consumed = [batch["dataset"] for batch in batches[:2]]
                resumed = create_fetcher(counts, consumed, batches[1]["dataset_mixer_state"])
                self.assertEqual([resumed.next_response(step) for step in range(3, 7)], batches[2:])
                self.assertIs(resumed.next_response(7), False)
                results_by_rank.append(batches)
        self.assertEqual(*results_by_rank)

    def test_resume_uses_consumed_phase_and_exhaustion_with_prefetch(self):
        import json
        import tempfile
        from pathlib import Path

        from simpletuner.helpers.training.exceptions import MultiDatasetExhausted
        from simpletuner.helpers.training.state_tracker import StateTracker

        configs = {"a": {"slider_strength": 1}, "b": {"slider_strength": -1}, "c": {}}
        configs = {name: {**config, "webshart": {"sampling_policy": "global"}} for name, config in configs.items()}

        class Loader:
            def __init__(self, name, left):
                self.name, self.left, self.config = name, left, configs[name]
                self.acknowledged = []

            def __iter__(self):
                return self

            def __next__(self):
                if not self.left:
                    raise MultiDatasetExhausted()
                self.left -= 1
                return {"name": self.name, "dataset_continuation": self.left}

            def acknowledge_batch(self, continuation):
                self.acknowledged.append(continuation)

        def loaders(counts):
            return {name: Loader(name, count) for name, count in counts.items()}

        with (
            patch.object(StateTracker, "args", SimpleNamespace(seed=42, gradient_accumulation_steps=2)),
            patch.object(StateTracker, "_pending_dataset_configs", configs.copy()),
            patch.object(StateTracker, "repeats", {}),
            patch.object(StateTracker, "exhausted_backends", []),
            patch.object(StateTracker, "consumed_dataset_mixer", None),
            patch.object(StateTracker, "dataset_schedule", {}),
            tempfile.TemporaryDirectory() as directory,
        ):
            initial = {"a": 1, "b": 4, "c": 3}
            backends = loaders(initial)
            mixer = dataloader_module.DatasetMixer(backends, 1, 18)
            fetcher = BatchFetcher(step=18, max_size=10, datasets=backends, mixer=mixer)
            fetcher.fetch_responses()
            batches = [fetcher.next_response(19 + i) for i in range(8)]
            self.assertFalse(fetcher.next_response(27))
            self.assertEqual(mixer.state_dict()["exhausted_backends"], sorted(initial))
            self.assertEqual(set(backends), set(initial))
            for batch in batches:
                backends[batch["name"]].acknowledge_batch(batch["dataset_continuation"])
            for name, count in initial.items():
                self.assertEqual(backends[name].acknowledged, list(reversed(range(count))))
            self.assertEqual(StateTracker.dataset_schedule, {})
            self.assertEqual(StateTracker.repeats, {})
            self.assertEqual(StateTracker.exhausted_backends, [])
            for split in (1, 4, 6):
                frontier = batches[split - 1]["dataset_mixer_state"]
                StateTracker.consumed_dataset_mixer = frontier
                path = Path(directory) / "state.json"
                StateTracker.save_training_state(path)
                saved = json.loads(path.read_text())
                self.assertEqual(saved["exhausted_backends"], frontier["exhausted_backends"])
                remaining = {
                    name: count - sum(b["name"] == name for b in batches[:split]) for name, count in initial.items()
                }
                restored = loaders(remaining)
                resumed = dataloader_module.DatasetMixer(restored, 1, 999, saved["dataset_mixer"])
                tail = [random_dataloader_iterator(999, restored, mixer=resumed) for _ in range(8 - split)]
                self.assertEqual(tail, batches[split:])
            configs["b"]["probability"] = 0.01
            with self.assertRaisesRegex(ValueError, "weights"):
                dataloader_module.DatasetMixer(loaders(initial), 1, 0, frontier)


class TestBatchFetcher(unittest.TestCase):
    """Test the BatchFetcher class for background data loading"""

    def setUp(self):
        """Set up test fixtures"""
        self.datasets = {"dataset1": Mock(), "dataset2": Mock()}

    def test_batch_fetcher_initialization(self):
        """Test BatchFetcher initialization with default parameters"""
        fetcher = BatchFetcher(step=100, max_size=5, datasets=self.datasets)

        self.assertEqual(fetcher.step, 100)
        self.assertEqual(fetcher.queue.maxsize, 5)
        self.assertEqual(fetcher.datasets, self.datasets)
        self.assertTrue(fetcher.keep_running)

    def test_batch_fetcher_initialization_custom_params(self):
        """Test BatchFetcher initialization with custom parameters"""
        fetcher = BatchFetcher(step=500, max_size=10, datasets=self.datasets)

        self.assertEqual(fetcher.step, 500)
        self.assertEqual(fetcher.queue.maxsize, 10)
        self.assertEqual(fetcher.datasets, self.datasets)
        self.assertTrue(fetcher.keep_running)

    def test_batch_fetcher_initialization_empty_datasets(self):
        """Test BatchFetcher initialization with empty datasets"""
        empty_datasets = {}
        fetcher = BatchFetcher(step=100, max_size=5, datasets=empty_datasets)

        self.assertEqual(fetcher.datasets, empty_datasets)
        self.assertTrue(fetcher.keep_running)

    @patch("simpletuner.helpers.data_backend.runtime.batch_fetcher.random_dataloader_iterator")
    def test_fetch_responses_single_iteration(self, mock_iterator):
        """Test fetch_responses method for single iteration"""
        mock_iterator.return_value = {"batch": "data", "step": 100}

        fetcher = BatchFetcher(step=100, max_size=5, datasets=self.datasets)

        # Stop immediately to test just one iteration
        fetcher.keep_running = False

        # Run fetch_responses
        fetcher.fetch_responses()

        # Verify that data was added to queue
        self.assertEqual(fetcher.queue.qsize(), 1)

        # Verify the correct data was added
        queued_data = fetcher.queue.get()
        self.assertEqual(queued_data, {"batch": "data", "step": 100})

        # Verify random_dataloader_iterator was called correctly
        mock_iterator.assert_called_once_with(100, self.datasets)

    @patch("simpletuner.helpers.data_backend.runtime.batch_fetcher.random_dataloader_iterator")
    @patch("time.sleep")
    def test_fetch_responses_multiple_iterations(self, mock_sleep, mock_iterator):
        """Test fetch_responses method for multiple iterations"""
        mock_iterator.side_effect = [
            {"batch": "data1", "step": 100},
            {"batch": "data2", "step": 101},
            {"batch": "data3", "step": 102},
        ]

        fetcher = BatchFetcher(step=100, max_size=10, datasets=self.datasets)

        # Create a counter to stop after a few iterations
        iteration_count = 0
        original_keep_running = fetcher.keep_running

        def check_iteration():
            nonlocal iteration_count
            iteration_count += 1
            return iteration_count <= 3 and original_keep_running

        # Replace keep_running with our counter
        type(fetcher).keep_running = property(lambda self: check_iteration())

        # Run fetch_responses
        fetcher.fetch_responses()

        # Verify that multiple batches were added
        self.assertGreaterEqual(fetcher.queue.qsize(), 1)

        # Verify iterator was called multiple times
        self.assertGreater(mock_iterator.call_count, 1)

    @patch("simpletuner.helpers.data_backend.runtime.batch_fetcher.random_dataloader_iterator")
    def test_prefetch_starts_from_last_consumed_schedule_hint(self, mock_iterator):
        mock_iterator.side_effect = lambda step, datasets: {"step": step}
        fetcher = BatchFetcher(step=100, max_size=3, datasets=self.datasets)

        fetcher.fetch_responses()

        self.assertEqual(
            [call.args[0] for call in mock_iterator.call_args_list],
            [100, 101, 102],
        )

    def test_runtime_iterator_does_not_advance_epoch_state_during_prefetch(self):
        mock_iterator = Mock(return_value={"batch": "data"})
        with (
            patch.object(batch_fetcher_module, "DEFAULT_RANDOM_ITERATOR", mock_iterator),
            patch.object(batch_fetcher_module, "random_dataloader_iterator", mock_iterator),
        ):
            fetcher = BatchFetcher(step=100, max_size=1, datasets=self.datasets)
            fetcher.fetch_responses()

        mock_iterator.assert_called_once_with(100, self.datasets, update_epoch_step=False)

    @patch("simpletuner.helpers.data_backend.runtime.batch_fetcher.random_dataloader_iterator")
    def test_fetch_responses_queue_full_behavior(self, mock_iterator):
        """Test fetch_responses behavior when queue is full"""
        mock_iterator.side_effect = [{"batch": "data1"}, {"batch": "data2"}, {"batch": "data3"}]

        # Create fetcher with small queue
        fetcher = BatchFetcher(step=100, max_size=1, datasets=self.datasets)

        # Stop after enough iterations to test queue full behavior
        iteration_count = 0

        def limited_keep_running():
            nonlocal iteration_count
            iteration_count += 1
            return iteration_count <= 2

        type(fetcher).keep_running = property(lambda self: limited_keep_running())

        # Run fetch_responses - should handle queue full gracefully
        fetcher.fetch_responses()

        # Queue should be at maximum capacity
        self.assertEqual(fetcher.queue.qsize(), 1)

    @patch("simpletuner.helpers.data_backend.runtime.batch_fetcher._set_epoch_step_for_training_step")
    @patch("simpletuner.helpers.data_backend.runtime.batch_fetcher.random_dataloader_iterator")
    def test_full_queue_wakes_on_consume_and_stop(self, mock_iterator, _mock_set_epoch_step):
        mock_iterator.side_effect = lambda step, datasets: {"step": step}
        fetcher = BatchFetcher(step=0, max_size=1, datasets=self.datasets)
        first_wait = threading.Event()
        second_wait = threading.Event()
        waits = iter((first_wait, second_wait))
        wait_for_space = fetcher._space_available.wait

        def announce_wait():
            next(waits).set()
            return wait_for_space()

        with patch.object(fetcher._space_available, "wait", side_effect=announce_wait):
            thread = fetcher.start_fetching()
            try:
                self.assertTrue(first_wait.wait(timeout=2))
                self.assertEqual(fetcher.next_response(1), {"step": 0})
                self.assertTrue(second_wait.wait(timeout=2))
                fetcher.stop_fetching()
                thread.join(timeout=2)
                self.assertFalse(thread.is_alive())
                self.assertEqual(fetcher.next_response(2), {"step": 1})
                self.assertEqual(mock_iterator.call_count, 2)
            finally:
                fetcher.stop_fetching()
                fetcher._space_available.set()
                thread.join(timeout=2)

    @patch("simpletuner.helpers.data_backend.runtime.batch_fetcher._set_epoch_step_for_training_step")
    def test_next_response_with_data_available(self, mock_set_epoch_step):
        """Test next_response method when data is available"""
        fetcher = BatchFetcher(step=100, max_size=5, datasets=self.datasets)

        # Add test data to queue
        test_data = {"batch": "test_data", "step": 100}
        fetcher.queue.put(test_data)

        # Get next response
        result = fetcher.next_response(step=101)

        # Verify step was updated
        self.assertEqual(fetcher.step, 101)

        # Verify correct data was returned
        self.assertEqual(result, test_data)
        mock_set_epoch_step.assert_called_once_with(101)

    @patch("simpletuner.helpers.data_backend.runtime.batch_fetcher._set_epoch_step_for_training_step")
    def test_next_response_with_empty_queue(self, mock_set_epoch_step):
        """Test next_response method blocks when queue is empty"""
        fetcher = BatchFetcher(step=100, max_size=5, datasets=self.datasets)

        # Add data in a separate thread after a short delay
        def add_data_later():
            time.sleep(0.1)
            test_data = {"batch": "delayed_data", "step": 100}
            fetcher.queue.put(test_data)

        thread = threading.Thread(target=add_data_later)
        thread.start()

        # This should block until data is available
        start_time = time.time()
        result = fetcher.next_response(step=101)
        elapsed_time = time.time() - start_time

        thread.join()

        # Verify it actually waited
        self.assertGreater(elapsed_time, 0.05)

        # Verify correct data was returned
        self.assertEqual(result, {"batch": "delayed_data", "step": 100})

        # Verify step was updated
        self.assertEqual(fetcher.step, 101)
        mock_set_epoch_step.assert_called_once_with(101)

    def test_stop_fetching(self):
        """Test stop_fetching method"""
        fetcher = BatchFetcher(step=100, max_size=5, datasets=self.datasets)

        # Initially should be running
        self.assertTrue(fetcher.keep_running)

        # Stop fetching
        fetcher.stop_fetching()

        # Should no longer be running
        self.assertFalse(fetcher.keep_running)

    def test_start_fetching_runs_in_callers_context(self):
        fetcher = BatchFetcher(step=100, max_size=5, datasets=self.datasets)
        active_run = ContextVar("active_run", default=None)
        observed = []
        token = active_run.set("training")
        try:
            with patch.object(fetcher, "fetch_responses", side_effect=lambda: observed.append(active_run.get())):
                thread = fetcher.start_fetching()
                thread.join(timeout=5)
        finally:
            active_run.reset(token)
        self.assertFalse(thread.is_alive())
        self.assertIs(fetcher._thread, thread)
        self.assertTrue(thread.daemon)
        self.assertEqual(observed, ["training"])

    @patch("simpletuner.helpers.data_backend.runtime.batch_fetcher.random_dataloader_iterator")
    def test_fetch_responses_exception_handling(self, mock_iterator):
        """Test fetch_responses handles exceptions gracefully"""
        # Make iterator raise an exception
        mock_iterator.side_effect = Exception("Test exception")

        fetcher = BatchFetcher(step=100, max_size=5, datasets=self.datasets)
        fetcher.keep_running = False  # Stop after one iteration

        # This should not raise an exception
        try:
            fetcher.fetch_responses()
        except Exception as e:
            self.fail(f"fetch_responses raised an exception: {e}")

    def test_prefetch_drains_ready_batch_then_surfaces_source_failure(self):
        for failure in (OSError("R2 read failed"), ValueError("source revision changed"), StopIteration()):
            with (
                self.subTest(failure=failure),
                patch.object(batch_fetcher_module, "random_dataloader_iterator", side_effect=[{"batch": 1}, failure]),
            ):
                fetcher = BatchFetcher(step=0, max_size=2, datasets=self.datasets)
                thread = fetcher.start_fetching()
                thread.join(timeout=2)
                self.assertFalse(thread.is_alive())
                self.assertEqual(fetcher.next_response(1), {"batch": 1})
                if isinstance(failure, StopIteration):
                    self.assertIs(fetcher.next_response(2), False)
                else:
                    with self.assertRaisesRegex(type(failure), str(failure)):
                        fetcher.next_response(2)

    def test_prefetch_preserves_first_shard_failure_for_waiting_readers(self):
        from simpletuner.helpers.data_backend.runtime.shard_availability import DistributedShardReaders

        readers = DistributedShardReaders(torch.distributed.HashStore(), threading.Event())
        with patch.object(torch.distributed, "get_rank", return_value=1):
            for error in (OSError("shard read failed"), RuntimeError("peer stopped")):
                fetcher = BatchFetcher(step=0, shard_readers=readers)
                with patch.object(batch_fetcher_module, "random_dataloader_iterator", side_effect=error):
                    fetcher.fetch_responses()
                with self.assertRaises(type(error)) as raised:
                    fetcher.next_response(1)
                self.assertIs(raised.exception, error)
                self.assertTrue(readers.store.check(["failed"]))
                origin = readers.store.get("failed").decode()
                self.assertIn("Original traceback from rank 1", origin)
                self.assertIn("OSError: shard read failed", origin)

    def test_queue_properties(self):
        """Test that queue has correct properties"""
        fetcher = BatchFetcher(step=100, max_size=7, datasets=self.datasets)

        # Queue should be a Queue instance
        self.assertIsInstance(fetcher.queue, queue.Queue)

        # Queue should have correct max size
        self.assertEqual(fetcher.queue.maxsize, 7)

        # Queue should initially be empty
        self.assertTrue(fetcher.queue.empty())


class TestDataloaderIterator(unittest.TestCase):
    """Test dataloader iteration functions"""

    def setUp(self):
        """Set up test fixtures"""
        self.mock_backend1 = Mock()
        self.mock_backend1.id = "backend1"
        self.mock_backend1.get_data_loader.return_value = "dataloader1"

        self.mock_backend2 = Mock()
        self.mock_backend2.id = "backend2"
        self.mock_backend2.get_data_loader.return_value = "dataloader2"

    def tearDown(self):
        dataloader_module._SCALED_SAMPLERS.clear()

    def test_get_backend_weight_with_probability(self):
        """Test get_backend_weight with probability setting"""
        backend_config = {"probability": 0.7}

        weight = get_backend_weight("test_id", backend_config, step=100)

        self.assertEqual(weight, 0.7)

    def test_get_backend_weight_without_probability(self):
        """Test get_backend_weight with default weight (no probability)"""
        backend_config = {}

        weight = get_backend_weight("test_id", backend_config, step=100)

        self.assertEqual(weight, 1.0)

    def test_get_backend_weight_with_zero_probability(self):
        """Test get_backend_weight with zero probability"""
        backend_config = {"probability": 0.0}

        weight = get_backend_weight("test_id", backend_config, step=100)

        self.assertEqual(weight, 0.0)

    def test_get_backend_weight_with_high_probability(self):
        """Test get_backend_weight with probability > 1.0"""
        backend_config = {"probability": 1.5}

        weight = get_backend_weight("test_id", backend_config, step=100)

        self.assertEqual(weight, 1.5)

    def test_select_dataloader_index_single_backend(self):
        """Test select_dataloader_index with single backend"""
        backends = {"backend1": self.mock_backend1}

        result = select_dataloader_index(step=100, backends=backends)

        self.assertEqual(result, "backend1")

    def test_select_dataloader_index_multiple_backends(self):
        """Test select_dataloader_index with multiple backends"""
        backends = {"backend1": self.mock_backend1, "backend2": self.mock_backend2}

        # Test multiple times to ensure we get different results
        results = set()
        for i in range(100):
            result = select_dataloader_index(step=i, backends=backends)
            results.add(result)

        # Should get both backends eventually with random selection
        self.assertTrue(len(results) >= 1)  # At least one backend selected
        self.assertTrue(all(r in ["backend1", "backend2"] for r in results))

    @patch("simpletuner.helpers.data_backend.runtime.dataloader_iterator.StateTracker.get_args")
    def test_select_dataloader_index_is_independent_of_global_rng(self, mock_get_args):
        mock_get_args.return_value = SimpleNamespace(seed=1234, data_backend_sampling="uniform")
        backends = {"backend1": self.mock_backend1, "backend2": self.mock_backend2}

        torch.manual_seed(1)
        first_sequence = [select_dataloader_index(step=step, backends=backends) for step in range(32)]
        torch.manual_seed(987654)
        torch.rand(127)
        second_sequence = [select_dataloader_index(step=step, backends=backends) for step in range(32)]

        self.assertEqual(first_sequence, second_sequence)

    def test_select_dataloader_index_empty_backends(self):
        """Test select_dataloader_index with empty backends"""
        backends = {}

        with self.assertRaises((IndexError, KeyError, ValueError)):
            select_dataloader_index(step=100, backends=backends)

    @patch("simpletuner.helpers.data_backend.runtime.dataloader_iterator.StateTracker")
    def test_select_dataloader_index_no_active_misconfig(self, mock_state_tracker):
        """Test select_dataloader_index raises error when no active backends and no exhausted backends"""
        # Set up mock to indicate no exhausted backends (misconfiguration)
        mock_state_tracker.exhausted_backends = []
        mock_state_tracker.get_epoch.return_value = 1
        mock_state_tracker.get_global_step.return_value = 0
        mock_state_tracker.get_data_backend_config.return_value = {"start_epoch": 5}

        # Backend with start_epoch in the future
        backend_config = {"start_epoch": 5}
        backends = {"future_backend": backend_config}

        with self.assertRaises(ValueError) as context:
            select_dataloader_index(step=100, backends=backends)

        self.assertIn("No active datasets available", str(context.exception))

    @patch("simpletuner.helpers.data_backend.runtime.dataloader_iterator.StateTracker")
    def test_select_dataloader_index_no_active_with_exhausted(self, mock_state_tracker):
        """Test select_dataloader_index returns None when no active backends but some exhausted"""
        # Set up mock to indicate some exhausted backends (normal epoch end)
        mock_state_tracker.exhausted_backends = ["exhausted_backend1"]
        mock_state_tracker.get_data_backend_config.return_value = {"start_epoch": 5}

        # Backend with start_epoch in the future
        backend_config = {"start_epoch": 5}
        backends = {"future_backend": backend_config}

        result = select_dataloader_index(step=100, backends=backends)
        self.assertIsNone(result)

    @patch("simpletuner.helpers.data_backend.runtime.dataloader_iterator.select_dataloader_index")
    @patch("simpletuner.helpers.data_backend.runtime.dataloader_iterator.StateTracker")
    def test_random_dataloader_iterator_returns_false_on_no_active(self, mock_state_tracker, mock_select):
        """Test random_dataloader_iterator returns False when select_dataloader_index returns None"""
        mock_select.return_value = None
        mock_state_tracker.get_args.return_value = Mock(gradient_accumulation_steps=1)
        backends = {"backend1": self.mock_backend1}

        result = random_dataloader_iterator(step=100, backends=backends)

        self.assertFalse(result)

    @patch("simpletuner.helpers.data_backend.runtime.dataloader_iterator.select_dataloader_index")
    def test_random_dataloader_iterator_single_backend(self, mock_select):
        """Test random_dataloader_iterator with single backend"""
        mock_select.return_value = "backend1"
        backends = {"backend1": self.mock_backend1}

        result = random_dataloader_iterator(step=100, backends=backends)

        # Verify select_dataloader_index was called correctly
        mock_select.assert_called_once_with(100, backends, mixer=None)

        # Verify get_data_loader was called
        self.mock_backend1.get_data_loader.assert_called_once()

        # Verify correct dataloader was returned
        self.assertEqual(result, "dataloader1")

    @patch("simpletuner.helpers.data_backend.runtime.dataloader_iterator.StateTracker")
    @patch("simpletuner.helpers.data_backend.runtime.dataloader_iterator.select_dataloader_index")
    def test_random_dataloader_iterator_can_defer_epoch_state_update(self, mock_select, mock_state_tracker):
        mock_select.return_value = "backend1"
        backends = {"backend1": self.mock_backend1}

        result = random_dataloader_iterator(step=100, backends=backends, update_epoch_step=False)

        self.assertEqual(result, "dataloader1")
        mock_state_tracker.set_epoch_step.assert_not_called()

    @patch("simpletuner.helpers.data_backend.runtime.dataloader_iterator.select_dataloader_index")
    def test_random_dataloader_iterator_multiple_backends(self, mock_select):
        """Test random_dataloader_iterator with multiple backends"""
        mock_select.return_value = "backend2"
        backends = {"backend1": self.mock_backend1, "backend2": self.mock_backend2}

        result = random_dataloader_iterator(step=200, backends=backends)

        # Verify select_dataloader_index was called correctly
        mock_select.assert_called_once_with(200, backends, mixer=None)

        # Verify correct backend's get_data_loader was called
        self.mock_backend2.get_data_loader.assert_called_once()
        self.mock_backend1.get_data_loader.assert_not_called()

        # Verify correct dataloader was returned
        self.assertEqual(result, "dataloader2")

    @patch("simpletuner.helpers.data_backend.runtime.dataloader_iterator.select_dataloader_index")
    def test_random_dataloader_iterator_backend_not_found(self, mock_select):
        """Test random_dataloader_iterator when selected backend doesn't exist"""
        mock_select.return_value = "nonexistent_backend"
        backends = {"backend1": self.mock_backend1}

        with self.assertRaises(KeyError):
            random_dataloader_iterator(step=100, backends=backends)

    def test_random_dataloader_iterator_empty_backends(self):
        """Test random_dataloader_iterator with empty backends"""
        backends = {}

        with self.assertRaises((IndexError, KeyError, ValueError)):
            random_dataloader_iterator(step=100, backends=backends)

    def test_random_dataloader_iterator_backend_method_error(self):
        """Test random_dataloader_iterator when backend's get_data_loader fails"""
        self.mock_backend1.get_data_loader.side_effect = Exception("Dataloader error")
        backends = {"backend1": self.mock_backend1}

        with patch("simpletuner.helpers.data_backend.runtime.dataloader_iterator.select_dataloader_index") as mock_select:
            mock_select.return_value = "backend1"

        with self.assertRaises(Exception) as context:
            random_dataloader_iterator(step=100, backends=backends)

            self.assertIn("Dataloader error", str(context.exception))

    @patch("simpletuner.helpers.data_backend.runtime.dataloader_iterator.select_dataloader_index")
    def test_random_iterator_slider_cycle_respects_strength_groups(self, mock_select):
        """Ensure slider_strength sampling cycles positive/negative/neutral backends."""

        class DummyBackend:
            def __init__(self, name: str, strength: float | None):
                self.name = name
                self.slider_strength = strength
                self.config = {"probability": 1.0}

            def get_data_loader(self):
                return f"{self.name}_loader"

        backends = {
            "positive": DummyBackend("positive", 0.5),
            "negative": DummyBackend("negative", -0.5),
            "neutral": DummyBackend("neutral", None),
        }

        results = [random_dataloader_iterator(step=idx, backends=backends) for idx in range(3)]

        self.assertEqual(results, ["positive_loader", "negative_loader", "neutral_loader"])
        mock_select.assert_not_called()

    @patch("simpletuner.helpers.data_backend.runtime.dataloader_iterator.StateTracker")
    @patch("simpletuner.helpers.data_backend.runtime.dataloader_iterator.select_dataloader_index", return_value="dataset")
    def test_repeats_belong_to_the_provider_schedule_when_present(self, mock_select, mock_state_tracker):
        from simpletuner.helpers.training.exceptions import MultiDatasetExhausted

        mock_state_tracker.get_repeats.return_value = 0
        for uses_schedule in (True, False):
            with self.subTest(uses_schedule=uses_schedule):
                mock_state_tracker.reset_mock()
                get_batch = Mock(side_effect=[MultiDatasetExhausted(), {"batch": "repeat"}])
                runtime = SimpleNamespace(
                    config={"repeats": 1}, uses_native_schedule=uses_schedule, get_data_loader=get_batch
                )
                backends = {"dataset": runtime}
                result = random_dataloader_iterator(1, backends, update_epoch_step=False)
                if uses_schedule:
                    self.assertIs(result, False)
                    self.assertEqual(backends, {})
                    get_batch.assert_called_once()
                    mock_state_tracker.increment_repeats.assert_not_called()
                else:
                    self.assertEqual(result, {"batch": "repeat"})
                    mock_state_tracker.increment_repeats.assert_called_once_with("dataset")


class TestRuntimeIntegration(unittest.TestCase):
    """Integration tests for runtime components working together"""

    def setUp(self):
        """Set up test fixtures"""
        self.mock_backend1 = Mock()
        self.mock_backend1.id = "backend1"
        self.mock_backend1.get_data_loader.return_value = {"data": "from_backend1"}

        self.mock_backend2 = Mock()
        self.mock_backend2.id = "backend2"
        self.mock_backend2.get_data_loader.return_value = {"data": "from_backend2"}

        self.backends = {"backend1": self.mock_backend1, "backend2": self.mock_backend2}

    @patch("simpletuner.helpers.data_backend.runtime.batch_fetcher.random_dataloader_iterator")
    def test_batch_fetcher_with_real_iterator(self, mock_iterator):
        """Test BatchFetcher integration with dataloader iterator"""
        mock_iterator.side_effect = [{"batch": "data1", "source": "backend1"}, {"batch": "data2", "source": "backend2"}]

        fetcher = BatchFetcher(step=100, max_size=5, datasets=self.backends)

        # Run one fetch cycle
        fetcher.keep_running = False
        fetcher.fetch_responses()

        # Verify iterator was called with correct parameters
        mock_iterator.assert_called_once_with(100, self.backends)

        # Verify data was queued
        self.assertEqual(fetcher.queue.qsize(), 1)

        # Get and verify the queued data
        result = fetcher.next_response(step=101)
        self.assertEqual(result, {"batch": "data1", "source": "backend1"})

    def test_weight_based_backend_selection_distribution(self):
        """Test that backend weights affect selection distribution"""
        # Create backends with different probabilities
        backend_configs = {"backend1": {"probability": 0.8}, "backend2": {"probability": 0.2}}

        # Test weight calculation
        weight1 = get_backend_weight("backend1", backend_configs["backend1"], step=100)
        weight2 = get_backend_weight("backend2", backend_configs["backend2"], step=100)

        self.assertEqual(weight1, 0.8)
        self.assertEqual(weight2, 0.2)

        # The actual selection distribution would be tested at a higher level
        # Here we just verify the weights are calculated correctly

    @patch("time.sleep")
    @patch("simpletuner.helpers.data_backend.runtime.batch_fetcher.random_dataloader_iterator")
    def test_batch_fetcher_continuous_operation(self, mock_iterator, mock_sleep):
        """Test BatchFetcher continuous operation simulation"""
        mock_iterator.side_effect = [{"batch": f"data{i}"} for i in range(10)]

        fetcher = BatchFetcher(step=100, max_size=3, datasets=self.backends)

        # Simulate a few iterations
        iteration_count = 0

        def limited_iterations():
            nonlocal iteration_count
            iteration_count += 1
            return iteration_count <= 3

        type(fetcher).keep_running = property(lambda self: limited_iterations())

        # Start fetching in background
        thread = fetcher.start_fetching()

        # Wait a bit for background fetching
        time.sleep(0.1)

        # Stop fetching
        fetcher.stop_fetching()

        # Verify some data was produced
        self.assertGreater(mock_iterator.call_count, 0)

    def test_error_resilience(self):
        """Test that runtime components handle errors gracefully"""
        # Test backend with failing get_data_loader
        failing_backend = Mock()
        failing_backend.id = "failing_backend"
        failing_backend.get_data_loader.side_effect = Exception("Backend failure")

        backends_with_failure = {"backend1": self.mock_backend1, "failing_backend": failing_backend}

        # Test that random_dataloader_iterator propagates errors appropriately
        with patch("simpletuner.helpers.data_backend.runtime.dataloader_iterator.select_dataloader_index") as mock_select:
            mock_select.return_value = "failing_backend"

            with self.assertRaises(Exception):
                random_dataloader_iterator(step=100, backends=backends_with_failure)

    def test_step_tracking_consistency(self):
        """Test that step tracking is consistent across components"""
        fetcher = BatchFetcher(step=100, max_size=5, datasets=self.backends)

        # Initial step
        self.assertEqual(fetcher.step, 100)

        # Add some data
        fetcher.queue.put({"data": "test"})

        # Get next response with step update
        result = fetcher.next_response(step=150)

        # Verify step was updated
        self.assertEqual(fetcher.step, 150)

        # Get another response
        fetcher.queue.put({"data": "test2"})
        result = fetcher.next_response(step=200)

        # Verify step updated again
        self.assertEqual(fetcher.step, 200)


class TestRuntimePerformance(unittest.TestCase):
    """Performance-related tests for runtime components"""

    def setUp(self):
        """Set up test fixtures"""
        self.backends = {f"backend{i}": Mock() for i in range(10)}
        for i, backend in enumerate(self.backends.values()):
            backend.id = f"backend{i}"
            backend.get_data_loader.return_value = f"dataloader{i}"

    def test_batch_fetcher_queue_performance(self):
        """Test that BatchFetcher queue operations are efficient"""
        fetcher = BatchFetcher(step=100, max_size=1000, datasets=self.backends)

        # Time queue operations
        start_time = time.time()

        # Add many items to queue
        for i in range(100):
            fetcher.queue.put({"batch": f"data{i}"})

        # Get many items from queue
        for i in range(100):
            fetcher.next_response(step=100 + i)

        elapsed_time = time.time() - start_time

        # Queue operations should be fast (less than 1 second for 200 operations)
        self.assertLess(elapsed_time, 1.0)

    def test_dataloader_iterator_selection_performance(self):
        """Test that backend selection is efficient with many backends"""
        # Time multiple selections
        start_time = time.time()

        for i in range(1000):
            select_dataloader_index(step=i, backends=self.backends)

        elapsed_time = time.time() - start_time

        # Selection should be fast (less than 1 second for 1000 selections)
        self.assertLess(elapsed_time, 1.0)

    def test_weight_calculation_performance(self):
        """Test that weight calculation is efficient"""
        backend_config = {"probability": 0.5}

        # Time many weight calculations
        start_time = time.time()

        for i in range(10000):
            get_backend_weight(f"backend{i%10}", backend_config, step=i)

        elapsed_time = time.time() - start_time

        # Weight calculation should be very fast
        self.assertLess(elapsed_time, 0.2)


class TestContextParallelBatchSynchronizer(unittest.TestCase):
    """Test the ContextParallelBatchSynchronizer for context-parallel training."""

    def test_sync_without_cp_returns_batch_unchanged(self):
        """Test that sync returns the batch unchanged when CP is not enabled."""
        from simpletuner.helpers.data_backend.runtime.context_parallel_sync import ContextParallelBatchSynchronizer

        # Mock accelerator without parallelism_config
        mock_accelerator = MagicMock()
        mock_accelerator.parallelism_config = None

        synchronizer = ContextParallelBatchSynchronizer(mock_accelerator)

        batch = {"data": [1, 2, 3], "labels": [0, 1, 0]}
        result = synchronizer.sync(batch)

        self.assertEqual(result, batch)
        self.assertFalse(synchronizer.is_cp_enabled)

    def test_sync_with_cp_disabled(self):
        """Test that sync returns batch unchanged when cp_size <= 1."""
        from simpletuner.helpers.data_backend.runtime.context_parallel_sync import ContextParallelBatchSynchronizer

        mock_parallelism_config = MagicMock()
        mock_parallelism_config.cp_size = 1
        mock_parallelism_config.cp_enabled = False

        mock_accelerator = MagicMock()
        mock_accelerator.parallelism_config = mock_parallelism_config

        synchronizer = ContextParallelBatchSynchronizer(mock_accelerator)

        batch = {"data": [1, 2, 3]}
        result = synchronizer.sync(batch)

        self.assertEqual(result, batch)
        self.assertFalse(synchronizer.is_cp_enabled)

    def test_get_cp_info_no_parallelism_config(self):
        """Test get_cp_info returns defaults when no parallelism config."""
        from simpletuner.helpers.data_backend.runtime.context_parallel_sync import get_cp_info

        mock_accelerator = MagicMock()
        mock_accelerator.parallelism_config = None

        cp_enabled, cp_group, cp_rank, cp_size = get_cp_info(mock_accelerator)

        self.assertFalse(cp_enabled)
        self.assertIsNone(cp_group)
        self.assertEqual(cp_rank, 0)
        self.assertEqual(cp_size, 1)

    def test_get_cp_info_cp_size_none(self):
        """Test get_cp_info returns defaults when cp_size is None."""
        from simpletuner.helpers.data_backend.runtime.context_parallel_sync import get_cp_info

        mock_parallelism_config = MagicMock()
        mock_parallelism_config.cp_size = None

        mock_accelerator = MagicMock()
        mock_accelerator.parallelism_config = mock_parallelism_config

        cp_enabled, cp_group, cp_rank, cp_size = get_cp_info(mock_accelerator)

        self.assertFalse(cp_enabled)
        self.assertIsNone(cp_group)
        self.assertEqual(cp_rank, 0)
        self.assertEqual(cp_size, 1)

    def test_synchronizer_caches_cp_info(self):
        """Test that the synchronizer caches CP info after first call."""
        from simpletuner.helpers.data_backend.runtime.context_parallel_sync import ContextParallelBatchSynchronizer

        mock_accelerator = MagicMock()
        mock_accelerator.parallelism_config = None

        synchronizer = ContextParallelBatchSynchronizer(mock_accelerator)

        # First call initializes
        self.assertFalse(synchronizer._initialized)
        _ = synchronizer.is_cp_enabled
        self.assertTrue(synchronizer._initialized)

        # Subsequent calls use cached info
        _ = synchronizer.cp_rank
        _ = synchronizer.cp_size
        self.assertTrue(synchronizer._initialized)

    def test_synchronizer_properties(self):
        """Test synchronizer property accessors."""
        from simpletuner.helpers.data_backend.runtime.context_parallel_sync import ContextParallelBatchSynchronizer

        mock_accelerator = MagicMock()
        mock_accelerator.parallelism_config = None

        synchronizer = ContextParallelBatchSynchronizer(mock_accelerator)

        self.assertFalse(synchronizer.is_cp_enabled)
        self.assertTrue(synchronizer.is_cp_leader)  # rank 0 is always leader
        self.assertEqual(synchronizer.cp_rank, 0)
        self.assertEqual(synchronizer.cp_size, 1)

    def test_fetch_batch_without_cp(self):
        """Test fetch_batch calls iterator normally when CP is disabled."""
        from simpletuner.helpers.data_backend.runtime.context_parallel_sync import ContextParallelBatchSynchronizer

        mock_accelerator = MagicMock()
        mock_accelerator.parallelism_config = None

        synchronizer = ContextParallelBatchSynchronizer(mock_accelerator)

        mock_iterator = MagicMock(return_value={"data": [1, 2, 3]})
        result = synchronizer.fetch_batch(mock_iterator, 10, "arg1", "arg2")

        mock_iterator.assert_called_once_with(10, "arg1", "arg2")
        self.assertEqual(result, {"data": [1, 2, 3]})

    def test_fetch_batch_cp_leader_calls_iterator(self):
        """Test fetch_batch on CP leader calls the iterator."""
        from simpletuner.helpers.data_backend.runtime.context_parallel_sync import ContextParallelBatchSynchronizer

        mock_parallelism_config = MagicMock()
        mock_parallelism_config.cp_size = 2
        mock_parallelism_config.cp_enabled = True
        mock_parallelism_config.dp_replicate_size = 1
        mock_parallelism_config.dp_shard_size = 1

        mock_mesh = MagicMock()
        mock_mesh.get_group.return_value = MagicMock()
        mock_mesh.get_local_rank.return_value = 0  # CP leader

        mock_accelerator = MagicMock()
        mock_accelerator.parallelism_config = mock_parallelism_config
        mock_accelerator.torch_device_mesh = mock_mesh
        mock_accelerator.num_processes = 2
        mock_accelerator.process_index = 0

        synchronizer = ContextParallelBatchSynchronizer(mock_accelerator)

        mock_iterator = MagicMock(return_value={"data": [1, 2, 3]})

        # Note: sync would normally broadcast, but we can't test that without
        # actual distributed setup. Just verify iterator is called for leader.
        with patch("simpletuner.helpers.data_backend.runtime.context_parallel_sync.dist") as mock_dist:
            mock_dist.broadcast_object_list = MagicMock(side_effect=lambda batch_list, **kwargs: None)
            result = synchronizer.fetch_batch(mock_iterator, 10)
            mock_iterator.assert_called_once_with(10)
            self.assertEqual(result, {"data": [1, 2, 3]})

    def test_fetch_batch_cp_non_leader_skips_iterator(self):
        """Test fetch_batch on non-CP-leader skips the iterator."""
        from simpletuner.helpers.data_backend.runtime.context_parallel_sync import (
            CP_SKIP_SAMPLING_SENTINEL,
            ContextParallelBatchSynchronizer,
        )

        mock_parallelism_config = MagicMock()
        mock_parallelism_config.cp_size = 2
        mock_parallelism_config.cp_enabled = True
        mock_parallelism_config.dp_replicate_size = 1
        mock_parallelism_config.dp_shard_size = 1

        mock_mesh = MagicMock()
        mock_mesh.get_group.return_value = MagicMock()
        mock_mesh.get_local_rank.return_value = 1  # Non-leader

        mock_accelerator = MagicMock()
        mock_accelerator.parallelism_config = mock_parallelism_config
        mock_accelerator.torch_device_mesh = mock_mesh
        mock_accelerator.num_processes = 2
        mock_accelerator.process_index = 1

        synchronizer = ContextParallelBatchSynchronizer(mock_accelerator)

        mock_iterator = MagicMock(return_value={"data": [1, 2, 3]})

        # Verify iterator is NOT called for non-leader
        with patch("simpletuner.helpers.data_backend.runtime.context_parallel_sync.dist") as mock_dist:
            # Simulate broadcast replacing sentinel with real data
            def mock_broadcast(batch_list, **kwargs):
                batch_list[0] = {"broadcasted": True}

            mock_dist.broadcast_object_list = mock_broadcast
            result = synchronizer.fetch_batch(mock_iterator, 10)
            mock_iterator.assert_not_called()
            self.assertEqual(result, {"broadcasted": True})

    def test_standalone_cp_broadcasts_only_within_its_replica_group(self):
        from simpletuner.helpers.data_backend.runtime.context_parallel_sync import ContextParallelBatchSynchronizer

        parallelism_config = MagicMock()
        parallelism_config.cp_size = 2
        parallelism_config.cp_enabled = True
        parallelism_config.dp_replicate_size = 4
        parallelism_config.dp_shard_size = 1

        cp_group = MagicMock()
        mesh = MagicMock()
        mesh.get_group.return_value = cp_group
        mesh.get_local_rank.return_value = 0

        accelerator = MagicMock()
        accelerator.parallelism_config = parallelism_config
        accelerator.torch_device_mesh = mesh
        accelerator.num_processes = 8
        accelerator.process_index = 6

        synchronizer = ContextParallelBatchSynchronizer(accelerator)
        iterator = MagicMock(return_value={"replica": 3})
        with patch("simpletuner.helpers.data_backend.runtime.context_parallel_sync.dist") as mock_dist:
            result = synchronizer.fetch_batch(iterator, 10)

        self.assertEqual(result, {"replica": 3})
        mock_dist.broadcast_object_list.assert_called_once()
        _, kwargs = mock_dist.broadcast_object_list.call_args
        self.assertEqual(kwargs["src"], 6)
        self.assertIs(kwargs["group"], cp_group)

    def test_fetch_batch_fsdp_shard_rank_skips_iterator(self):
        """FSDP shard ranks are model-parallel ranks, not independent samplers."""
        from simpletuner.helpers.data_backend.runtime.context_parallel_sync import ContextParallelBatchSynchronizer

        mock_parallelism_config = MagicMock()
        mock_parallelism_config.cp_size = 2
        mock_parallelism_config.cp_enabled = True
        mock_parallelism_config.dp_replicate_size = 1
        mock_parallelism_config.dp_shard_size = 4

        mock_mesh = MagicMock()
        mock_mesh.get_group.return_value = MagicMock()
        mock_mesh.get_local_rank.return_value = 0

        mock_accelerator = MagicMock()
        mock_accelerator.parallelism_config = mock_parallelism_config
        mock_accelerator.torch_device_mesh = mock_mesh
        mock_accelerator.num_processes = 8
        mock_accelerator.process_index = 2

        synchronizer = ContextParallelBatchSynchronizer(mock_accelerator)
        mock_iterator = MagicMock(return_value={"data": [1, 2, 3]})

        with patch("simpletuner.helpers.data_backend.runtime.context_parallel_sync.dist") as mock_dist:

            def mock_broadcast(batch_list, **kwargs):
                self.assertEqual(kwargs["src"], 0)
                batch_list[0] = {"broadcasted": True}

            mock_dist.broadcast_object_list = mock_broadcast
            result = synchronizer.fetch_batch(mock_iterator, 10)

        mock_iterator.assert_not_called()
        self.assertEqual(result, {"broadcasted": True})

    def test_synchronized_rng_matches_within_data_replica(self):
        from simpletuner.helpers.data_backend.runtime.context_parallel_sync import ContextParallelBatchSynchronizer

        def accelerator_for_rank(rank):
            parallelism_config = MagicMock()
            parallelism_config.cp_size = 2
            parallelism_config.cp_enabled = True
            parallelism_config.dp_replicate_size = 2
            parallelism_config.dp_shard_size = 1
            mesh = MagicMock()
            mesh.get_group.return_value = MagicMock()
            mesh.get_local_rank.return_value = rank % 2
            accelerator = MagicMock()
            accelerator.parallelism_config = parallelism_config
            accelerator.torch_device_mesh = mesh
            accelerator.num_processes = 4
            accelerator.process_index = rank
            accelerator.device = torch.device("cpu")
            return accelerator

        draws = []
        for rank in (0, 1):
            synchronizer = ContextParallelBatchSynchronizer(accelerator_for_rank(rank))
            with synchronizer.synchronized_rng(base_seed=42, step=7):
                draws.append((torch.rand(4), random.random()))

        self.assertTrue(torch.equal(draws[0][0], draws[1][0]))
        self.assertEqual(draws[0][1], draws[1][1])

    def test_synchronized_rng_accepts_missing_base_seed(self):
        from simpletuner.helpers.data_backend.runtime.context_parallel_sync import ContextParallelBatchSynchronizer

        parallelism_config = MagicMock(cp_size=2, cp_enabled=True, dp_replicate_size=1, dp_shard_size=1)
        mesh = MagicMock()
        mesh.get_group.return_value = MagicMock()
        mesh.get_local_rank.return_value = 0
        accelerator = MagicMock(
            parallelism_config=parallelism_config,
            torch_device_mesh=mesh,
            num_processes=2,
            process_index=0,
            device=torch.device("cpu"),
        )

        synchronizer = ContextParallelBatchSynchronizer(accelerator)

        with synchronizer.synchronized_rng(base_seed=None, step=7):
            self.assertIsInstance(torch.rand(1), torch.Tensor)

    def test_synchronized_rng_differs_between_data_replicas(self):
        from simpletuner.helpers.data_backend.runtime.context_parallel_sync import ContextParallelBatchSynchronizer

        def accelerator_for_rank(rank):
            parallelism_config = MagicMock()
            parallelism_config.cp_size = 2
            parallelism_config.cp_enabled = True
            parallelism_config.dp_replicate_size = 2
            parallelism_config.dp_shard_size = 1
            mesh = MagicMock()
            mesh.get_group.return_value = MagicMock()
            mesh.get_local_rank.return_value = rank % 2
            accelerator = MagicMock()
            accelerator.parallelism_config = parallelism_config
            accelerator.torch_device_mesh = mesh
            accelerator.num_processes = 4
            accelerator.process_index = rank
            accelerator.device = torch.device("cpu")
            return accelerator

        draws = []
        for rank in (0, 2):
            synchronizer = ContextParallelBatchSynchronizer(accelerator_for_rank(rank))
            with synchronizer.synchronized_rng(base_seed=42, step=7):
                draws.append(torch.rand(4))

        self.assertFalse(torch.equal(draws[0], draws[1]))


class TestContextParallelDataParallelInfo(unittest.TestCase):
    """Test CP-aware DP sharding uses data-parallel ranks from the accelerator."""

    def test_get_cp_aware_dp_info_uses_dp_ranks(self):
        """Ensure dp_rank derives from DP dims, not global rank ordering."""
        from simpletuner.helpers.metadata.backends.base import get_cp_aware_dp_info

        mock_parallelism_config = MagicMock()
        mock_parallelism_config.cp_size = 2
        mock_parallelism_config.cp_enabled = True
        mock_parallelism_config.dp_replicate_size = 2
        mock_parallelism_config.dp_shard_size = 2

        mock_mesh = MagicMock()
        mock_mesh.get_group.return_value = MagicMock()
        mock_mesh.get_local_rank.return_value = 0

        mock_accelerator = MagicMock()
        mock_accelerator.parallelism_config = mock_parallelism_config
        mock_accelerator.torch_device_mesh = mock_mesh
        mock_accelerator.num_processes = 8
        mock_accelerator.process_index = 6
        mock_accelerator.data_parallel_rank = 1
        mock_accelerator.data_parallel_shard_rank = 0

        effective_dp_size, dp_rank, cp_size = get_cp_aware_dp_info(mock_accelerator)

        self.assertEqual(effective_dp_size, 2)
        self.assertEqual(dp_rank, 1)
        self.assertEqual(cp_size, 2)

    def test_get_cp_aware_dp_info_disables_without_mesh(self):
        """CP sharding stays disabled when mesh is missing."""
        from simpletuner.helpers.metadata.backends.base import get_cp_aware_dp_info

        mock_parallelism_config = MagicMock()
        mock_parallelism_config.cp_size = 2
        mock_parallelism_config.cp_enabled = True

        mock_accelerator = MagicMock()
        mock_accelerator.parallelism_config = mock_parallelism_config
        mock_accelerator.torch_device_mesh = None
        mock_accelerator.num_processes = 8
        mock_accelerator.process_index = 3

        effective_dp_size, dp_rank, cp_size = get_cp_aware_dp_info(mock_accelerator)

        self.assertEqual(effective_dp_size, 8)
        self.assertEqual(dp_rank, 3)
        self.assertEqual(cp_size, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
