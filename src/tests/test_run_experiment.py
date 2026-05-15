"""
Integration tests for run_experiment() and load_experiment().

Uses a mock train_fn that returns deterministic fake TrainingResults instantly.
No PennyLane or PyTorch quantum circuits are executed. Fake dataset files are
written to a temp directory for each test.

Run from project root:
    python src/tests/test_run_experiment.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from data_types import AnsatzType, ReuploadingType, Graph, Dataset
from training import TrainingConfig, TrainingResult
from exp_utils import (
    ExperimentConfig,
    ExperimentSummary,
    TestRunConfig,
    TrainingRunConfig,
    run_experiment,
    load_experiment,
)
from exp_utils import load_partial_experiment


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _training_config(n_layers: int = 3, seed: int = 0) -> TrainingConfig:
    return TrainingConfig(
        n_qubits=4, n_layers=n_layers,
        ansatz=AnsatzType.TWO_AXIS,
        reuploading=ReuploadingType.VARIED,
        n_epochs=5, learning_rate=0.05, seed=seed,
    )


def _graph_dict(connected: bool) -> dict:
    # Minimal 4-node graph: edges (0,1),(1,2),(2,3) = path = connected
    edges = [[0, 1], [1, 2], [2, 3]] if connected else []
    return {"n_nodes": 4, "edges": edges, "label": -1 if connected else 1}


def _write_fake_dataset(base: Path, name: str, n_train: int = 6, n_test: int = 4) -> None:
    """Write minimal train.json, test.json, spec.json to base/name/."""
    dataset_dir = base / name
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # Balanced split: half connected, half disconnected.
    train_graphs = [_graph_dict(i % 2 == 0) for i in range(n_train)]
    test_graphs  = [_graph_dict(i % 2 == 0) for i in range(n_test)]

    (dataset_dir / "train.json").write_text(json.dumps(train_graphs))
    (dataset_dir / "test.json").write_text(json.dumps(test_graphs))
    spec = {
        "name": name, "n_nodes": 4, "n_train": n_train, "n_test": n_test,
        "generator": "erdos_renyi", "generator_params": {"p": 0.5}, "seed": 0,
    }
    (dataset_dir / "spec.json").write_text(json.dumps(spec))


def _mock_train_fn(
    config: TrainingConfig,
    train_data: Dataset,
    test_data,
    show_progress: bool,
) -> TrainingResult:
    """Returns a deterministic fake TrainingResult with no quantum computation."""
    n = config.n_epochs
    return TrainingResult(
        config=config,
        final_params={
            "theta": np.ones((config.n_layers, config.ansatz.thetas_per_layer())),
            "gamma": np.ones(config.n_layers),
            "a": np.array(1.0),
            "b": np.array(0.0),
        },
        loss_history=np.linspace(1.0, 0.1, n),
        train_accuracy_history=np.linspace(0.5, 1.0, n),
        test_accuracy_history=np.zeros(n),
    )


def _failing_train_fn(config, train_data, test_data, show_progress):
    raise RuntimeError("deliberate failure for testing")


def _mock_train_fn_fail_on_seed_99(config, train_data, test_data, show_progress, epoch_callback=None):
    """Module-level (picklable) version of a selective-failure mock.
    Used by parallel tests that cannot pass closures to ProcessPoolExecutor."""
    if config.seed == 99:
        raise RuntimeError("deliberate failure: seed 99")
    return _mock_train_fn(config, train_data, test_data, show_progress)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestHappyPathSingleRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.datasets_dir = Path(self.tmp) / "datasets"
        self.results_dir  = Path(self.tmp) / "results"
        _write_fake_dataset(self.datasets_dir, "n4_dense")

    def test_output_directory_created(self):
        config = ExperimentConfig(
            name="single_run", description="test",
            train_runs=[TrainingRunConfig("L3_s0", _training_config(), "n4_dense")],
            test_runs=[TestRunConfig("L3_s0", "L3_s0", "n4_dense")],
        )
        summary = run_experiment(config, self.datasets_dir, self.results_dir,
                                 train_fn=_mock_train_fn, verbose=False, show_progress=False)
        exp_dir = self.results_dir / summary.experiment_id
        self.assertTrue(exp_dir.exists())

    def test_all_files_written(self):
        config = ExperimentConfig(
            name="single_run", description="test",
            train_runs=[TrainingRunConfig("L3_s0", _training_config(), "n4_dense")],
            test_runs=[TestRunConfig("L3_s0", "L3_s0", "n4_dense")],
        )
        summary = run_experiment(config, self.datasets_dir, self.results_dir,
                                 train_fn=_mock_train_fn, verbose=False, show_progress=False)
        exp_dir = self.results_dir / summary.experiment_id
        self.assertTrue((exp_dir / "experiment_config.json").exists())
        self.assertTrue((exp_dir / "experiment_summary.json").exists())
        self.assertTrue((exp_dir / "train_L3_s0.json").exists())
        self.assertTrue((exp_dir / "test_L3_s0.json").exists())

    def test_summary_counts(self):
        config = ExperimentConfig(
            name="single_run", description="test",
            train_runs=[TrainingRunConfig("L3_s0", _training_config(), "n4_dense")],
            test_runs=[TestRunConfig("L3_s0", "L3_s0", "n4_dense")],
        )
        summary = run_experiment(config, self.datasets_dir, self.results_dir,
                                 train_fn=_mock_train_fn, verbose=False, show_progress=False)
        self.assertEqual(summary.n_train_runs, 1)
        self.assertEqual(summary.n_test_runs, 1)
        self.assertEqual(summary.n_train_errors, 0)
        self.assertEqual(summary.n_test_errors, 0)
        self.assertEqual(summary.failed_train_run_ids, [])
        self.assertEqual(summary.failed_test_run_ids, [])

    def test_load_experiment_round_trips_config(self):
        config = ExperimentConfig(
            name="single_run", description="roundtrip check",
            train_runs=[TrainingRunConfig("L3_s0", _training_config(), "n4_dense")],
            test_runs=[TestRunConfig("L3_s0", "L3_s0", "n4_dense")],
        )
        summary = run_experiment(config, self.datasets_dir, self.results_dir,
                                 train_fn=_mock_train_fn, verbose=False, show_progress=False)
        exp_dir = self.results_dir / summary.experiment_id

        loaded_config, loaded_summary, train_results, test_results = load_experiment(exp_dir)

        self.assertEqual(loaded_config.name, config.name)
        self.assertEqual(loaded_config.description, config.description)
        self.assertEqual(len(train_results), 1)
        self.assertEqual(len(test_results), 1)
        self.assertEqual(train_results[0].run_id, "L3_s0")
        self.assertIsNone(train_results[0].error)
        self.assertEqual(test_results[0].run_id, "L3_s0")
        self.assertIsNone(test_results[0].error)


class TestHappyPathMultiRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.datasets_dir = Path(self.tmp) / "datasets"
        self.results_dir  = Path(self.tmp) / "results"
        _write_fake_dataset(self.datasets_dir, "n4_dense")
        _write_fake_dataset(self.datasets_dir, "n4_sparse")

    def test_two_train_two_test(self):
        config = ExperimentConfig(
            name="multi", description="two runs",
            train_runs=[
                TrainingRunConfig("L2_s0", _training_config(n_layers=2), "n4_dense"),
                TrainingRunConfig("L3_s0", _training_config(n_layers=3), "n4_dense"),
            ],
            test_runs=[
                TestRunConfig("L2_s0", "L2_s0", "n4_dense"),
                TestRunConfig("L3_s0", "L3_s0", "n4_dense"),
            ],
        )
        summary = run_experiment(config, self.datasets_dir, self.results_dir,
                                 train_fn=_mock_train_fn, verbose=False, show_progress=False)
        exp_dir = self.results_dir / summary.experiment_id

        self.assertEqual(summary.n_train_runs, 2)
        self.assertEqual(summary.n_test_runs, 2)
        self.assertEqual(summary.n_train_errors, 0)

        _, _, train_results, test_results = load_experiment(exp_dir)
        self.assertEqual([r.run_id for r in train_results], ["L2_s0", "L3_s0"])
        self.assertEqual([r.run_id for r in test_results], ["L2_s0", "L3_s0"])

    def test_one_model_two_test_sets(self):
        config = ExperimentConfig(
            name="shared_model", description="one model tested on two datasets",
            train_runs=[TrainingRunConfig("L3_s0", _training_config(), "n4_dense")],
            test_runs=[
                TestRunConfig("dense", "L3_s0", "n4_dense"),
                TestRunConfig("sparse", "L3_s0", "n4_sparse"),
            ],
        )
        summary = run_experiment(config, self.datasets_dir, self.results_dir,
                                 train_fn=_mock_train_fn, verbose=False, show_progress=False)
        exp_dir = self.results_dir / summary.experiment_id

        self.assertEqual(summary.n_train_errors, 0)
        self.assertEqual(summary.n_test_errors, 0)

        _, _, _, test_results = load_experiment(exp_dir)
        self.assertEqual(len(test_results), 2)
        self.assertIsNone(test_results[0].error)
        self.assertIsNone(test_results[1].error)


class TestTrainingRunFailure(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.datasets_dir = Path(self.tmp) / "datasets"
        self.results_dir  = Path(self.tmp) / "results"
        _write_fake_dataset(self.datasets_dir, "n4_dense")

    def test_train_error_recorded_in_result_file(self):
        config = ExperimentConfig(
            name="fail_test", description="deliberate failure",
            train_runs=[TrainingRunConfig("bad", _training_config(), "n4_dense")],
            test_runs=[TestRunConfig("bad", "bad", "n4_dense")],
        )
        summary = run_experiment(config, self.datasets_dir, self.results_dir,
                                 train_fn=_failing_train_fn, verbose=False, show_progress=False)

        self.assertEqual(summary.n_train_errors, 1)
        self.assertIn("bad", summary.failed_train_run_ids)

    def test_dependent_test_run_also_fails(self):
        config = ExperimentConfig(
            name="fail_cascade", description="test run should fail when training failed",
            train_runs=[TrainingRunConfig("bad", _training_config(), "n4_dense")],
            test_runs=[TestRunConfig("bad", "bad", "n4_dense")],
        )
        summary = run_experiment(config, self.datasets_dir, self.results_dir,
                                 train_fn=_failing_train_fn, verbose=False, show_progress=False)

        self.assertEqual(summary.n_test_errors, 1)
        self.assertIn("bad", summary.failed_test_run_ids)

        exp_dir = self.results_dir / summary.experiment_id
        _, _, train_results, test_results = load_experiment(exp_dir)
        self.assertIsNotNone(train_results[0].error)
        self.assertIsNotNone(test_results[0].error)

    def test_one_failure_does_not_abort_other_runs(self):
        config = ExperimentConfig(
            name="partial_fail", description="one bad, one good",
            train_runs=[
                TrainingRunConfig("bad",  _training_config(), "n4_dense"),
                TrainingRunConfig("good", _training_config(), "n4_dense"),
            ],
            test_runs=[
                TestRunConfig("bad",  "bad",  "n4_dense"),
                TestRunConfig("good", "good", "n4_dense"),
            ],
        )
        # First run fails, second succeeds.
        call_count = [0]
        def mixed_train_fn(config, train_data, test_data, show_progress):
            call_count[0] += 1
            if call_count[0] == 1:
                raise RuntimeError("first run fails")
            return _mock_train_fn(config, train_data, test_data, show_progress)

        summary = run_experiment(config, self.datasets_dir, self.results_dir,
                                 train_fn=mixed_train_fn, verbose=False, show_progress=False)

        self.assertEqual(summary.n_train_errors, 1)
        self.assertEqual(summary.n_test_errors, 1)
        self.assertIn("bad", summary.failed_train_run_ids)
        self.assertNotIn("good", summary.failed_train_run_ids)

        exp_dir = self.results_dir / summary.experiment_id
        _, _, train_results, test_results = load_experiment(exp_dir)
        self.assertIsNotNone(train_results[0].error)   # "bad" failed
        self.assertIsNone(train_results[1].error)      # "good" succeeded
        self.assertIsNotNone(test_results[0].error)    # cascaded from "bad"
        self.assertIsNone(test_results[1].error)       # "good" test passed


class TestValidation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.datasets_dir = Path(self.tmp) / "datasets"
        self.results_dir  = Path(self.tmp) / "results"
        _write_fake_dataset(self.datasets_dir, "n4_dense")

    def test_duplicate_train_run_id_raises(self):
        config = ExperimentConfig(
            name="dup", description="",
            train_runs=[
                TrainingRunConfig("same_id", _training_config(), "n4_dense"),
                TrainingRunConfig("same_id", _training_config(), "n4_dense"),
            ],
            test_runs=[],
        )
        with self.assertRaises(AssertionError):
            run_experiment(config, self.datasets_dir, self.results_dir,
                           train_fn=_mock_train_fn, verbose=False, show_progress=False)

    def test_unknown_train_run_id_in_test_raises(self):
        config = ExperimentConfig(
            name="bad_ref", description="",
            train_runs=[TrainingRunConfig("L3_s0", _training_config(), "n4_dense")],
            test_runs=[TestRunConfig("test_bad", "nonexistent", "n4_dense")],
        )
        with self.assertRaises(AssertionError):
            run_experiment(config, self.datasets_dir, self.results_dir,
                           train_fn=_mock_train_fn, verbose=False, show_progress=False)

    def test_missing_dataset_raises(self):
        config = ExperimentConfig(
            name="missing_ds", description="",
            train_runs=[TrainingRunConfig("L3_s0", _training_config(), "does_not_exist")],
            test_runs=[],
        )
        with self.assertRaises(AssertionError):
            run_experiment(config, self.datasets_dir, self.results_dir,
                           train_fn=_mock_train_fn, verbose=False, show_progress=False)

    def test_no_files_written_before_validation_fails(self):
        config = ExperimentConfig(
            name="dup2", description="",
            train_runs=[
                TrainingRunConfig("x", _training_config(), "n4_dense"),
                TrainingRunConfig("x", _training_config(), "n4_dense"),
            ],
            test_runs=[],
        )
        with self.assertRaises(AssertionError):
            run_experiment(config, self.datasets_dir, self.results_dir,
                           train_fn=_mock_train_fn, verbose=False, show_progress=False)
        # No experiment directory should have been created.
        if self.results_dir.exists():
            self.assertEqual(len(list(self.results_dir.iterdir())), 0)

    def test_max_workers_one_is_sequential(self):
        """max_workers=1 is treated as sequential (no subprocess overhead)."""
        config = ExperimentConfig(
            name="seq_one", description="",
            train_runs=[TrainingRunConfig("L3_s0", _training_config(), "n4_dense")],
            test_runs=[TestRunConfig("L3_s0", "L3_s0", "n4_dense")],
        )
        summary = run_experiment(config, self.datasets_dir, self.results_dir,
                                 train_fn=_mock_train_fn, max_workers=1, verbose=False, show_progress=False)
        self.assertEqual(summary.n_train_errors, 0)
        self.assertEqual(summary.n_test_errors, 0)


class TestTrainingStats(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.datasets_dir = Path(self.tmp) / "datasets"
        self.results_dir  = Path(self.tmp) / "results"
        _write_fake_dataset(self.datasets_dir, "n4_dense")

    def test_stats_always_collected(self):
        config = ExperimentConfig(
            name="with_stats", description="",
            train_runs=[TrainingRunConfig("L3_s0", _training_config(), "n4_dense")],
            test_runs=[],
        )
        summary = run_experiment(config, self.datasets_dir, self.results_dir,
                                 train_fn=_mock_train_fn, verbose=False, show_progress=False)
        _, _, train_results, _ = load_experiment(self.results_dir / summary.experiment_id)
        self.assertEqual(len(train_results[0].loss_history), 5)          # n_epochs=5
        self.assertEqual(len(train_results[0].train_accuracy_history), 5)


class TestParallelExecution(unittest.TestCase):
    """Verify that max_workers > 1 produces the same results as sequential execution."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.datasets_dir = Path(self.tmp) / "datasets"
        self.results_dir  = Path(self.tmp) / "results"
        _write_fake_dataset(self.datasets_dir, "n4_dense")

    def test_parallel_all_files_present(self):
        config = ExperimentConfig(
            name="par_happy", description="",
            train_runs=[
                TrainingRunConfig("L2_s0", _training_config(n_layers=2, seed=0), "n4_dense"),
                TrainingRunConfig("L3_s0", _training_config(n_layers=3, seed=1), "n4_dense"),
                TrainingRunConfig("L4_s0", _training_config(n_layers=4, seed=2), "n4_dense"),
            ],
            test_runs=[
                TestRunConfig("L2_s0", "L2_s0", "n4_dense"),
                TestRunConfig("L3_s0", "L3_s0", "n4_dense"),
                TestRunConfig("L4_s0", "L4_s0", "n4_dense"),
            ],
        )
        summary = run_experiment(config, self.datasets_dir, self.results_dir,
                                 train_fn=_mock_train_fn, max_workers=2, verbose=False, show_progress=False)
        exp_dir = self.results_dir / summary.experiment_id

        self.assertEqual(summary.n_train_runs, 3)
        self.assertEqual(summary.n_test_runs, 3)
        self.assertEqual(summary.n_train_errors, 0)
        self.assertEqual(summary.n_test_errors, 0)

        self.assertTrue((exp_dir / "experiment_config.json").exists())
        self.assertTrue((exp_dir / "experiment_summary.json").exists())
        for run_id in ["L2_s0", "L3_s0", "L4_s0"]:
            self.assertTrue((exp_dir / f"train_{run_id}.json").exists(), run_id)
            self.assertTrue((exp_dir / f"test_{run_id}.json").exists(), run_id)

        _, _, train_results, test_results = load_experiment(exp_dir)
        self.assertEqual(len(train_results), 3)
        self.assertEqual(len(test_results), 3)
        for tr in train_results:
            self.assertIsNone(tr.error)
        for tr in test_results:
            self.assertIsNone(tr.error)

    def test_parallel_failure_cascades_to_test(self):
        """A training run that fails must cause its dependent test run to fail too."""
        config = ExperimentConfig(
            name="par_fail", description="",
            train_runs=[
                # seed=99 triggers RuntimeError in _mock_train_fn_fail_on_seed_99
                TrainingRunConfig("bad",  _training_config(seed=99), "n4_dense"),
                TrainingRunConfig("good", _training_config(seed=0),  "n4_dense"),
            ],
            test_runs=[
                TestRunConfig("bad",  "bad",  "n4_dense"),
                TestRunConfig("good", "good", "n4_dense"),
            ],
        )
        summary = run_experiment(config, self.datasets_dir, self.results_dir,
                                 train_fn=_mock_train_fn_fail_on_seed_99, max_workers=2,
                                 verbose=False, show_progress=False)

        self.assertEqual(summary.n_train_errors, 1)
        self.assertEqual(summary.n_test_errors, 1)
        self.assertIn("bad",  summary.failed_train_run_ids)
        self.assertNotIn("good", summary.failed_train_run_ids)
        self.assertIn("bad",  summary.failed_test_run_ids)
        self.assertNotIn("good", summary.failed_test_run_ids)

        exp_dir = self.results_dir / summary.experiment_id
        _, _, train_results, test_results = load_experiment(exp_dir)
        bad_train  = next(r for r in train_results  if r.run_id == "bad")
        good_train = next(r for r in train_results  if r.run_id == "good")
        bad_test   = next(r for r in test_results   if r.run_id == "bad")
        good_test  = next(r for r in test_results   if r.run_id == "good")

        self.assertIsNotNone(bad_train.error)
        self.assertIsNone(good_train.error)
        self.assertIsNotNone(bad_test.error)
        self.assertIsNone(good_test.error)

    def test_parallel_matches_sequential_summary(self):
        """Running the same config sequentially and in parallel must yield equal summaries."""
        def make_config(name):
            return ExperimentConfig(
                name=name, description="",
                train_runs=[
                    TrainingRunConfig("L2", _training_config(n_layers=2, seed=0), "n4_dense"),
                    TrainingRunConfig("L3", _training_config(n_layers=3, seed=1), "n4_dense"),
                ],
                test_runs=[
                    TestRunConfig("L2", "L2", "n4_dense"),
                    TestRunConfig("L3", "L3", "n4_dense"),
                ],
            )

        seq_summary = run_experiment(make_config("seq"), self.datasets_dir, self.results_dir,
                                     train_fn=_mock_train_fn, max_workers=None,
                                     verbose=False, show_progress=False)
        par_summary = run_experiment(make_config("par"), self.datasets_dir, self.results_dir,
                                     train_fn=_mock_train_fn, max_workers=2,
                                     verbose=False, show_progress=False)

        self.assertEqual(seq_summary.n_train_runs,   par_summary.n_train_runs)
        self.assertEqual(seq_summary.n_test_runs,    par_summary.n_test_runs)
        self.assertEqual(seq_summary.n_train_errors, par_summary.n_train_errors)
        self.assertEqual(seq_summary.n_test_errors,  par_summary.n_test_errors)


class TestResumeRun(unittest.TestCase):
    """Resume contract: appending new runs must not disturb completed ones."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.datasets_dir = Path(self.tmp) / "datasets"
        self.results_dir  = Path(self.tmp) / "results"
        _write_fake_dataset(self.datasets_dir, "n4_dense")

    def _initial_run(self):
        """Single-run baseline: train_run 'A' + test_run 'tA'."""
        config = ExperimentConfig(
            name="resume_test", description="baseline",
            train_runs=[TrainingRunConfig("A", _training_config(seed=0), "n4_dense")],
            test_runs=[TestRunConfig("tA", "A", "n4_dense")],
        )
        return run_experiment(
            config, self.datasets_dir, self.results_dir,
            train_fn=_mock_train_fn, verbose=False, show_progress=False,
        )

    def test_merged_config_has_union_of_run_ids(self):
        """experiment_config.json on disk lists both prior and new runs in declaration order."""
        s1 = self._initial_run()
        exp_dir = self.results_dir / s1.experiment_id

        # Resume with the prior run plus a new one in each phase.
        cfg2 = ExperimentConfig(
            name="resume_test", description="add B",
            train_runs=[
                TrainingRunConfig("A", _training_config(seed=0), "n4_dense"),  # already done
                TrainingRunConfig("B", _training_config(seed=1), "n4_dense"),  # new
            ],
            test_runs=[
                TestRunConfig("tA", "A", "n4_dense"),  # already done
                TestRunConfig("tB", "B", "n4_dense"),  # new
            ],
        )
        run_experiment(
            cfg2, self.datasets_dir, self.results_dir,
            train_fn=_mock_train_fn, verbose=False, show_progress=False,
            resume_run=s1.experiment_id,
        )

        merged = ExperimentConfig.from_dict(
            json.loads((exp_dir / "experiment_config.json").read_text())
        )
        self.assertEqual([r.run_id for r in merged.train_runs], ["A", "B"])
        self.assertEqual([r.run_id for r in merged.test_runs],  ["tA", "tB"])

    def test_completed_result_files_are_not_overwritten(self):
        """Re-listing an already-completed run in the resume config must leave its result file untouched."""
        s1 = self._initial_run()
        exp_dir = self.results_dir / s1.experiment_id
        train_a = exp_dir / "train_A.json"
        test_ta = exp_dir / "test_tA.json"
        train_a_before = train_a.read_text()
        test_ta_before = test_ta.read_text()

        cfg2 = ExperimentConfig(
            name="resume_test", description="add B",
            train_runs=[
                TrainingRunConfig("A", _training_config(seed=0), "n4_dense"),
                TrainingRunConfig("B", _training_config(seed=1), "n4_dense"),
            ],
            test_runs=[
                TestRunConfig("tA", "A", "n4_dense"),
                TestRunConfig("tB", "B", "n4_dense"),
            ],
        )
        run_experiment(
            cfg2, self.datasets_dir, self.results_dir,
            train_fn=_mock_train_fn, verbose=False, show_progress=False,
            resume_run=s1.experiment_id,
        )

        self.assertEqual(train_a.read_text(), train_a_before)
        self.assertEqual(test_ta.read_text(), test_ta_before)

    def test_new_runs_are_executed_and_recorded(self):
        """Newly-added train/test runs produce their result files; summary reports them as added."""
        s1 = self._initial_run()
        exp_dir = self.results_dir / s1.experiment_id

        cfg2 = ExperimentConfig(
            name="resume_test", description="add B only",
            train_runs=[TrainingRunConfig("B", _training_config(seed=1), "n4_dense")],
            test_runs=[TestRunConfig("tB", "B", "n4_dense")],
        )
        s2 = run_experiment(
            cfg2, self.datasets_dir, self.results_dir,
            train_fn=_mock_train_fn, verbose=False, show_progress=False,
            resume_run=s1.experiment_id,
        )

        # New result files exist
        self.assertTrue((exp_dir / "train_B.json").exists())
        self.assertTrue((exp_dir / "test_tB.json").exists())
        # Summary counts the merged total + what was added in this call
        self.assertEqual(s2.n_train_runs, 2)
        self.assertEqual(s2.n_test_runs,  2)
        self.assertEqual(s2.n_train_runs_added, 1)
        self.assertEqual(s2.n_test_runs_added,  1)

    def test_original_summary_preserved_and_resumed_summary_written(self):
        """experiment_summary.json from the original run survives; a timestamped resume summary is added."""
        s1 = self._initial_run()
        exp_dir = self.results_dir / s1.experiment_id
        original_summary = exp_dir / "experiment_summary.json"
        original_content = original_summary.read_text()

        cfg2 = ExperimentConfig(
            name="resume_test", description="add B",
            train_runs=[TrainingRunConfig("B", _training_config(seed=1), "n4_dense")],
            test_runs=[TestRunConfig("tB", "B", "n4_dense")],
        )
        run_experiment(
            cfg2, self.datasets_dir, self.results_dir,
            train_fn=_mock_train_fn, verbose=False, show_progress=False,
            resume_run=s1.experiment_id,
        )

        self.assertEqual(original_summary.read_text(), original_content)
        resumed = list(exp_dir.glob("experiment_summary_resumed_*.json"))
        self.assertEqual(len(resumed), 1)

    def test_resume_with_identical_config_is_a_noop(self):
        """Resuming with the same config executes nothing and leaves results bit-identical."""
        s1 = self._initial_run()
        exp_dir = self.results_dir / s1.experiment_id
        train_a = exp_dir / "train_A.json"
        test_ta = exp_dir / "test_tA.json"
        before_train = train_a.read_text()
        before_test  = test_ta.read_text()

        same_config = ExperimentConfig(
            name="resume_test", description="same",
            train_runs=[TrainingRunConfig("A", _training_config(seed=0), "n4_dense")],
            test_runs=[TestRunConfig("tA", "A", "n4_dense")],
        )
        s2 = run_experiment(
            same_config, self.datasets_dir, self.results_dir,
            train_fn=_mock_train_fn, verbose=False, show_progress=False,
            resume_run=s1.experiment_id,
        )

        self.assertEqual(s2.n_train_runs_added, 0)
        self.assertEqual(s2.n_test_runs_added,  0)
        self.assertEqual(train_a.read_text(), before_train)
        self.assertEqual(test_ta.read_text(), before_test)

    def test_missing_resume_directory_raises(self):
        """resume_run pointing at a nonexistent directory must fail fast, not silently start over."""
        config = ExperimentConfig(
            name="resume_test", description="bad resume",
            train_runs=[TrainingRunConfig("A", _training_config(seed=0), "n4_dense")],
            test_runs=[TestRunConfig("tA", "A", "n4_dense")],
        )
        with self.assertRaises(AssertionError):
            run_experiment(
                config, self.datasets_dir, self.results_dir,
                train_fn=_mock_train_fn, verbose=False, show_progress=False,
                resume_run="does_not_exist_anywhere",
            )

    def test_resume_dir_without_experiment_config_raises(self):
        """Existing directory but missing experiment_config.json must fail fast."""
        (self.results_dir / "no_config_dir").mkdir(parents=True)
        config = ExperimentConfig(
            name="resume_test", description="empty dir",
            train_runs=[TrainingRunConfig("A", _training_config(seed=0), "n4_dense")],
            test_runs=[TestRunConfig("tA", "A", "n4_dense")],
        )
        with self.assertRaises(AssertionError):
            run_experiment(
                config, self.datasets_dir, self.results_dir,
                train_fn=_mock_train_fn, verbose=False, show_progress=False,
                resume_run="no_config_dir",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
