"""
Serialization round-trip tests for all exp_utils types.

Each test serializes an instance to dict via .to_dict(), passes the result
through a JSON encode/decode cycle (catches anything non-serializable), then
deserializes via .from_dict() and compares field by field.

Run from project root:
    python src/tests/test_exp_serialization.py
"""

import json
import sys
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from data_types import AnsatzType, ReuploadingType
from training import TrainingConfig
from classical import ClassicalTrainingConfig
from exp_utils import (
    ExperimentConfig,
    ExperimentSummary,
    TestRunConfig,
    TestRunResult,
    TrainingRunConfig,
    TrainingRunResult,
    _config_to_dict,
    _dict_to_config,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _training_config() -> TrainingConfig:
    return TrainingConfig(
        n_qubits=4, n_layers=3,
        ansatz=AnsatzType.TWO_AXIS,
        reuploading=ReuploadingType.VARIED,
        n_epochs=10, learning_rate=0.05, seed=42,
    )


def _training_run_config() -> TrainingRunConfig:
    return TrainingRunConfig(
        run_id="L3_s0",
        training_config=_training_config(),
        dataset_name="n4_dense",
    )


def _test_run_config() -> TestRunConfig:
    return TestRunConfig(
        run_id="L3_s0",
        train_run_id="L3_s0",
        dataset_name="n4_dense",
    )


def _experiment_config() -> ExperimentConfig:
    return ExperimentConfig(
        name="sweep",
        description="depth sweep test",
        train_runs=[_training_run_config()],
        test_runs=[_test_run_config()],
    )


def _training_run_result_success() -> TrainingRunResult:
    return TrainingRunResult(
        run_id="L3_s0",
        experiment_id="sweep_20260512_120000",
        timestamp="2026-05-12T12:00:00",
        duration_seconds=12.3,
        config=_training_run_config(),
        final_params={
            "theta": np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]),
            "a": np.array(1.0),
            "b": np.array(0.0),
            "gamma": np.array([1.0, 1.0, 1.0]),
        },
        loss_history=np.linspace(1.0, 0.1, 10),
        train_accuracy_history=np.linspace(0.5, 0.95, 10),
        error=None,
    )


def _training_run_result_error() -> TrainingRunResult:
    return TrainingRunResult(
        run_id="L3_s0",
        experiment_id="sweep_20260512_120000",
        timestamp="2026-05-12T12:00:00",
        duration_seconds=0.1,
        config=_training_run_config(),
        final_params={},
        loss_history=np.array([]),
        train_accuracy_history=np.array([]),
        error="RuntimeError: circuit exploded",
    )


def _json_cycle(d: dict) -> dict:
    """Serialize to JSON string and back, catching non-serializable values."""
    return json.loads(json.dumps(d))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestTrainingRunConfigRoundTrip(unittest.TestCase):
    def test_round_trip(self):
        original = _training_run_config()
        restored = TrainingRunConfig.from_dict(_json_cycle(original.to_dict()))
        self.assertEqual(original, restored)

    def test_ansatz_and_reuploading_survive_json(self):
        original = _training_run_config()
        restored = TrainingRunConfig.from_dict(_json_cycle(original.to_dict()))
        self.assertEqual(original.training_config.ansatz, restored.training_config.ansatz)
        self.assertEqual(original.training_config.reuploading, restored.training_config.reuploading)


class TestTestRunConfigRoundTrip(unittest.TestCase):
    def test_round_trip(self):
        original = _test_run_config()
        restored = TestRunConfig.from_dict(_json_cycle(original.to_dict()))
        self.assertEqual(original, restored)


class TestExperimentConfigRoundTrip(unittest.TestCase):
    def test_round_trip(self):
        original = _experiment_config()
        restored = ExperimentConfig.from_dict(_json_cycle(original.to_dict()))
        self.assertEqual(original.name, restored.name)
        self.assertEqual(original.description, restored.description)
        self.assertEqual(original.train_runs, restored.train_runs)
        self.assertEqual(original.test_runs, restored.test_runs)

    def test_empty_runs(self):
        original = ExperimentConfig(
            name="empty", description="no runs",
            train_runs=[], test_runs=[],
        )
        restored = ExperimentConfig.from_dict(_json_cycle(original.to_dict()))
        self.assertEqual([], restored.train_runs)
        self.assertEqual([], restored.test_runs)

    def test_multiple_runs(self):
        original = ExperimentConfig(
            name="multi",
            description="two train runs, two test runs",
            train_runs=[
                TrainingRunConfig("L2_s0", _training_config(), "n4_dense"),
                TrainingRunConfig("L3_s0", _training_config(), "n6_sparse"),
            ],
            test_runs=[
                TestRunConfig("t1", "L2_s0", "n4_dense"),
                TestRunConfig("t2", "L3_s0", "n4_dense"),
            ],
        )
        restored = ExperimentConfig.from_dict(_json_cycle(original.to_dict()))
        self.assertEqual(len(restored.train_runs), 2)
        self.assertEqual(restored.train_runs[0].run_id, "L2_s0")
        self.assertEqual(restored.train_runs[1].dataset_name, "n6_sparse")
        self.assertEqual(restored.test_runs[1].train_run_id, "L3_s0")


class TestTrainingRunResultRoundTrip(unittest.TestCase):

    def _assert_equal(self, original: TrainingRunResult, restored: TrainingRunResult) -> None:
        self.assertEqual(original.run_id, restored.run_id)
        self.assertEqual(original.experiment_id, restored.experiment_id)
        self.assertEqual(original.timestamp, restored.timestamp)
        self.assertAlmostEqual(original.duration_seconds, restored.duration_seconds)
        self.assertEqual(original.config, restored.config)
        self.assertEqual(original.error, restored.error)
        self.assertEqual(set(original.final_params.keys()), set(restored.final_params.keys()))
        for k in original.final_params:
            np.testing.assert_array_almost_equal(original.final_params[k], restored.final_params[k])
        np.testing.assert_array_almost_equal(original.loss_history, restored.loss_history)
        np.testing.assert_array_almost_equal(original.train_accuracy_history, restored.train_accuracy_history)

    def test_round_trip_success(self):
        original = _training_run_result_success()
        restored = TrainingRunResult.from_dict(_json_cycle(original.to_dict()))
        self._assert_equal(original, restored)
        self.assertIsNone(restored.error)

    def test_round_trip_error(self):
        original = _training_run_result_error()
        restored = TrainingRunResult.from_dict(_json_cycle(original.to_dict()))
        self._assert_equal(original, restored)
        self.assertEqual(restored.error, "RuntimeError: circuit exploded")
        self.assertEqual(len(restored.final_params), 0)
        self.assertEqual(len(restored.loss_history), 0)

    def test_params_shapes_preserved(self):
        original = _training_run_result_success()
        restored = TrainingRunResult.from_dict(_json_cycle(original.to_dict()))
        self.assertEqual(restored.final_params["theta"].shape, (3, 2))
        self.assertEqual(restored.final_params["gamma"].shape, (3,))
        self.assertEqual(restored.final_params["a"].shape, ())  # scalar


class TestTestRunResultRoundTrip(unittest.TestCase):
    def test_round_trip_success(self):
        original = TestRunResult(
            run_id="L3_s0",
            experiment_id="sweep_20260512_120000",
            timestamp="2026-05-12T12:01:00",
            duration_seconds=0.5,
            config=_test_run_config(),
            n_correct=38,
            n_total=40,
            accuracy=0.95,
            error=None,
        )
        restored = TestRunResult.from_dict(_json_cycle(original.to_dict()))
        self.assertEqual(original.run_id, restored.run_id)
        self.assertEqual(original.experiment_id, restored.experiment_id)
        self.assertEqual(original.config, restored.config)
        self.assertEqual(original.n_correct, restored.n_correct)
        self.assertEqual(original.n_total, restored.n_total)
        self.assertAlmostEqual(original.accuracy, restored.accuracy)
        self.assertIsNone(restored.error)

    def test_round_trip_error(self):
        original = TestRunResult(
            run_id="L3_s0",
            experiment_id="sweep_20260512_120000",
            timestamp="2026-05-12T12:01:00",
            duration_seconds=0.0,
            config=_test_run_config(),
            n_correct=0, n_total=0, accuracy=0.0,
            error="training run failed",
        )
        restored = TestRunResult.from_dict(_json_cycle(original.to_dict()))
        self.assertEqual(restored.error, "training run failed")
        self.assertEqual(restored.n_correct, 0)
        self.assertEqual(restored.n_total, 0)
        self.assertAlmostEqual(restored.accuracy, 0.0)


class TestExperimentSummaryRoundTrip(unittest.TestCase):
    def test_round_trip(self):
        original = ExperimentSummary(
            experiment_id="sweep_20260512_120000",
            experiment_name="sweep",
            scheduled_time="2026-05-12T12:00:00",
            duration_seconds=42.5,
            n_train_runs=3,
            n_test_runs=3,
            n_train_errors=1,
            n_test_errors=1,
            failed_train_run_ids=["L2_s1"],
            failed_test_run_ids=["L2_s1"],
        )
        restored = ExperimentSummary.from_dict(_json_cycle(original.to_dict()))
        self.assertEqual(original.experiment_id, restored.experiment_id)
        self.assertEqual(original.experiment_name, restored.experiment_name)
        self.assertEqual(original.scheduled_time, restored.scheduled_time)
        self.assertAlmostEqual(original.duration_seconds, restored.duration_seconds)
        self.assertEqual(original.n_train_runs, restored.n_train_runs)
        self.assertEqual(original.n_test_runs, restored.n_test_runs)
        self.assertEqual(original.n_train_errors, restored.n_train_errors)
        self.assertEqual(original.n_test_errors, restored.n_test_errors)
        self.assertEqual(original.failed_train_run_ids, restored.failed_train_run_ids)
        self.assertEqual(original.failed_test_run_ids, restored.failed_test_run_ids)

    def test_no_errors(self):
        original = ExperimentSummary(
            experiment_id="clean_20260512_130000",
            experiment_name="clean",
            scheduled_time="2026-05-12T13:00:00",
            duration_seconds=5.0,
            n_train_runs=2, n_test_runs=2,
            n_train_errors=0, n_test_errors=0,
            failed_train_run_ids=[], failed_test_run_ids=[],
        )
        restored = ExperimentSummary.from_dict(_json_cycle(original.to_dict()))
        self.assertEqual(restored.failed_train_run_ids, [])
        self.assertEqual(restored.n_train_errors, 0)


# ---------------------------------------------------------------------------
# Classical backend: config + run config + run result + legacy compatibility
# ---------------------------------------------------------------------------


def _classical_training_config() -> ClassicalTrainingConfig:
    return ClassicalTrainingConfig(n_nodes=4, degree=6, seed=42, ridge=0.1)


def _classical_training_run_config() -> TrainingRunConfig:
    return TrainingRunConfig(
        run_id="poly_k6_s42",
        training_config=_classical_training_config(),
        dataset_name="n4_complete",
    )


def _classical_training_run_result() -> TrainingRunResult:
    return TrainingRunResult(
        run_id="poly_k6_s42",
        experiment_id="rq3_20260520_100000",
        timestamp="2026-05-20T10:00:00",
        duration_seconds=0.4,
        config=_classical_training_run_config(),
        final_params={"w": np.linspace(-1.0, 1.0, 64)},
        loss_history=np.array([1.2e-26]),
        train_accuracy_history=np.array([1.0]),
        error=None,
    )


class TestClassicalConfigSerialization(unittest.TestCase):
    def test_backend_field_present_on_classical_dict(self):
        d = _config_to_dict(_classical_training_config())
        self.assertEqual(d["_backend"], "classical")
        # Field names match dataclass fields plus the discriminator.
        self.assertEqual(
            set(d.keys()), {"_backend", "n_nodes", "degree", "seed", "ridge"}
        )

    def test_backend_field_present_on_quantum_dict(self):
        d = _config_to_dict(_training_config())
        self.assertEqual(d["_backend"], "quantum")

    def test_classical_config_round_trip(self):
        original = _classical_training_config()
        restored = _dict_to_config(_json_cycle(_config_to_dict(original)))
        self.assertIsInstance(restored, ClassicalTrainingConfig)
        self.assertEqual(original, restored)

    def test_quantum_config_round_trip_via_dispatcher(self):
        # _dict_to_config must still route quantum dicts back to TrainingConfig.
        original = _training_config()
        restored = _dict_to_config(_json_cycle(_config_to_dict(original)))
        self.assertIsInstance(restored, TrainingConfig)
        self.assertEqual(original, restored)

    def test_legacy_quantum_dict_without_backend_field_still_loads(self):
        """Existing results/*.json files have no _backend field. They must
        continue to load as quantum TrainingConfig."""
        # Build the dict that older versions of _config_to_dict would emit.
        legacy = asdict(_training_config())
        legacy["ansatz"] = _training_config().ansatz.value
        legacy["reuploading"] = _training_config().reuploading.value
        self.assertNotIn("_backend", legacy)
        restored = _dict_to_config(_json_cycle(legacy))
        self.assertIsInstance(restored, TrainingConfig)
        self.assertEqual(restored, _training_config())

    def test_unknown_backend_tag_raises(self):
        d = _config_to_dict(_classical_training_config())
        d["_backend"] = "tensor_network"  # not a real backend
        with self.assertRaises(AssertionError):
            _dict_to_config(d)


class TestClassicalTrainingRunConfigRoundTrip(unittest.TestCase):
    def test_round_trip(self):
        original = _classical_training_run_config()
        restored = TrainingRunConfig.from_dict(_json_cycle(original.to_dict()))
        self.assertEqual(original, restored)
        self.assertIsInstance(restored.training_config, ClassicalTrainingConfig)


class TestClassicalTrainingRunResultRoundTrip(unittest.TestCase):
    def test_round_trip(self):
        original = _classical_training_run_result()
        restored = TrainingRunResult.from_dict(_json_cycle(original.to_dict()))
        self.assertEqual(original.run_id, restored.run_id)
        self.assertEqual(original.config, restored.config)
        self.assertIsInstance(restored.config.training_config, ClassicalTrainingConfig)
        np.testing.assert_array_almost_equal(
            original.final_params["w"], restored.final_params["w"]
        )
        np.testing.assert_array_almost_equal(
            original.loss_history, restored.loss_history
        )
        self.assertIsNone(restored.error)


class TestMixedExperimentConfigRoundTrip(unittest.TestCase):
    """A single ExperimentConfig can hold both quantum and classical
    TrainingRunConfigs; round-trip must preserve types per-run."""

    def test_mixed_round_trip(self):
        original = ExperimentConfig(
            name="rq3",
            description="quantum and classical in one experiment",
            train_runs=[
                TrainingRunConfig("q_L3", _training_config(), "n4_complete"),
                TrainingRunConfig("c_k6", _classical_training_config(), "n4_complete"),
            ],
            test_runs=[
                TestRunConfig("q_test", "q_L3", "n4_complete"),
                TestRunConfig("c_test", "c_k6", "n4_complete"),
            ],
        )
        restored = ExperimentConfig.from_dict(_json_cycle(original.to_dict()))
        self.assertIsInstance(restored.train_runs[0].training_config, TrainingConfig)
        self.assertIsInstance(
            restored.train_runs[1].training_config, ClassicalTrainingConfig
        )
        self.assertEqual(original.train_runs, restored.train_runs)


if __name__ == "__main__":
    unittest.main(verbosity=2)
