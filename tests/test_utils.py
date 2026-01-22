"""
Tests for sweflow_bench.utils module
"""
import pytest
import json
import tempfile
import os
from pathlib import Path
from unittest.mock import patch

from sweflow_bench.models import Prediction, SWEFlowInstance, SWEFlowTestInstance
from sweflow_bench.utils import (
    load_instances,
    load_predictions,
    load_test_instances,
)


class TestLoadPredictions:
    """Test loading predictions"""

    def test_load_predictions_from_jsonl(self):
        """Test loading predictions from JSONL file"""
        predictions_data = [{"instance_id": "test-001", "model_patch": "diff --git a/a.py b/a.py\n+fix1", "model_name_or_path": "gpt-4"}, {"instance_id": "test-002", "model_patch": "diff --git a/b.py b/b.py\n+fix2", "model_name_or_path": "gpt-4"}]

        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            for pred in predictions_data:
                f.write(json.dumps(pred) + '\n')
            temp_file = f.name

        try:
            result = load_predictions(temp_file)

            assert len(result) == 2
            assert "test-001" in result
            assert "test-002" in result
            assert isinstance(result["test-001"], Prediction)
            assert result["test-001"].model_patch.startswith("diff")
            assert result["test-002"].model_name_or_path == "gpt-4"
        finally:
            Path(temp_file).unlink()

    def test_load_predictions_invalid_format(self):
        """Test loading predictions from invalid format"""
        with pytest.raises(ValueError) as exc_info:
            load_predictions("predictions.txt")

        assert "Invalid predictions path" in str(exc_info.value)
        assert "Only .jsonl files are supported" in str(exc_info.value)

    def test_load_predictions_with_empty_patch(self):
        """Test loading predictions with missing patch field"""
        predictions_data = [{"instance_id": "test-003", "model_name_or_path": "claude"}]

        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            for pred in predictions_data:
                f.write(json.dumps(pred) + '\n')
            temp_file = f.name

        try:
            result = load_predictions(temp_file)

            assert len(result) == 1
            # When field is missing, default value None is used without validator
            assert result["test-003"].model_patch is None
        finally:
            Path(temp_file).unlink()


class TestLoadTestInstances:
    """Test loading test instances"""

    @patch('sweflow_bench.utils.load_instances')
    @patch('sweflow_bench.utils.load_predictions')
    def test_load_test_instances_with_predictions(self, mock_load_preds, mock_load_insts):
        """Test loading test instances with predictions"""
        mock_instance = SWEFlowInstance(instance_id="test-001",
                                        repo="test/repo",
                                        problem_statement="Fix bug",
                                        base_commit="abc123",
                                        reference_commit="def456",
                                        patch="gold-patch",
                                        docker_image="test:latest",
                                        FAIL_TO_PASS=["test_a"],
                                        PASS_TO_PASS=["test_b"])
        mock_load_insts.return_value = [mock_instance]

        mock_prediction = Prediction(instance_id="test-001", model_patch="predicted-patch", model_name_or_path="gpt-4")
        mock_load_preds.return_value = {"test-001": mock_prediction}

        result = load_test_instances("dataset", "train", "predictions.jsonl")

        assert len(result) == 1
        assert isinstance(result[0], SWEFlowTestInstance)
        assert result[0].instance_id == "test-001"
        assert result[0].model_patch == "predicted-patch"
        assert result[0].model_name_or_path == "gpt-4"

    @patch('sweflow_bench.utils.load_instances')
    def test_load_test_instances_with_gold(self, mock_load_insts):
        """Test loading test instances with gold standard"""
        mock_instance = SWEFlowInstance(instance_id="test-001",
                                        repo="test/repo",
                                        problem_statement="Fix bug",
                                        base_commit="abc123",
                                        reference_commit="def456",
                                        patch="gold-patch",
                                        docker_image="test:latest",
                                        FAIL_TO_PASS=["test_a"],
                                        PASS_TO_PASS=["test_b"])
        mock_load_insts.return_value = [mock_instance]

        result = load_test_instances("dataset", "train", "gold")

        assert len(result) == 1
        assert result[0].model_patch == "gold-patch"
        assert result[0].model_name_or_path == "gold"

    @patch('sweflow_bench.utils.load_instances')
    @patch('sweflow_bench.utils.load_predictions')
    def test_load_test_instances_missing_prediction(self, mock_load_preds, mock_load_insts):
        """Test falling back to gold when prediction is missing"""
        mock_instance = SWEFlowInstance(instance_id="test-001",
                                        repo="test/repo",
                                        problem_statement="Fix bug",
                                        base_commit="abc123",
                                        reference_commit="def456",
                                        patch="gold-patch",
                                        docker_image="test:latest",
                                        FAIL_TO_PASS=["test_a"],
                                        PASS_TO_PASS=["test_b"])
        mock_load_insts.return_value = [mock_instance]
        mock_load_preds.return_value = {}  # No predictions

        result = load_test_instances("dataset", "train", "predictions.jsonl")

        assert len(result) == 1
        assert result[0].model_patch == "gold-patch"
        assert result[0].model_name_or_path == "gold"

    @patch('sweflow_bench.utils.load_instances')
    @patch('sweflow_bench.utils.load_predictions')
    def test_load_test_instances_with_filter(self, mock_load_preds, mock_load_insts):
        """Test loading test instances with instance ID filter"""
        mock_instance = SWEFlowInstance(instance_id="test-001",
                                        repo="test/repo",
                                        problem_statement="Fix bug",
                                        base_commit="abc123",
                                        reference_commit="def456",
                                        patch="gold-patch",
                                        docker_image="test:latest",
                                        FAIL_TO_PASS=["test_a"],
                                        PASS_TO_PASS=["test_b"])
        mock_load_insts.return_value = [mock_instance]

        mock_prediction = Prediction(instance_id="test-001", model_patch="predicted-patch", model_name_or_path="gpt-4")
        mock_load_preds.return_value = {"test-001": mock_prediction}

        result = load_test_instances("dataset", "train", "predictions.jsonl", instance_ids=["test-001"])

        assert len(result) == 1
        assert result[0].instance_id == "test-001"
        mock_load_insts.assert_called_once_with("dataset", "train", ["test-001"])

    @patch('sweflow_bench.utils.load_instances')
    @patch('sweflow_bench.utils.load_predictions')
    def test_load_test_instances_multiple(self, mock_load_preds, mock_load_insts):
        """Test loading multiple test instances"""
        mock_instances = [
            SWEFlowInstance(instance_id=f"test-{i:03d}",
                            repo="test/repo",
                            problem_statement=f"Fix bug {i}",
                            base_commit="abc123",
                            reference_commit="def456",
                            patch=f"gold-patch-{i}",
                            docker_image="test:latest",
                            FAIL_TO_PASS=[f"test_a_{i}"],
                            PASS_TO_PASS=[f"test_b_{i}"]) for i in range(1, 4)
        ]
        mock_load_insts.return_value = mock_instances

        mock_predictions = {f"test-{i:03d}": Prediction(instance_id=f"test-{i:03d}", model_patch=f"predicted-patch-{i}", model_name_or_path="gpt-4") for i in range(1, 4)}
        mock_load_preds.return_value = mock_predictions

        result = load_test_instances("dataset", "train", "predictions.jsonl")

        assert len(result) == 3
        for i, test_inst in enumerate(result, 1):
            assert test_inst.instance_id == f"test-{i:03d}"
            assert test_inst.model_patch == f"predicted-patch-{i}"


class TestLoadInstances:
    """Test loading instances"""

    @patch.dict(os.environ, {}, clear=True)
    @patch('sweflow_bench.utils.load_instances_from_hf')
    def test_load_instances_from_hf(self, mock_load_hf):
        """Test loading instances from HuggingFace"""
        mock_instances = [SWEFlowInstance(instance_id="test-001", repo="test/repo", problem_statement="Fix bug", base_commit="abc123", reference_commit="def456", patch="patch", docker_image="test:latest", FAIL_TO_PASS=["test_a"], PASS_TO_PASS=["test_b"])]
        mock_load_hf.return_value = mock_instances

        result = load_instances("dataset", "train")

        assert len(result) == 1
        assert result[0].instance_id == "test-001"
        mock_load_hf.assert_called_once_with("dataset", "train", None)

    @patch.dict(os.environ, {}, clear=True)
    @patch('sweflow_bench.utils.load_instances_from_hf')
    def test_load_instances_with_filter(self, mock_load_hf):
        """Test loading instances with instance ID filter"""
        mock_instances = [SWEFlowInstance(instance_id="test-001", repo="test/repo", problem_statement="Fix bug", base_commit="abc123", reference_commit="def456", patch="patch", docker_image="test:latest", FAIL_TO_PASS=["test_a"], PASS_TO_PASS=["test_b"])]
        mock_load_hf.return_value = mock_instances

        result = load_instances("dataset", "train", instance_ids=["test-001"])

        assert len(result) == 1
        mock_load_hf.assert_called_once_with("dataset", "train", ["test-001"])
