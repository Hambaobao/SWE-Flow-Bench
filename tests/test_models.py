"""
Tests for sweflow_bench.models module
"""

from unittest.mock import patch, MagicMock, mock_open

from sweflow_bench.models import (
    Prediction,
    SWEFlowInstance,
    SWEFlowTestInstance,
    EvaluationResult,
)


class TestPrediction:
    """Test Prediction model"""

    def test_prediction_creation(self):
        """Test creating a prediction object"""
        prediction = Prediction(instance_id="test-001", model_patch="diff --git a/test.py b/test.py\n+print('world')\n", model_name_or_path="gpt-4")
        assert prediction.instance_id == "test-001"
        assert "diff --git" in prediction.model_patch
        assert prediction.model_name_or_path == "gpt-4"

    def test_prediction_empty_patch(self):
        """Test empty patch defaults to empty string"""
        prediction = Prediction(instance_id="test-001", model_name_or_path="gpt-4", model_patch=None)
        assert prediction.model_patch == ""

    def test_prediction_with_empty_string_patch(self):
        """Test explicitly setting empty string patch"""
        prediction = Prediction(instance_id="test-002", model_name_or_path="claude", model_patch="")
        assert prediction.model_patch == ""


class TestSWEFlowInstance:
    """Test SWEFlowInstance model"""

    def test_instance_creation(self):
        """Test creating an instance object"""
        instance = SWEFlowInstance(instance_id="django__django-12345",
                                   repo="django/django",
                                   problem_statement="Fix authentication bug",
                                   base_commit="abc123",
                                   reference_commit="def456",
                                   patch="diff --git a/auth.py b/auth.py\n+fixed",
                                   docker_image="sweflow/django:3.2",
                                   FAIL_TO_PASS=["tests.auth.test_login"],
                                   PASS_TO_PASS=["tests.auth.test_logout"])
        assert instance.instance_id == "django__django-12345"
        assert instance.repo == "django/django"
        assert instance.base_commit == "abc123"
        assert len(instance.FAIL_TO_PASS) == 1
        assert len(instance.PASS_TO_PASS) == 1

    def test_to_test_instance_with_prediction(self):
        """Test converting to test instance with prediction"""
        instance = SWEFlowInstance(instance_id="test-001", repo="test/repo", problem_statement="Fix bug", base_commit="abc123", reference_commit="def456", patch="original-patch", docker_image="test:latest", FAIL_TO_PASS=["test_a"], PASS_TO_PASS=["test_b"])
        prediction = Prediction(instance_id="test-001", model_patch="predicted-patch", model_name_or_path="gpt-4")

        test_instance = instance.to_test_instance(prediction)

        assert isinstance(test_instance, SWEFlowTestInstance)
        assert test_instance.instance_id == "test-001"
        assert test_instance.model_patch == "predicted-patch"
        assert test_instance.model_name_or_path == "gpt-4"

    def test_to_test_instance_with_gold(self):
        """Test converting to test instance with gold standard"""
        instance = SWEFlowInstance(instance_id="test-001", repo="test/repo", problem_statement="Fix bug", base_commit="abc123", reference_commit="def456", patch="gold-patch", docker_image="test:latest", FAIL_TO_PASS=["test_a"], PASS_TO_PASS=["test_b"])

        test_instance = instance.to_test_instance("gold")

        assert isinstance(test_instance, SWEFlowTestInstance)
        assert test_instance.model_patch == "gold-patch"
        assert test_instance.model_name_or_path == "gold"


class TestSWEFlowTestInstance:
    """Test SWEFlowTestInstance model"""

    def test_test_instance_creation(self):
        """Test creating a test instance"""
        instance = SWEFlowTestInstance(instance_id="test-001",
                                       repo="test/repo",
                                       problem_statement="Fix bug",
                                       base_commit="abc123",
                                       reference_commit="def456",
                                       patch="original-patch",
                                       docker_image="test:latest",
                                       FAIL_TO_PASS=["test_a"],
                                       PASS_TO_PASS=["test_b"],
                                       model_patch="model-patch",
                                       model_name_or_path="gpt-4")
        assert instance.instance_id == "test-001"
        assert instance.model_patch == "model-patch"
        assert instance.model_name_or_path == "gpt-4"

    def test_eval_script_property(self):
        """Test eval script property"""
        instance = SWEFlowTestInstance(instance_id="test-001",
                                       repo="test/repo",
                                       problem_statement="Fix bug",
                                       base_commit="abc123",
                                       reference_commit="def456",
                                       patch="patch",
                                       docker_image="test:latest",
                                       FAIL_TO_PASS=["tests/test_auth.py::test_login"],
                                       PASS_TO_PASS=["tests/test_auth.py::test_logout"],
                                       model_patch="model-patch",
                                       model_name_or_path="gpt-4")

        expected = "python -m pytest -v tests/test_auth.py::test_login tests/test_auth.py::test_logout"
        assert instance.eval_script == expected

    def test_eval_script_empty_tests(self):
        """Test eval script with empty test list"""
        instance = SWEFlowTestInstance(instance_id="test-001",
                                       repo="test/repo",
                                       problem_statement="Fix bug",
                                       base_commit="abc123",
                                       reference_commit="def456",
                                       patch="patch",
                                       docker_image="test:latest",
                                       FAIL_TO_PASS=[],
                                       PASS_TO_PASS=[],
                                       model_patch="model-patch",
                                       model_name_or_path="gpt-4")

        assert instance.eval_script == "python -m pytest -v "

    def test_evaluate_empty_patch(self):
        """Test evaluation with empty patch"""
        instance = SWEFlowTestInstance(instance_id="test-001",
                                       repo="test/repo",
                                       problem_statement="Fix bug",
                                       base_commit="abc123",
                                       reference_commit="def456",
                                       patch="patch",
                                       docker_image="test:latest",
                                       FAIL_TO_PASS=["test_a"],
                                       PASS_TO_PASS=["test_b"],
                                       model_patch="",
                                       model_name_or_path="gpt-4")

        result = instance.evaluate()

        assert result.instance_id == "test-001"
        assert result.resolved is False
        assert result.empty_patch is True
        assert result.patch_applied is False
        assert result.exit_code == 0
        assert result.test_log == ""

    @patch('sweflow_bench.models.start_docker_container')
    @patch('sweflow_bench.models.exec_command_in_container')
    @patch('sweflow_bench.models.copy_file_to_container')
    @patch('sweflow_bench.models.stop_docker_container')
    @patch('sweflow_bench.models.remove_docker_container')
    @patch('tempfile.mktemp')
    @patch('builtins.open', new_callable=mock_open)
    @patch('pathlib.Path.unlink')
    def test_evaluate_success(self, mock_unlink, mock_file, mock_mktemp, mock_remove, mock_stop, mock_copy, mock_exec, mock_start):
        """Test successful evaluation flow"""
        mock_container = MagicMock()
        mock_start.return_value = mock_container

        # Mock successful command executions: copy, checkout, apply patch, run tests
        mock_exec.side_effect = [(0, "Copy success"), (0, "Checkout success"), (0, "Apply success"), (0, "Tests passed")]

        mock_mktemp.return_value = "/tmp/patch.diff"

        instance = SWEFlowTestInstance(instance_id="test-001",
                                       repo="test/repo",
                                       problem_statement="Fix bug",
                                       base_commit="abc123",
                                       reference_commit="def456",
                                       patch="patch",
                                       docker_image="test:latest",
                                       FAIL_TO_PASS=["test_a"],
                                       PASS_TO_PASS=["test_b"],
                                       model_patch="diff --git a/file.py b/file.py\n+fix",
                                       model_name_or_path="gpt-4")

        result = instance.evaluate()

        assert result.instance_id == "test-001"
        assert result.resolved is True
        assert result.empty_patch is False
        assert result.patch_applied is True
        assert result.exit_code == 0
        assert result.test_log == "Tests passed"

        mock_start.assert_called_once()
        mock_stop.assert_called_once()
        mock_remove.assert_called_once()

    @patch('sweflow_bench.models.start_docker_container')
    @patch('sweflow_bench.models.exec_command_in_container')
    @patch('sweflow_bench.models.stop_docker_container')
    @patch('sweflow_bench.models.remove_docker_container')
    def test_evaluate_copy_failure(self, mock_remove, mock_stop, mock_exec, mock_start):
        """Test evaluation with copy failure"""
        mock_container = MagicMock()
        mock_start.return_value = mock_container
        mock_exec.return_value = (1, "Copy failed")

        instance = SWEFlowTestInstance(instance_id="test-001",
                                       repo="test/repo",
                                       problem_statement="Fix bug",
                                       base_commit="abc123",
                                       reference_commit="def456",
                                       patch="patch",
                                       docker_image="test:latest",
                                       FAIL_TO_PASS=["test_a"],
                                       PASS_TO_PASS=["test_b"],
                                       model_patch="diff --git a/file.py b/file.py\n+fix",
                                       model_name_or_path="gpt-4")

        result = instance.evaluate()

        assert result.resolved is False
        assert result.patch_applied is False
        assert result.exit_code == 1
        assert "Copy failed" in result.test_log

    @patch('sweflow_bench.models.start_docker_container')
    @patch('sweflow_bench.models.exec_command_in_container')
    @patch('sweflow_bench.models.copy_file_to_container')
    @patch('sweflow_bench.models.stop_docker_container')
    @patch('sweflow_bench.models.remove_docker_container')
    @patch('tempfile.mktemp')
    @patch('builtins.open', new_callable=mock_open)
    @patch('pathlib.Path.unlink')
    def test_evaluate_git_apply_fallback(self, mock_unlink, mock_file, mock_mktemp, mock_remove, mock_stop, mock_copy, mock_exec, mock_start):
        """Test git apply fallback mechanism"""
        mock_container = MagicMock()
        mock_start.return_value = mock_container

        # First git apply fails, second succeeds
        mock_exec.side_effect = [(0, "Copy success"), (0, "Checkout success"), (1, "First apply failed"), (0, "Second apply success"), (0, "Tests passed")]

        mock_mktemp.return_value = "/tmp/patch.diff"

        instance = SWEFlowTestInstance(instance_id="test-001",
                                       repo="test/repo",
                                       problem_statement="Fix bug",
                                       base_commit="abc123",
                                       reference_commit="def456",
                                       patch="patch",
                                       docker_image="test:latest",
                                       FAIL_TO_PASS=["test_a"],
                                       PASS_TO_PASS=["test_b"],
                                       model_patch="diff --git a/file.py b/file.py\n+fix",
                                       model_name_or_path="gpt-4")

        result = instance.evaluate()

        assert result.resolved is True
        assert result.patch_applied is True
        assert mock_exec.call_count == 5

    @patch('sweflow_bench.models.start_docker_container')
    @patch('sweflow_bench.models.exec_command_in_container')
    @patch('sweflow_bench.models.copy_file_to_container')
    @patch('sweflow_bench.models.stop_docker_container')
    @patch('sweflow_bench.models.remove_docker_container')
    @patch('tempfile.mktemp')
    @patch('builtins.open', new_callable=mock_open)
    @patch('pathlib.Path.unlink')
    def test_evaluate_test_failure(self, mock_unlink, mock_file, mock_mktemp, mock_remove, mock_stop, mock_copy, mock_exec, mock_start):
        """Test evaluation with test failure"""
        mock_container = MagicMock()
        mock_start.return_value = mock_container

        mock_exec.side_effect = [(0, "Copy success"), (0, "Checkout success"), (0, "Apply success"), (1, "Tests failed")]

        mock_mktemp.return_value = "/tmp/patch.diff"

        instance = SWEFlowTestInstance(instance_id="test-001",
                                       repo="test/repo",
                                       problem_statement="Fix bug",
                                       base_commit="abc123",
                                       reference_commit="def456",
                                       patch="patch",
                                       docker_image="test:latest",
                                       FAIL_TO_PASS=["test_a"],
                                       PASS_TO_PASS=["test_b"],
                                       model_patch="diff --git a/file.py b/file.py\n+fix",
                                       model_name_or_path="gpt-4")

        result = instance.evaluate()

        assert result.resolved is False
        assert result.patch_applied is True  # Patch applied successfully but tests failed
        assert result.exit_code == 1


class TestEvaluationResult:
    """Test EvaluationResult model"""

    def test_result_creation(self):
        """Test creating an evaluation result"""
        result = EvaluationResult(instance_id="test-001", resolved=True, empty_patch=False, patch_applied=True, exit_code=0, test_log="All tests passed")
        assert result.instance_id == "test-001"
        assert result.resolved is True
        assert result.empty_patch is False
        assert result.patch_applied is True
        assert result.exit_code == 0
        assert result.test_log == "All tests passed"

    def test_result_model_dump(self):
        """Test result serialization"""
        result = EvaluationResult(instance_id="test-001", resolved=False, empty_patch=True, patch_applied=False, exit_code=1, test_log="Empty patch")

        dumped = result.model_dump()

        assert dumped["instance_id"] == "test-001"
        assert dumped["resolved"] is False
        assert dumped["empty_patch"] is True
        assert dumped["patch_applied"] is False
        assert dumped["exit_code"] == 1
        assert dumped["test_log"] == "Empty patch"
