"""
Tests for sweflow_bench.docker module
"""
import pytest
import docker
import subprocess
from unittest.mock import patch, MagicMock
from docker.models.containers import Container

from sweflow_bench.docker import (
    DockerError,
    get_docker_client,
    start_docker_container,
    stop_docker_container,
    remove_docker_container,
    exec_command_in_container,
    copy_file_to_container,
    read_file_from_container,
)


class TestDockerError:
    """Test DockerError exception class"""

    def test_error_creation(self):
        """Test creating a Docker error"""
        error = DockerError("Something went wrong")
        assert error.message == "Something went wrong"
        assert error.container is None
        assert str(error) == "Something went wrong"

    def test_error_with_container(self):
        """Test Docker error with container"""
        container = MagicMock(spec=Container)
        error = DockerError("Container error", container=container)
        assert error.message == "Container error"
        assert error.container == container


class TestGetDockerClient:
    """Test getting Docker client"""

    @patch('docker.from_env')
    def test_get_docker_client(self, mock_from_env):
        """Test getting Docker client"""
        mock_client = MagicMock()
        mock_from_env.return_value = mock_client

        result = get_docker_client()

        assert result == mock_client
        mock_from_env.assert_called_once()


class TestStartDockerContainer:
    """Test starting Docker container"""

    @patch('sweflow_bench.docker.get_docker_client')
    def test_start_container_success(self, mock_get_client):
        """Test successfully starting a container"""
        mock_container = MagicMock(spec=Container)
        mock_client = MagicMock()
        mock_client.containers.run.return_value = mock_container
        mock_get_client.return_value = mock_client

        result = start_docker_container("ubuntu:20.04", "test-container")

        assert result == mock_container
        mock_client.containers.run.assert_called_once_with(image="ubuntu:20.04", name="test-container", detach=True)

    @patch('sweflow_bench.docker.get_docker_client')
    def test_start_container_api_error(self, mock_get_client):
        """Test API error when starting container"""
        mock_client = MagicMock()
        mock_client.containers.run.side_effect = docker.errors.APIError("Image not found")
        mock_get_client.return_value = mock_client

        with pytest.raises(DockerError) as exc_info:
            start_docker_container("nonexistent:latest", "test-container")

        assert "Error starting container" in str(exc_info.value)


class TestStopDockerContainer:
    """Test stopping Docker container"""

    def test_stop_container_success(self):
        """Test successfully stopping a container"""
        container = MagicMock(spec=Container)

        stop_docker_container(container)

        container.stop.assert_called_once()

    def test_stop_container_api_error(self):
        """Test API error when stopping container"""
        container = MagicMock(spec=Container)
        container.stop.side_effect = docker.errors.APIError("Stop failed")

        with pytest.raises(DockerError) as exc_info:
            stop_docker_container(container)

        assert "Error stopping container" in str(exc_info.value)


class TestRemoveDockerContainer:
    """Test removing Docker container"""

    def test_remove_container_success(self):
        """Test successfully removing a container"""
        container = MagicMock(spec=Container)

        remove_docker_container(container)

        container.remove.assert_called_once()

    def test_remove_container_api_error(self):
        """Test API error when removing container"""
        container = MagicMock(spec=Container)
        container.remove.side_effect = docker.errors.APIError("Remove failed")

        with pytest.raises(DockerError) as exc_info:
            remove_docker_container(container)

        assert "Error removing container" in str(exc_info.value)


class TestExecCommandInContainer:
    """Test executing commands in container"""

    def test_exec_command_success(self):
        """Test successfully executing a command"""
        container = MagicMock(spec=Container)
        mock_result = MagicMock(exit_code=0, output=b"Hello, World!")
        container.exec_run.return_value = mock_result

        exit_code, output = exec_command_in_container(container, "echo 'Hello, World!'")

        assert exit_code == 0
        assert output == "Hello, World!"
        container.exec_run.assert_called_once_with("bash -c 'echo 'Hello, World!''", workdir=None)

    def test_exec_command_with_timeout(self):
        """Test executing command with timeout"""
        container = MagicMock(spec=Container)
        mock_result = MagicMock(exit_code=0, output=b"Done")
        container.exec_run.return_value = mock_result

        exit_code, output = exec_command_in_container(container, "long_running_command", timeout=300)

        assert exit_code == 0
        assert output == "Done"
        container.exec_run.assert_called_once_with("bash -c 'timeout 300s long_running_command'", workdir=None)

    def test_exec_command_with_workdir(self):
        """Test executing command in specific working directory"""
        container = MagicMock(spec=Container)
        mock_result = MagicMock(exit_code=0, output=b"/workspace")
        container.exec_run.return_value = mock_result

        exit_code, output = exec_command_in_container(container, "pwd", workdir="/workspace")

        assert exit_code == 0
        assert output == "/workspace"
        container.exec_run.assert_called_once_with("bash -c 'pwd'", workdir="/workspace")

    def test_exec_command_with_timeout_and_workdir(self):
        """Test executing command with timeout and working directory"""
        container = MagicMock(spec=Container)
        mock_result = MagicMock(exit_code=0, output=b"Test output")
        container.exec_run.return_value = mock_result

        exit_code, output = exec_command_in_container(container, "pytest", timeout=600, workdir="/workspace")

        assert exit_code == 0
        container.exec_run.assert_called_once_with("bash -c 'timeout 600s pytest'", workdir="/workspace")

    def test_exec_command_failure(self):
        """Test command execution failure"""
        container = MagicMock(spec=Container)
        mock_result = MagicMock(exit_code=1, output=b"Command failed")
        container.exec_run.return_value = mock_result

        exit_code, output = exec_command_in_container(container, "false")

        assert exit_code == 1
        assert output == "Command failed"

    def test_exec_command_api_error(self):
        """Test API error when executing command"""
        container = MagicMock(spec=Container)
        container.exec_run.side_effect = docker.errors.APIError("Exec failed")

        with pytest.raises(DockerError) as exc_info:
            exec_command_in_container(container, "echo test")

        assert "Error executing command" in str(exc_info.value)


class TestCopyFileToContainer:
    """Test copying files to container"""

    @patch('subprocess.run')
    def test_copy_file_success(self, mock_run):
        """Test successfully copying a file"""
        mock_run.return_value = MagicMock()
        container = MagicMock(spec=Container)
        container.id = "abc123"

        copy_file_to_container(container, "/tmp/local.txt", "/remote/remote.txt")

        mock_run.assert_called_once_with(
            ["docker", "cp", "/tmp/local.txt", "abc123:/remote/remote.txt"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    @patch('subprocess.run')
    def test_copy_file_error(self, mock_run):
        """Test error when copying file"""
        mock_run.side_effect = subprocess.CalledProcessError(1, "docker cp", stderr="No such file")
        container = MagicMock(spec=Container)
        container.id = "abc123"

        with pytest.raises(DockerError) as exc_info:
            copy_file_to_container(container, "/tmp/nonexistent.txt", "/remote/")

        assert "Error copying file to container" in str(exc_info.value)


class TestReadFileFromContainer:
    """Test reading files from container"""

    @patch('subprocess.run')
    def test_read_file_success(self, mock_run):
        """Test successfully reading a file"""
        mock_run.return_value = MagicMock(stdout="File content here")
        container = MagicMock(spec=Container)
        container.id = "abc123"

        content = read_file_from_container(container, "/remote/file.txt")

        assert content == "File content here"
        mock_run.assert_called_once_with(
            ["docker", "exec", "abc123", "cat", "/remote/file.txt"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    @patch('subprocess.run')
    def test_read_file_error(self, mock_run):
        """Test error when reading file"""
        mock_run.side_effect = subprocess.CalledProcessError(1, "docker exec", stderr="No such file")
        container = MagicMock(spec=Container)
        container.id = "abc123"

        with pytest.raises(DockerError) as exc_info:
            read_file_from_container(container, "/remote/nonexistent.txt")

        assert "Error reading file from container" in str(exc_info.value)
