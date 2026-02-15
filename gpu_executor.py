"""
GPU Executor — SSH into remote GPU instances, upload code, execute, stream output, fetch results.
Supports Lambda, Lightning AI, RunPod, Vast.ai, or any generic SSH host.
"""

import os
import io
import json
import sys
import time
import stat
import logging
import subprocess
from pathlib import Path
from dataclasses import dataclass

try:
    import paramiko
    HAS_PARAMIKO = True
except ImportError:
    HAS_PARAMIKO = False

from config import GPUConfig

logger = logging.getLogger(__name__)


@dataclass
class ExecutionResult:
    """Result from any executor (local or remote)."""
    success: bool
    return_code: int
    stdout: str
    stderr: str
    results_json: dict | None
    execution_time: float
    code_path: str
    executor_type: str = "local"  # "local" | "ssh"
    gpu_info: str = ""

    def summary(self) -> str:
        status = "SUCCESS" if self.success else "FAILED"
        lines = [f"[{status}] rc={self.return_code} time={self.execution_time:.1f}s executor={self.executor_type}"]
        if self.gpu_info:
            lines.append(f"GPU: {self.gpu_info}")
        if self.stdout:
            lines.append(f"\n=== STDOUT (last 100 lines) ===\n" + "\n".join(self.stdout.splitlines()[-100:]))
        if self.stderr:
            lines.append(f"\n=== STDERR (last 50 lines) ===\n" + "\n".join(self.stderr.splitlines()[-50:]))
        if self.results_json:
            lines.append(f"\n=== results.json ===\n{json.dumps(self.results_json, indent=2)}")
        return "\n".join(lines)


# ─── Local Executor ────────────────────────────────────────────────────────────

class LocalExecutor:
    """Run code locally via subprocess."""

    def __init__(self, work_dir: str, timeout: int = 600):
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout

    def execute(self, code: str, filename: str = "experiment.py", extra_args: str = "") -> ExecutionResult:
        code_path = self.work_dir / filename
        code_path.write_text(code, encoding="utf-8")

        results_path = self.work_dir / "results.json"
        if results_path.exists():
            results_path.unlink()

        cmd = f"{sys.executable} {code_path} --output-dir {self.work_dir} --device auto {extra_args}"
        logger.info(f"LocalExecutor: {cmd}")

        start = time.time()
        try:
            proc = subprocess.run(
                cmd, shell=True, capture_output=True, text=True,
                timeout=self.timeout, cwd=str(self.work_dir),
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
            elapsed = time.time() - start

            results_json = None
            if results_path.exists():
                try:
                    results_json = json.loads(results_path.read_text())
                except json.JSONDecodeError:
                    pass

            return ExecutionResult(
                success=proc.returncode == 0,
                return_code=proc.returncode,
                stdout=proc.stdout, stderr=proc.stderr,
                results_json=results_json,
                execution_time=elapsed,
                code_path=str(code_path),
                executor_type="local",
            )
        except subprocess.TimeoutExpired:
            return ExecutionResult(
                success=False, return_code=-1, stdout="",
                stderr=f"TIMEOUT after {self.timeout}s",
                results_json=None, execution_time=time.time() - start,
                code_path=str(code_path), executor_type="local",
            )
        except Exception as e:
            return ExecutionResult(
                success=False, return_code=-1, stdout="", stderr=str(e),
                results_json=None, execution_time=time.time() - start,
                code_path=str(code_path), executor_type="local",
            )


# ─── SSH / GPU Executor ───────────────────────────────────────────────────────

class GPUExecutor:
    """
    SSH into a remote GPU machine, upload code, run it, stream output, fetch results.

    Works with any SSH-accessible GPU instance:
    - Lambda Cloud
    - Lightning AI
    - RunPod (SSH pods)
    - Vast.ai
    - Any machine with SSH + Python + PyTorch
    """

    def __init__(self, gpu_config: GPUConfig, local_output_dir: str, timeout: int = 3600):
        if not HAS_PARAMIKO:
            raise ImportError(
                "paramiko is required for GPU execution. Install: pip install paramiko"
            )
        self.cfg = gpu_config
        self.local_output_dir = Path(local_output_dir)
        self.local_output_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self._client: paramiko.SSHClient | None = None
        self._sftp: paramiko.SFTPClient | None = None

    # ── Connection management ──────────────────────────────────────────────

    def connect(self) -> None:
        """Establish SSH connection to the GPU instance."""
        logger.info(f"Connecting to {self.cfg.user}@{self.cfg.host}:{self.cfg.port} ...")
        self._client = paramiko.SSHClient()
        self._client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

        connect_kwargs = dict(
            hostname=self.cfg.host,
            port=self.cfg.port,
            username=self.cfg.user,
            timeout=30,
            banner_timeout=30,
        )
        if self.cfg.key_path:
            connect_kwargs["key_filename"] = os.path.expanduser(self.cfg.key_path)
        elif self.cfg.password:
            connect_kwargs["password"] = self.cfg.password
        else:
            # Try default SSH keys
            connect_kwargs["look_for_keys"] = True

        self._client.connect(**connect_kwargs)
        self._sftp = self._client.open_sftp()
        logger.info("SSH connection established.")

    def disconnect(self) -> None:
        if self._sftp:
            self._sftp.close()
        if self._client:
            self._client.close()
        logger.info("SSH connection closed.")

    def _ensure_connected(self) -> None:
        if not self._client or not self._client.get_transport() or not self._client.get_transport().is_active():
            self.connect()

    # ── Remote operations ──────────────────────────────────────────────────

    def _run_ssh_cmd(self, cmd: str, timeout: int | None = None) -> tuple[int, str, str]:
        """Run a command over SSH. Returns (return_code, stdout, stderr)."""
        self._ensure_connected()
        timeout = timeout or self.timeout
        logger.debug(f"SSH cmd: {cmd}")

        stdin, stdout, stderr = self._client.exec_command(cmd, timeout=timeout)
        # Read output
        out = stdout.read().decode("utf-8", errors="replace")
        err = stderr.read().decode("utf-8", errors="replace")
        rc = stdout.channel.recv_exit_status()
        return rc, out, err

    def _run_ssh_cmd_stream(self, cmd: str, timeout: int | None = None) -> tuple[int, str, str]:
        """Run a command over SSH, streaming stdout to terminal in real time."""
        self._ensure_connected()
        timeout = timeout or self.timeout

        transport = self._client.get_transport()
        channel = transport.open_session()
        channel.settimeout(timeout)
        channel.exec_command(cmd)

        stdout_chunks = []
        stderr_chunks = []

        import select
        start = time.time()

        while True:
            elapsed = time.time() - start
            if elapsed > timeout:
                channel.close()
                return -1, "".join(stdout_chunks), f"TIMEOUT after {timeout}s"

            if channel.exit_status_ready() and not channel.recv_ready() and not channel.recv_stderr_ready():
                break

            r, _, _ = select.select([channel], [], [], 1.0)
            if not r:
                continue

            if channel.recv_ready():
                data = channel.recv(4096).decode("utf-8", errors="replace")
                stdout_chunks.append(data)
                print(data, end="", flush=True)

            if channel.recv_stderr_ready():
                data = channel.recv_stderr(4096).decode("utf-8", errors="replace")
                stderr_chunks.append(data)

        # Drain any remaining data from the channel buffers
        while channel.recv_ready():
            data = channel.recv(4096).decode("utf-8", errors="replace")
            stdout_chunks.append(data)
            print(data, end="", flush=True)
        while channel.recv_stderr_ready():
            data = channel.recv_stderr(4096).decode("utf-8", errors="replace")
            stderr_chunks.append(data)

        rc = channel.recv_exit_status()
        channel.close()
        return rc, "".join(stdout_chunks), "".join(stderr_chunks)

    def _mkdir_remote(self, path: str) -> None:
        """Recursively create remote directory using POSIX paths."""
        self._ensure_connected()
        # Use forward slashes for remote (always Linux)
        path = path.replace("\\", "/")
        dirs = []
        while path and path != "/":
            dirs.append(path)
            # Use posixpath-style dirname to avoid Windows os.path issues
            parent = path.rsplit("/", 1)[0] if "/" in path else ""
            if parent == path:
                break
            path = parent
        dirs.reverse()
        for d in dirs:
            try:
                self._sftp.stat(d)
            except FileNotFoundError:
                self._sftp.mkdir(d)

    def _upload_file(self, local_path: str, remote_path: str) -> None:
        """Upload a file via SFTP."""
        self._ensure_connected()
        self._mkdir_remote(os.path.dirname(remote_path))
        self._sftp.put(local_path, remote_path)
        logger.info(f"Uploaded {local_path} → {remote_path}")

    def _upload_string(self, content: str, remote_path: str) -> None:
        """Upload a string as a file via SFTP."""
        self._ensure_connected()
        self._mkdir_remote(os.path.dirname(remote_path))
        with self._sftp.open(remote_path, "w") as f:
            f.write(content)
        logger.info(f"Uploaded string → {remote_path} ({len(content)} chars)")

    def _download_file(self, remote_path: str, local_path: str) -> bool:
        """Download a file via SFTP. Returns True if successful."""
        self._ensure_connected()
        try:
            self._sftp.stat(remote_path)
            self._sftp.get(remote_path, local_path)
            logger.info(f"Downloaded {remote_path} → {local_path}")
            return True
        except FileNotFoundError:
            logger.warning(f"Remote file not found: {remote_path}")
            return False

    # ── Setup ──────────────────────────────────────────────────────────────

    def setup_remote(self) -> str:
        """
        Set up the remote machine: create work dir, install deps, check GPU.
        Returns GPU info string.
        """
        self._ensure_connected()

        # Create work directory
        self._run_ssh_cmd(f"mkdir -p {self.cfg.remote_work_dir}")

        # Build setup script
        lines = ["#!/bin/bash", "set -e"]

        # Activate environment
        if self.cfg.env_activation:
            lines.append(self.cfg.env_activation)

        # Install pip packages
        if self.cfg.pip_packages:
            pkgs = " ".join(self.cfg.pip_packages)
            lines.append(f"{self.cfg.python_bin} -m pip install -q {pkgs} 2>/dev/null || true")

        # Custom setup commands
        for cmd in self.cfg.setup_commands:
            lines.append(cmd)

        # GPU check
        lines.append(f'{self.cfg.python_bin} -c "import torch; print(f\'CUDA available: {{torch.cuda.is_available()}}\'); print(f\'GPU count: {{torch.cuda.device_count()}}\'); [print(f\'GPU {{i}}: {{torch.cuda.get_device_name(i)}}\') for i in range(torch.cuda.device_count())]" 2>/dev/null || echo "No CUDA"')

        setup_script = "\n".join(lines)
        self._upload_string(setup_script, f"{self.cfg.remote_work_dir}/setup.sh")
        rc, out, err = self._run_ssh_cmd(f"bash {self.cfg.remote_work_dir}/setup.sh")

        if rc != 0:
            logger.warning(f"Setup had errors: {err}")

        gpu_info = ""
        for line in out.splitlines():
            if "GPU" in line or "CUDA" in line:
                gpu_info += line + "\n"

        logger.info(f"Remote setup complete. GPU info:\n{gpu_info}")
        return gpu_info.strip()

    # ── Execute ────────────────────────────────────────────────────────────

    def execute(
        self,
        code: str,
        filename: str = "experiment.py",
        extra_args: str = "",
        stream_output: bool = True,
    ) -> ExecutionResult:
        """
        Upload code to the GPU instance, run it, stream output, fetch results.
        """
        start = time.time()
        remote_code_path = f"{self.cfg.remote_work_dir}/{filename}"
        remote_output_dir = f"{self.cfg.remote_work_dir}/results"
        remote_results_json = f"{remote_output_dir}/results.json"

        # Save code locally too
        local_code_path = self.local_output_dir / filename
        local_code_path.write_text(code, encoding="utf-8")

        try:
            self._ensure_connected()

            # Clean previous results
            self._run_ssh_cmd(f"rm -rf {remote_output_dir} && mkdir -p {remote_output_dir}")

            # Upload code
            self._upload_string(code, remote_code_path)

            # Build run command
            cmd_parts = []
            if self.cfg.env_activation:
                cmd_parts.append(self.cfg.env_activation)

            cmd_parts.append(
                f"cd {self.cfg.remote_work_dir} && "
                f"PYTHONUNBUFFERED=1 {self.cfg.python_bin} {filename} "
                f"--output-dir {remote_output_dir} --device auto {extra_args}"
            )
            full_cmd = " && ".join(cmd_parts)

            # Execute
            logger.info(f"Running on GPU: {full_cmd}")
            print(f"\n  Running on {self.cfg.host} ...")

            if stream_output:
                rc, stdout, stderr = self._run_ssh_cmd_stream(full_cmd, timeout=self.timeout)
            else:
                rc, stdout, stderr = self._run_ssh_cmd(full_cmd, timeout=self.timeout)

            elapsed = time.time() - start

            # Fetch results.json
            results_json = None
            local_results_path = str(self.local_output_dir / "results.json")
            if self._download_file(remote_results_json, local_results_path):
                try:
                    results_json = json.loads(Path(local_results_path).read_text())
                except json.JSONDecodeError:
                    pass

            # Fetch any other result files
            try:
                remote_files = self._sftp.listdir(remote_output_dir)
                for fname in remote_files:
                    if fname != "results.json":
                        self._download_file(
                            f"{remote_output_dir}/{fname}",
                            str(self.local_output_dir / fname),
                        )
            except Exception:
                pass

            return ExecutionResult(
                success=(rc == 0),
                return_code=rc,
                stdout=stdout,
                stderr=stderr,
                results_json=results_json,
                execution_time=elapsed,
                code_path=str(local_code_path),
                executor_type="ssh",
                gpu_info=f"{self.cfg.provider}:{self.cfg.host} ({self.cfg.gpu_type})",
            )

        except Exception as e:
            elapsed = time.time() - start
            logger.exception("GPU execution failed")
            return ExecutionResult(
                success=False, return_code=-1, stdout="", stderr=str(e),
                results_json=None, execution_time=elapsed,
                code_path=str(local_code_path), executor_type="ssh",
                gpu_info=f"{self.cfg.provider}:{self.cfg.host}",
            )

    # ── Cleanup ────────────────────────────────────────────────────────────

    def cleanup_remote(self) -> None:
        """Remove work directory on remote machine."""
        try:
            self._run_ssh_cmd(f"rm -rf {self.cfg.remote_work_dir}")
            logger.info("Cleaned up remote work directory.")
        except Exception:
            pass


# ─── Factory ───────────────────────────────────────────────────────────────────

def create_executor(
    gpu_config: GPUConfig | None,
    local_work_dir: str,
    run_local: bool = False,
) -> LocalExecutor | GPUExecutor:
    """Create the appropriate executor based on config and stage."""
    if run_local or not gpu_config or not gpu_config.host:
        return LocalExecutor(work_dir=local_work_dir)
    else:
        return GPUExecutor(gpu_config=gpu_config, local_output_dir=local_work_dir)
