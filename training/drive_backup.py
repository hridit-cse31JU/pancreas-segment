"""Optional Google Drive backup and restore via rclone for Kaggle training."""

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Callable, Optional


class DriveBackupError(RuntimeError):
    """Raised when a required Google Drive backup or restore operation fails."""


def _parse_bool_env(value: Optional[str], default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class DriveBackupConfig:
    """Configuration for optional rclone-based Google Drive backup."""

    enabled: bool = False
    remote: str = "gdrive"
    drive_folder: str = ""
    rclone_config_path: Optional[str] = None
    required: bool = False
    max_retries: int = 3
    retry_delay_seconds: float = 5.0
    timeout_seconds: float = 300.0
    rclone_binary: str = "rclone"

    @property
    def remote_dir(self) -> str:
        """Return normalized ``remote:folder`` target without trailing slash."""
        folder = self.drive_folder.strip().strip("/")
        if ":" in self.drive_folder:
            # User provided full remote:path in RCLONE_DRIVE_FOLDER
            remote_part, path_part = self.drive_folder.split(":", 1)
            clean_path = path_part.strip().strip("/")
            return f"{remote_part.strip()}:{clean_path}" if clean_path else f"{remote_part.strip()}:"
        remote_name = self.remote.strip().rstrip(":")
        return f"{remote_name}:{folder}" if folder else f"{remote_name}:"


class DriveBackupManager:
    """Manages epoch-level checkpoint/log backups to Google Drive using rclone."""

    def __init__(
        self,
        config: DriveBackupConfig,
        logger: Optional[Callable[[str], None]] = None,
        runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self._log = logger or print
        self._runner = runner
        self._sleep = sleeper
        self._splits_uploaded = False

        if self.config.enabled:
            self._validate_configuration()

    @classmethod
    def from_env_and_config(
        cls,
        app_config: Optional[dict[str, Any]] = None,
        required_override: Optional[bool] = None,
        logger: Optional[Callable[[str], None]] = None,
    ) -> "DriveBackupManager":
        """Build manager from YAML ``backup`` defaults plus environment variables.

        Environment variables (never commit secrets to source control):
            - ``RCLONE_DRIVE_FOLDER``: Target folder on Drive (e.g.
              ``pancreas-segment/baseline`` or ``gdrive:pancreas-segment/baseline``).
              Setting this enables backup automatically.
            - ``RCLONE_REMOTE``: rclone remote name (default: ``gdrive``).
            - ``RCLONE_CONFIG``: Path to ``rclone.conf`` file.
            - ``RCLONE_BACKUP_REQUIRED``: ``true``/``1`` to fail on backup errors.
            - ``RCLONE_MAX_RETRIES``: Integer retry count per operation.
            - ``RCLONE_RETRY_DELAY``: Base delay in seconds between retries.
        """
        backup_cfg = (app_config or {}).get("backup", {})

        env_folder = os.environ.get("RCLONE_DRIVE_FOLDER", "").strip()
        cfg_folder = str(backup_cfg.get("drive_folder", "")).strip()
        drive_folder = env_folder or cfg_folder

        env_enabled = os.environ.get("RCLONE_BACKUP_ENABLED")
        if env_enabled is not None:
            enabled = _parse_bool_env(env_enabled, False)
        else:
            enabled = bool(backup_cfg.get("enabled", False)) or bool(env_folder)

        remote = os.environ.get(
            "RCLONE_REMOTE", str(backup_cfg.get("remote", "gdrive"))
        ).strip()
        rclone_config = os.environ.get("RCLONE_CONFIG") or None

        env_required = os.environ.get("RCLONE_BACKUP_REQUIRED")
        if required_override is not None:
            required = bool(required_override)
        elif env_required is not None:
            required = _parse_bool_env(env_required, False)
        else:
            required = bool(backup_cfg.get("required", False))

        max_retries = int(
            os.environ.get("RCLONE_MAX_RETRIES", backup_cfg.get("max_retries", 3))
        )
        retry_delay = float(
            os.environ.get(
                "RCLONE_RETRY_DELAY", backup_cfg.get("retry_delay_seconds", 5.0)
            )
        )
        timeout_seconds = float(backup_cfg.get("timeout_seconds", 300.0))

        cfg = DriveBackupConfig(
            enabled=enabled,
            remote=remote,
            drive_folder=drive_folder,
            rclone_config_path=rclone_config,
            required=required,
            max_retries=max(1, max_retries),
            retry_delay_seconds=max(0.0, retry_delay),
            timeout_seconds=max(1.0, timeout_seconds),
        )
        return cls(cfg, logger=logger)

    def _validate_configuration(self) -> None:
        if not self.config.drive_folder:
            msg = (
                "Google Drive backup is enabled, but RCLONE_DRIVE_FOLDER is empty."
            )
            if self.config.required:
                raise DriveBackupError(msg)
            self._log(f"[DriveBackup WARNING] {msg} Disabling backup.")
            self.config.enabled = False
            return

        if (
            self.config.rclone_config_path is not None
            and not Path(self.config.rclone_config_path).is_file()
        ):
            msg = (
                f"RCLONE_CONFIG file not found: {self.config.rclone_config_path}"
            )
            if self.config.required:
                raise DriveBackupError(msg)
            self._log(f"[DriveBackup WARNING] {msg} Disabling backup.")
            self.config.enabled = False
            return

        if shutil.which(self.config.rclone_binary) is None:
            msg = (
                f"rclone executable '{self.config.rclone_binary}' not found on PATH."
            )
            if self.config.required:
                raise DriveBackupError(msg)
            self._log(f"[DriveBackup WARNING] {msg} Disabling backup.")
            self.config.enabled = False

    def _base_cmd(self) -> list[str]:
        cmd = [self.config.rclone_binary]
        if self.config.rclone_config_path:
            cmd.extend(["--config", str(self.config.rclone_config_path)])
        return cmd

    def _run_with_retries(self, cmd: list[str], action_desc: str) -> subprocess.CompletedProcess:
        last_error = ""
        for attempt in range(1, self.config.max_retries + 1):
            try:
                result = self._runner(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=self.config.timeout_seconds,
                    check=False,
                )
                if result.returncode == 0:
                    return result
                stderr = (result.stderr or "").strip()
                stdout = (result.stdout or "").strip()
                last_error = stderr or stdout or f"exit code {result.returncode}"
            except subprocess.TimeoutExpired:
                last_error = f"timed out after {self.config.timeout_seconds}s"
            except OSError as exc:
                last_error = str(exc)

            self._log(
                f"[DriveBackup WARNING] {action_desc} failed "
                f"(attempt {attempt}/{self.config.max_retries}): {last_error}"
            )
            if attempt < self.config.max_retries and self.config.retry_delay_seconds > 0:
                delay = self.config.retry_delay_seconds * (2 ** (attempt - 1))
                self._sleep(delay)

        raise DriveBackupError(
            f"{action_desc} failed after {self.config.max_retries} attempts: {last_error}"
        )

    def upload_file(self, local_path: str | Path, remote_name: Optional[str] = None) -> bool:
        """Upload or update a single file inside ``remote_dir`` without duplicating."""
        if not self.config.enabled:
            return False

        src = Path(local_path)
        if not src.is_file():
            msg = f"Cannot back up missing local file: {src}"
            if self.config.required:
                raise DriveBackupError(msg)
            self._log(f"[DriveBackup WARNING] {msg}")
            return False

        target_name = remote_name or src.name
        dst = f"{self.config.remote_dir}/{target_name}"
        # `rclone copyto` updates the exact target filename in place on Google Drive
        cmd = self._base_cmd() + ["copyto", str(src), dst, "--retries", "1"]

        try:
            self._run_with_retries(cmd, action_desc=f"Upload {src.name} -> {dst}")
            return True
        except DriveBackupError as exc:
            if self.config.required:
                raise
            self._log(f"[DriveBackup ERROR] {exc}")
            return False

    def backup_epoch_artifacts(
        self,
        output_dir: str | Path,
        improved: bool,
        splits_path: Optional[str | Path] = None,
        log_path: Optional[str | Path] = None,
    ) -> dict[str, bool]:
        """Upload epoch checkpoints, metrics CSV, splits.json, and training log."""
        if not self.config.enabled:
            return {}

        out_dir = Path(output_dir)
        files_to_upload: list[tuple[Path, str]] = [
            (out_dir / "last_checkpoint.pth", "last_checkpoint.pth"),
            (out_dir / "training_metrics.csv", "training_metrics.csv"),
        ]

        resolved_log = Path(log_path) if log_path else (out_dir / "training.log")
        if resolved_log.is_file():
            files_to_upload.append((resolved_log, resolved_log.name))

        best_ckpt = out_dir / "best_model.pth"
        if improved and best_ckpt.is_file():
            files_to_upload.append((best_ckpt, "best_model.pth"))

        resolved_splits = Path(splits_path) if splits_path else (out_dir / "splits.json")
        if not self._splits_uploaded and resolved_splits.is_file():
            files_to_upload.append((resolved_splits, resolved_splits.name))

        results: dict[str, bool] = {}
        for local_file, remote_name in files_to_upload:
            ok = self.upload_file(local_file, remote_name=remote_name)
            results[remote_name] = ok
            if ok and remote_name == resolved_splits.name:
                self._splits_uploaded = True

        succeeded = [name for name, ok in results.items() if ok]
        if succeeded:
            self._log(
                f"[DriveBackup] Synced {', '.join(succeeded)} -> {self.config.remote_dir}"
            )
        return results

    def remote_file_exists(self, remote_name: str) -> bool:
        """Return True if ``remote_name`` exists in ``remote_dir``."""
        if not self.config.enabled:
            return False
        cmd = self._base_cmd() + ["lsf", self.config.remote_dir, "--files-only"]
        try:
            result = self._run_with_retries(
                cmd, action_desc=f"List remote directory {self.config.remote_dir}"
            )
        except DriveBackupError as exc:
            if "directory not found" in str(exc).lower():
                return False
            raise
        entries = {line.strip().rstrip("/") for line in (result.stdout or "").splitlines() if line.strip()}
        return remote_name in entries

    def download_file(
        self, remote_name: str, local_path: str | Path
    ) -> Optional[Path]:
        """Download ``remote_name`` from Drive atomically via a temporary file."""
        if not self.config.enabled:
            return None

        dst = Path(local_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp_dst = dst.with_name(f".{dst.name}.tmp")
        src = f"{self.config.remote_dir}/{remote_name}"
        cmd = self._base_cmd() + ["copyto", src, str(tmp_dst), "--retries", "1"]

        try:
            exists = self.remote_file_exists(remote_name)
            if not exists:
                self._log(
                    f"[DriveBackup] Remote file not found: {src}"
                )
                return None

            self._run_with_retries(cmd, action_desc=f"Restore {src} -> {dst}")
            if not tmp_dst.is_file() or tmp_dst.stat().st_size == 0:
                raise DriveBackupError(
                    f"Restored file is missing or empty after download: {tmp_dst}"
                )
            os.replace(tmp_dst, dst)
            self._log(f"[DriveBackup] Restored {src} -> {dst}")
            return dst
        except DriveBackupError as exc:
            if tmp_dst.exists():
                tmp_dst.unlink(missing_ok=True)
            if self.config.required:
                raise
            self._log(f"[DriveBackup ERROR] {exc}")
            return None

    def restore_for_resume(
        self,
        output_dir: str | Path,
        checkpoint_name: str = "last_checkpoint.pth",
        splits_filename: str = "splits.json",
    ) -> Optional[Path]:
        """Restore checkpoint (and auxiliary splits/metrics/log if missing) from Drive."""
        if not self.config.enabled:
            return None

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # Best-effort restore of splits, metrics CSV, and training log when missing locally
        for aux_name in (splits_filename, "training_metrics.csv", "training.log"):
            aux_local = out_dir / aux_name
            if not aux_local.is_file():
                try:
                    self.download_file(aux_name, aux_local)
                except DriveBackupError as exc:
                    self._log(
                        f"[DriveBackup WARNING] Auxiliary file '{aux_name}' restore skipped: {exc}"
                    )

        ckpt_local = out_dir / checkpoint_name
        return self.download_file(checkpoint_name, ckpt_local)
