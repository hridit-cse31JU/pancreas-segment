"""Unit and integration tests for optional rclone Google Drive backup and restore."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np
import torch

from data.dataset import create_dataloaders
from data.preprocessing import load_config
from data.splitting import create_patient_splits
from models import UNet
from training.drive_backup import (
    DriveBackupConfig,
    DriveBackupError,
    DriveBackupManager,
)
from training.losses import CombinedCEDiceLoss
from training.trainer import Trainer, set_seed


class _LocalMockRclone:
    """Simulates rclone `copyto` and `lsf` against a local directory."""

    def __init__(self, remote_root: Path, fail_first_n_uploads: int = 0, always_fail: bool = False) -> None:
        self.remote_root = remote_root
        self.remote_root.mkdir(parents=True, exist_ok=True)
        self.fail_first_n_uploads = fail_first_n_uploads
        self.always_fail = always_fail
        self.calls: list[list[str]] = []
        self._upload_attempts = 0

    def __call__(
        self,
        cmd: list[str],
        capture_output: bool = True,
        text: bool = True,
        timeout: float = 300.0,
        check: bool = False,
    ) -> subprocess.CompletedProcess:
        self.calls.append(list(cmd))
        # Strip --config <path> if present to locate subcommand
        idx = 1
        if idx < len(cmd) and cmd[idx] == "--config":
            idx += 2
        subcmd = cmd[idx]

        if subcmd == "lsf":
            target = cmd[idx + 1]
            folder = target.split(":", 1)[1] if ":" in target else target
            remote_dir = self.remote_root / folder
            if not remote_dir.is_dir():
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            files = sorted(p.name for p in remote_dir.iterdir() if p.is_file())
            return subprocess.CompletedProcess(cmd, 0, stdout="\n".join(files), stderr="")

        if subcmd == "copyto":
            src = cmd[idx + 1]
            dst = cmd[idx + 2]
            src_is_remote = (":" in src) and (os.path.splitdrive(src)[0] == "")
            dst_is_remote = (":" in dst) and (os.path.splitdrive(dst)[0] == "")

            if dst_is_remote and not src_is_remote:
                # Upload
                self._upload_attempts += 1
                if self.always_fail or self._upload_attempts <= self.fail_first_n_uploads:
                    return subprocess.CompletedProcess(
                        cmd, 1, stdout="", stderr="simulated transient network error"
                    )
                folder_and_name = dst.split(":", 1)[1]
                dst_path = self.remote_root / folder_and_name
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst_path)
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            if src_is_remote and not dst_is_remote:
                # Download
                if self.always_fail:
                    return subprocess.CompletedProcess(
                        cmd, 1, stdout="", stderr="simulated download error"
                    )
                folder_and_name = src.split(":", 1)[1]
                src_path = self.remote_root / folder_and_name
                if not src_path.is_file():
                    return subprocess.CompletedProcess(
                        cmd, 1, stdout="", stderr="file not found"
                    )
                Path(dst).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_path, dst)
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        raise AssertionError(f"Unexpected mock rclone command: {cmd}")


class TestDriveBackup(unittest.TestCase):
    """Tests for Google Drive backup, retries, error handling, and restore."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        self.out_dir = self.root / "outputs"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.remote_dir = self.root / "mock_gdrive"
        self.rclone_conf = self.root / "rclone.conf"
        self.rclone_conf.write_text("[gdrive]\ntype = drive\n", encoding="utf-8")

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_backup_disabled_by_default_allows_normal_local_training(self) -> None:
        """Verify backup stays disabled when env/config are unset."""
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("RCLONE_")
        }
        with patch.dict(os.environ, clean_env, clear=True):
            mgr = DriveBackupManager.from_env_and_config({"backup": {"enabled": False}})
            self.assertFalse(mgr.config.enabled)
            self.assertEqual(mgr.backup_epoch_artifacts(self.out_dir, improved=True), {})
            self.assertIsNone(mgr.restore_for_resume(self.out_dir))

    def test_env_var_config_loading_and_remote_dir(self) -> None:
        """Verify rclone config and Drive folder are read from environment variables."""
        default_cfg = load_config(Path(__file__).resolve().parent.parent / "configs" / "default.yaml")
        self.assertFalse(default_cfg["backup"]["enabled"])

        env = {
            "RCLONE_BACKUP_ENABLED": "true",
            "RCLONE_REMOTE": "mydrive",
            "RCLONE_DRIVE_FOLDER": "pancreas/exp1/",
            "RCLONE_CONFIG": str(self.rclone_conf),
            "RCLONE_BACKUP_REQUIRED": "true",
            "RCLONE_MAX_RETRIES": "4",
            "RCLONE_RETRY_DELAY": "0.1",
        }
        with patch.dict(os.environ, env, clear=False), patch(
            "training.drive_backup.shutil.which", return_value="/usr/bin/rclone"
        ):
            mgr = DriveBackupManager.from_env_and_config(default_cfg)
            self.assertTrue(mgr.config.enabled)
            self.assertTrue(mgr.config.required)
            self.assertEqual(mgr.config.remote_dir, "mydrive:pancreas/exp1")
            self.assertEqual(mgr.config.rclone_config_path, str(self.rclone_conf))
            self.assertEqual(mgr.config.max_retries, 4)

        # Verify required_override=True does NOT accidentally enable backup when disabled
        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("RCLONE_")}
        with patch.dict(os.environ, clean_env, clear=True):
            mgr_disabled = DriveBackupManager.from_env_and_config(
                default_cfg, required_override=True
            )
            self.assertFalse(mgr_disabled.config.enabled)
            self.assertTrue(mgr_disabled.config.required)

        # Verify required_override=None preserves RCLONE_BACKUP_REQUIRED=true
        with patch.dict(os.environ, env, clear=False), patch(
            "training.drive_backup.shutil.which", return_value="/usr/bin/rclone"
        ):
            mgr_preserved = DriveBackupManager.from_env_and_config(
                default_cfg, required_override=None
            )
            self.assertTrue(mgr_preserved.config.enabled)
            self.assertTrue(mgr_preserved.config.required)

    def test_epoch_upload_updates_in_place_without_duplicates(self) -> None:
        """Verify copyto uploads required artifacts and skips unchanged files next epoch."""
        mock_rclone = _LocalMockRclone(self.remote_dir)
        cfg = DriveBackupConfig(
            enabled=True,
            remote="gdrive",
            drive_folder="pancreas_run",
            rclone_config_path=str(self.rclone_conf),
            required=True,
            max_retries=2,
            retry_delay_seconds=0.0,
        )
        with patch("training.drive_backup.shutil.which", return_value="rclone"):
            mgr = DriveBackupManager(cfg, runner=mock_rclone, sleeper=lambda _: None)

        for fname, content in [
            ("last_checkpoint.pth", b"ckpt-ep1"),
            ("best_model.pth", b"best-ep1"),
            ("training_metrics.csv", b"epoch,loss\n1,1.5\n"),
            ("training.log", b"epoch 1\n"),
            ("splits.json", b'{"splits": {}}'),
        ]:
            (self.out_dir / fname).write_bytes(content)

        res1 = mgr.backup_epoch_artifacts(self.out_dir, improved=True)
        self.assertEqual(
            set(res1.keys()),
            {
                "last_checkpoint.pth",
                "best_model.pth",
                "training_metrics.csv",
                "training.log",
                "splits.json",
            },
        )
        self.assertTrue(all(res1.values()))

        # Epoch 2 without improvement: updates last_checkpoint, csv, log in place
        (self.out_dir / "last_checkpoint.pth").write_bytes(b"ckpt-ep2")
        (self.out_dir / "training_metrics.csv").write_bytes(b"epoch,loss\n1,1.5\n2,1.2\n")
        (self.out_dir / "training.log").write_bytes(b"epoch 1\nepoch 2\n")

        res2 = mgr.backup_epoch_artifacts(self.out_dir, improved=False)
        self.assertEqual(
            set(res2.keys()),
            {"last_checkpoint.pth", "training_metrics.csv", "training.log"},
        )
        remote_folder = self.remote_dir / "pancreas_run"
        self.assertEqual(
            sorted(p.name for p in remote_folder.iterdir()),
            [
                "best_model.pth",
                "last_checkpoint.pth",
                "splits.json",
                "training.log",
                "training_metrics.csv",
            ],
        )
        self.assertEqual((remote_folder / "last_checkpoint.pth").read_bytes(), b"ckpt-ep2")
        self.assertEqual((remote_folder / "best_model.pth").read_bytes(), b"best-ep1")

    def test_retries_and_required_vs_optional_failure_handling(self) -> None:
        """Verify transient retries succeed and persistent failure respects required flag."""
        logs: list[str] = []
        target = self.out_dir / "last_checkpoint.pth"
        target.write_bytes(b"ckpt-data")

        # 1. Transient failures recover within max_retries
        flaky_rclone = _LocalMockRclone(self.remote_dir, fail_first_n_uploads=2)
        cfg_flaky = DriveBackupConfig(
            enabled=True,
            remote="gdrive",
            drive_folder="retry_test",
            rclone_config_path=str(self.rclone_conf),
            required=True,
            max_retries=3,
            retry_delay_seconds=0.0,
        )
        with patch("training.drive_backup.shutil.which", return_value="rclone"):
            mgr_flaky = DriveBackupManager(
                cfg_flaky, logger=logs.append, runner=flaky_rclone, sleeper=lambda _: None
            )
        self.assertTrue(mgr_flaky.upload_file(target))
        self.assertTrue(any("attempt 1/3" in m for m in logs))
        self.assertTrue(any("attempt 2/3" in m for m in logs))

        # 2. Persistent failure with required=False logs error and returns False
        bad_rclone = _LocalMockRclone(self.remote_dir, always_fail=True)
        cfg_opt = DriveBackupConfig(
            enabled=True,
            remote="gdrive",
            drive_folder="fail_opt",
            rclone_config_path=str(self.rclone_conf),
            required=False,
            max_retries=2,
            retry_delay_seconds=0.0,
        )
        opt_logs: list[str] = []
        with patch("training.drive_backup.shutil.which", return_value="rclone"):
            mgr_opt = DriveBackupManager(
                cfg_opt, logger=opt_logs.append, runner=bad_rclone, sleeper=lambda _: None
            )
        self.assertFalse(mgr_opt.upload_file(target))
        self.assertTrue(any("[DriveBackup ERROR]" in m for m in opt_logs))

        # 3. Persistent failure with required=True raises DriveBackupError
        cfg_req = DriveBackupConfig(
            enabled=True,
            remote="gdrive",
            drive_folder="fail_req",
            rclone_config_path=str(self.rclone_conf),
            required=True,
            max_retries=2,
            retry_delay_seconds=0.0,
        )
        with patch("training.drive_backup.shutil.which", return_value="rclone"):
            mgr_req = DriveBackupManager(
                cfg_req, logger=lambda _: None, runner=bad_rclone, sleeper=lambda _: None
            )
        with self.assertRaises(DriveBackupError):
            mgr_req.upload_file(target)

        # 4. Missing rclone binary when required=True raises immediately
        with patch("training.drive_backup.shutil.which", return_value=None):
            with self.assertRaises(DriveBackupError):
                DriveBackupManager(cfg_req)

    def test_trainer_backup_and_restore_resume_end_to_end(self) -> None:
        """Run epoch 1 with backup, wipe local outputs, restore from Drive, and resume epoch 2."""
        data_root = self.root / "Task07_Pancreas"
        (data_root / "imagesTr").mkdir(parents=True)
        (data_root / "labelsTr").mkdir(parents=True)
        aff = np.eye(4)
        for i in range(6):
            vol = np.random.default_rng(i).normal(20.0, 40.0, (16, 16, 4)).astype(np.float32)
            mask = np.zeros((16, 16, 4), dtype=np.uint8)
            mask[4:10, 4:10, 1:3] = 1
            if i < 4:
                mask[6:8, 6:8, 1:3] = 2
            pid = f"pat_{i:03d}"
            nib.save(nib.Nifti1Image(vol, aff), str(data_root / "imagesTr" / f"{pid}.nii.gz"))
            nib.save(nib.Nifti1Image(mask, aff), str(data_root / "labelsTr" / f"{pid}.nii.gz"))

        splits_path = self.out_dir / "splits.json"
        splits_payload = create_patient_splits(data_root, splits_path, seed=42)

        config = {
            "model": {"in_channels": 1, "num_classes": 3, "base_channels": 8},
            "data": {
                "clip_hu": True,
                "hu_min": -200.0,
                "hu_max": 300.0,
                "normalization": "zscore",
                "target_slice_size": None,
                "batch_size": 4,
                "num_workers": 0,
                "pin_memory": False,
                "volume_cache_size": 2,
                "patient_window_size": 2,
            },
            "augmentation": {"enabled": False},
            "loss": {
                "ce_weight": 1.0,
                "dice_weight": 1.0,
                "foreground_classes": [1, 2],
                "dice_smooth": 1e-5,
                "ignore_absent_targets": True,
            },
            "training": {
                "seed": 42,
                "epochs": 1,
                "learning_rate": 3e-4,
                "max_grad_norm": 1.0,
                "use_amp": False,
                "early_stopping_patience": 5,
                "min_delta": 1e-4,
            },
            "evaluation": {"batch_size": 4},
        }

        mock_rclone = _LocalMockRclone(self.remote_dir)
        backup_cfg = DriveBackupConfig(
            enabled=True,
            remote="gdrive",
            drive_folder="e2e_backup",
            rclone_config_path=str(self.rclone_conf),
            required=True,
            max_retries=2,
            retry_delay_seconds=0.0,
        )
        with patch("training.drive_backup.shutil.which", return_value="rclone"):
            backup_mgr = DriveBackupManager(
                backup_cfg, runner=mock_rclone, sleeper=lambda _: None
            )

        set_seed(42)
        device = torch.device("cpu")
        loaders = create_dataloaders(splits_payload, data_root, config, device=device)
        model = UNet(1, 3, 8)
        criterion = CombinedCEDiceLoss()
        opt = torch.optim.Adam(model.parameters(), lr=3e-4)

        trainer1 = Trainer(
            model=model,
            criterion=criterion,
            optimizer=opt,
            train_loader=loaders["train"],
            val_loader=loaders["val"],
            val_patient_records=splits_payload["splits"]["val"],
            config=config,
            output_dir=self.out_dir,
            device=device,
            backup_manager=backup_mgr,
            splits_path=splits_path,
        )
        trainer1.fit()

        remote_folder = self.remote_dir / "e2e_backup"
        self.assertTrue((remote_folder / "last_checkpoint.pth").is_file())
        self.assertTrue((remote_folder / "best_model.pth").is_file())
        self.assertTrue((remote_folder / "training_metrics.csv").is_file())
        self.assertTrue((remote_folder / "training.log").is_file())
        self.assertTrue((remote_folder / "splits.json").is_file())

        # Simulate Kaggle disconnect: wipe local output_dir completely
        shutil.rmtree(self.out_dir)
        self.assertFalse(self.out_dir.exists())

        with patch("training.drive_backup.shutil.which", return_value="rclone"):
            backup_mgr2 = DriveBackupManager(
                backup_cfg, runner=mock_rclone, sleeper=lambda _: None
            )
        restored_ckpt = backup_mgr2.restore_for_resume(self.out_dir)
        self.assertIsNotNone(restored_ckpt)
        self.assertTrue((self.out_dir / "last_checkpoint.pth").is_file())
        self.assertTrue((self.out_dir / "splits.json").is_file())
        self.assertTrue((self.out_dir / "training_metrics.csv").is_file())
        self.assertTrue((self.out_dir / "training.log").is_file())

        # Resume epoch 2 from restored checkpoint
        config["training"]["epochs"] = 2
        model2 = UNet(1, 3, 8)
        opt2 = torch.optim.Adam(model2.parameters(), lr=3e-4)
        trainer2 = Trainer(
            model=model2,
            criterion=criterion,
            optimizer=opt2,
            train_loader=loaders["train"],
            val_loader=loaders["val"],
            val_patient_records=splits_payload["splits"]["val"],
            config=config,
            output_dir=self.out_dir,
            device=device,
            backup_manager=backup_mgr2,
            splits_path=splits_path,
        )
        trainer2.resume(restored_ckpt)
        self.assertEqual(trainer2.start_epoch, 2)
        res2 = trainer2.fit()
        self.assertEqual(len(res2["history"]), 1)
        csv_lines = (remote_folder / "training_metrics.csv").read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(csv_lines), 3)  # header + epoch 1 + epoch 2

    def test_restore_from_drive_with_missing_remote_dir_does_not_crash(self) -> None:
        """Verify restore_for_resume returns None cleanly when remote folder does not exist yet."""
        def dir_not_found_runner(cmd, **_kwargs):
            return subprocess.CompletedProcess(
                cmd, 3, stdout="", stderr="ERROR : : directory not found"
            )

        cfg = DriveBackupConfig(
            enabled=True,
            remote="gdrive",
            drive_folder="new_folder",
            rclone_config_path=str(self.rclone_conf),
            required=True,
            max_retries=2,
            retry_delay_seconds=0.0,
        )
        with patch("training.drive_backup.shutil.which", return_value="rclone"):
            mgr = DriveBackupManager(
                cfg, logger=lambda _: None, runner=dir_not_found_runner, sleeper=lambda _: None
            )
        self.assertIsNone(mgr.restore_for_resume(self.out_dir))


if __name__ == "__main__":
    unittest.main()
