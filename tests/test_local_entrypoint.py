"""The public entrypoint accepts local checkpoints without cloud helpers."""

import sys
import tempfile
import unittest
from pathlib import Path

from omegaconf import OmegaConf


class LocalEntrypointTests(unittest.TestCase):
    def test_inference_rejects_resolved_batch_override_before_loading_model(self):
        from main import run

        cfg = OmegaConf.create({"name": "invalid-inference-batch", "release_inference": True,
            "debug": False, "wandb": {"mode": "offline", "project": "test"},
            "experiment": {"validation": {"batch_size": 2}},
            "checkpoint_path": "/nonexistent/should-not-be-loaded.ckpt"})
        with self.assertRaises(Exception) as failure:
            run.__wrapped__(cfg)
        self.assertIsInstance(failure.exception, ValueError)
        self.assertRegex(str(failure.exception), "batch_size.*1")

    def test_checkpoint_path_is_local_and_keeps_full_resume_available(self):
        from main import resolve_local_checkpoint_path

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "resume.ckpt"
            checkpoint.touch()
            cfg = OmegaConf.create(
                {"checkpoint_path": str(checkpoint), "resume_training_state": True}
            )
            self.assertEqual(resolve_local_checkpoint_path(cfg), checkpoint)
            self.assertTrue(cfg.resume_training_state)

    def test_missing_local_checkpoint_fails_before_model_import(self):
        from main import resolve_local_checkpoint_path

        with tempfile.TemporaryDirectory() as directory:
            cfg = OmegaConf.create(
                {"checkpoint_path": str(Path(directory) / "missing.ckpt")}
            )
            with self.assertRaises(FileNotFoundError):
                resolve_local_checkpoint_path(cfg)

    def test_scratch_training_needs_no_checkpoint(self):
        from main import resolve_local_checkpoint_path

        self.assertIsNone(resolve_local_checkpoint_path(OmegaConf.create({})))

    def test_cloud_run_alias_cannot_bypass_local_checkpoint_contract(self):
        from main import resolve_local_checkpoint_path

        with self.assertRaisesRegex(ValueError, "checkpoint_path"):
            resolve_local_checkpoint_path(OmegaConf.create({"resume": "12345678"}))

    def test_main_import_does_not_pull_cloud_checkpoint_or_cluster_helpers(self):
        import main  # noqa: F401

        retired = {
            "utils.ckpt_utils",
            "utils.huggingface_utils",
            "utils.cluster_utils",
        }
        self.assertFalse(retired.intersection(sys.modules), retired.intersection(sys.modules))


if __name__ == "__main__":
    unittest.main()
