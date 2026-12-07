"""Resolved CoVRAG recipe contracts, independent of model/GPU imports."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from hydra import compose, initialize_config_dir


ROOT = Path(__file__).resolve().parents[1]


class RecipeDefaultsTests(unittest.TestCase):
    def test_realestate10k_inference_profile(self):
        with initialize_config_dir(config_dir=str(ROOT / "configurations"), version_base=None):
            cfg = compose(
                config_name="config",
                overrides=["dataset=realestate10k", "algorithm=dfot_video_pose",
                           "experiment=video_generation", "recipe_common=inference",
                           "recipe=realestate10k_infer"],
            )
        self.assertEqual(cfg.dataset.n_frames, 41)
        self.assertEqual(cfg.dataset.context_length, 1)
        self.assertEqual(cfg.dataset.frame_skip, 5)
        self.assertEqual(cfg.dataset.loop_closing_augmentation_version, 1)
        self.assertEqual(cfg.algorithm.tasks.prediction.sliding_context_len, 5)
        self.assertEqual(cfg.algorithm.memory_condition_length, 2)
        self.assertEqual(cfg.algorithm.retrieval_model_name, "coverage_maximization")
        self.assertEqual(cfg.algorithm.vggt_input_window, 10)
        self.assertFalse(cfg.algorithm.mask_memory_external_conditions)
        self.assertTrue(cfg.algorithm.diffusion.is_continuous)
        self.assertEqual(cfg.algorithm.diffusion.precond_scale, 0.125)
        self.assertTrue(cfg.algorithm.backbone.use_fourier_noise_embedding)
        self.assertEqual(cfg.experiment.tasks, ["validation"])

    def test_dl3dv_observed_prefix_profile(self):
        with initialize_config_dir(config_dir=str(ROOT / "configurations"), version_base=None):
            cfg = compose(config_name="config", overrides=["dataset=dl3dv"])
        self.assertEqual(cfg.dataset.n_frames, 300)
        self.assertEqual(cfg.dataset.context_length, 2)
        self.assertEqual(cfg.dataset.frame_skip, 1)
        self.assertEqual(cfg.algorithm.tasks.prediction.given_frames, 200)
        self.assertEqual(cfg.algorithm.tasks.prediction.sliding_context_len, 2)
        self.assertTrue(cfg.algorithm.backbone.use_memory_qk_norm)
        self.assertEqual(cfg.algorithm.diffusion.sampling_timesteps, 50)
        self.assertEqual(cfg.algorithm.vggt_input_window, 10)
        self.assertEqual(cfg.experiment.tasks, ["validation"])

    def test_inference_profile_composes_and_cli_only_supplies_user_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / "model.ckpt"
            checkpoint.touch()
            result = subprocess.run(
                [sys.executable, str(ROOT / "tools/run.py"), "--dataset", "realestate10k",
                 "--mode", "infer", "--data-root", temp, "--checkpoint", str(checkpoint),
                 "--output-dir", str(Path(temp) / "output"), "--dry-run"],
                check=True, capture_output=True, text=True,
            )
        overrides = json.loads(result.stdout)["overrides"]
        self.assertIn("recipe_common=inference", overrides)
        self.assertIn("recipe=realestate10k_infer", overrides)
        self.assertNotIn("@diffusion/continuous", overrides)
        self.assertNotIn("+algorithm.vggt_input_window=10", overrides)
        self.assertNotIn("+algorithm.mask_memory_external_conditions=false", overrides)


if __name__ == "__main__":
    unittest.main()
