"""The release exposes the RealEstate10K and DL3DV10K inference datasets."""

import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class ScopedRuntimeTests(unittest.TestCase):
    def test_generation_registry_exposes_only_scoped_recipes(self):
        from experiments import exp_registry
        from experiments.video_generation import VideoGenerationExperiment

        self.assertEqual(set(exp_registry), {"video_generation"})
        self.assertEqual(
            set(VideoGenerationExperiment.compatible_algorithms),
            {"dfot_video_pose"},
        )
        self.assertEqual(
            set(VideoGenerationExperiment.compatible_datasets),
            {"realestate10k", "dl3dv"},
        )

    def test_import_does_not_load_retired_benchmarks_or_datasets(self):
        code = (
            "import sys; import experiments; "
            "from datasets.video import RealEstate10KAdvancedVideoDataset; "
            "forbidden = ('algorithms.common.metrics', 'algorithms.vae', "
            "'datasets.video.minecraft', 'datasets.video.kinetics_600'); "
            "assert not [name for name in sys.modules "
            "if name.startswith(forbidden)], "
            "[name for name in sys.modules if name.startswith(forbidden)]"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
