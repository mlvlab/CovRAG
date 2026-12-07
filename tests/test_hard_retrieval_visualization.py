"""Characterize the retained hard-depth retrieval visualization pixels."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from utils import logging_utils


def hard_depth_fixture():
    generated = torch.stack(
        [torch.full((3, 16, 16), 0.2), torch.full((3, 16, 16), 0.6)], dim=0
    ).unsqueeze(0)
    ground_truth = torch.full_like(generated, 0.8)
    context = np.stack(
        [np.full((3, 16, 16), 0.1), np.full((3, 16, 16), 0.3)], axis=0
    )
    retrieved = np.stack(
        [np.full((3, 16, 16), 0.4), np.full((3, 16, 16), 0.7)], axis=0
    )
    ctx_mask = np.zeros((1, 3, 8, 8), dtype=np.float32)
    ctx_mask[:, :, 1:4, 1:4] = 1.0
    history = np.zeros((2, 3, 8, 8), dtype=np.float32)
    history[0, :, 3:6, 3:6] = 1.0
    history[1, :, 5:8, 5:8] = 1.0
    info = {
        "0": {
            "coverage_vis_mode": "hard",
            "ctx_frames": context,
            "ctx_indices": [[2, 4]],
            "retrieved_frames": retrieved,
            "retrieved_indices": [[7, 9]],
            "best_gains": [[0.25, 0.5]],
            "ctx_coverage_mask": ctx_mask,
            "retrieved_coverage_masks": history,
        }
    }
    return generated, ground_truth, info


class HardRetrievalVisualizationTests(unittest.TestCase):
    def test_full_and_raw_pixels_match_hard_depth_snapshot(self):
        generated, _, info = hard_depth_fixture()
        full, raw = logging_utils.custom_video_visualization(generated, info)
        self.assertEqual(full.shape, (1, 2, 3, 32, 96))
        self.assertEqual(raw.shape, (1, 2, 3, 16, 16))
        self.assertEqual(hashlib.sha256(full.tobytes()).hexdigest(), "31b7ac9bf5372e753ce84de6be98801465f88da6cbc7d07d3f52e85a18afee0f")
        self.assertEqual(hashlib.sha256(raw.tobytes()).hexdigest(), "f3680218ba0a3d91612df19afbb445632403e936906e80b6e6c8a1b5c88d7839")

    def test_logging_keeps_full_raw_and_ground_truth_media(self):
        generated, ground_truth, info = hard_depth_fixture()

        class RecordingLogger:
            def __init__(self, directory):
                self.dir = directory
                self.records = []

            def log(self, record):
                self.records.append(record)

        with tempfile.TemporaryDirectory() as directory:
            logger = RecordingLogger(directory)
            with patch.object(logging_utils.wandb, "Video", lambda data, **_: np.array(data, copy=True)):
                with patch.object(logging_utils.wandb, "save"):
                    logging_utils.log_video_with_retrieval_info(
                        generated.clone(), ground_truth, logger=logger,
                        namespace="prediction_vis", context_frames=1,
                        retrieval_info_dict=info, gt_border_width=0,
                        concat_gt=True,
                    )
            media = logger.records[0]["prediction_vis/video_0000"]
            self.assertEqual(media.shape, (2, 3, 16, 32))
            self.assertTrue((Path(directory) / "media/videos/full_video/video_0000_full.gif").is_file())
            self.assertTrue((Path(directory) / "media/videos/raw_video/video_0000.gif").is_file())


if __name__ == "__main__":
    unittest.main()
