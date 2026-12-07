"""Check real retrieval-video pixels at the external W&B encoding boundary."""

import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from utils import logging_utils


class CapturedVideo:
    """Replace only external W&B encoding; retain the emitted image payload."""

    def __init__(self, data, fps, caption):
        self.data = np.array(data, copy=True)
        self.fps = fps
        self.caption = caption


class RecordingLogger:
    def __init__(self, directory):
        self.dir = directory
        self.records = []

    def log(self, record):
        self.records.append(record)


def flat_frames(values):
    return np.stack([np.full((3, 8, 8), value, dtype=np.uint8) for value in values])


def expected_bordered_frame(value, width):
    # Hand-written 8x8 edge masks, independent of production slicing.
    rows = {
        1: ["11111111", "10000001", "10000001", "10000001",
            "10000001", "10000001", "10000001", "11111111"],
        2: ["11111111", "11111111", "11000011", "11000011",
            "11000011", "11000011", "11111111", "11111111"],
    }[width]
    mask = np.array([[char == "1" for char in row] for row in rows])
    frame = np.full((3, 8, 8), value, dtype=np.uint8)
    frame[:, mask] = np.array([255, 0, 0], dtype=np.uint8)[:, None]
    return frame


class RetrievalVideoBorderTests(unittest.TestCase):
    def emit(self, *, concat_gt=False, vis_n_context=None, **options):
        generated = torch.tensor([0.2, 0.4, 0.6]).view(1, 3, 1, 1, 1)
        generated = generated.expand(1, 3, 3, 8, 8).clone()
        ground_truth = torch.tensor([0.8, 0.6, 0.4]).view(1, 3, 1, 1, 1)
        ground_truth = ground_truth.expand(1, 3, 3, 8, 8).clone()
        with tempfile.TemporaryDirectory() as directory:
            logger = RecordingLogger(directory)
            # Keep real visualization and GIF writers. Only W&B's external
            # encoding boundary is replaced, not any image-processing logic.
            with patch.object(logging_utils.wandb, "Video", CapturedVideo):
                logging_utils.log_video_with_retrieval_info(
                    generated,
                    ground_truth,
                    namespace="prediction_vis",
                    context_frames=1,
                    logger=logger,
                    concat_gt=concat_gt,
                    vis_n_context=vis_n_context,
                    **options,
                )
            return logger.records[0]["prediction_vis/video_0000"].data

    def test_zero_width_keeps_every_prediction_pixel_without_cropping(self):
        # A nonzero clamp, or unguarded -0: slice, corrupts these full frames.
        for vis_n_context in (None, 1):
            with self.subTest(vis_n_context=vis_n_context):
                actual = self.emit(gt_border_width=0, vis_n_context=vis_n_context)
                np.testing.assert_array_equal(actual, flat_frames([204, 102, 153]))

    def test_zero_width_keeps_prediction_and_all_concatenated_gt_pixels(self):
        for vis_n_context in (None, 1):
            with self.subTest(vis_n_context=vis_n_context):
                actual = self.emit(
                    gt_border_width=0, concat_gt=True, vis_n_context=vis_n_context
                )
                expected = np.concatenate(
                    [flat_frames([204, 102, 153]), flat_frames([204, 153, 102])],
                    axis=-1,
                )
                np.testing.assert_array_equal(actual, expected)

    def test_default_two_pixel_border_preserves_prediction_and_gt_behavior(self):
        for concat_gt in (False, True):
            for vis_n_context in (None, 1):
                with self.subTest(concat_gt=concat_gt, vis_n_context=vis_n_context):
                    actual = self.emit(concat_gt=concat_gt, vis_n_context=vis_n_context)
                    expected = flat_frames([204, 102, 153])
                    expected[0] = expected_bordered_frame(204, 2)
                    if concat_gt:
                        expected_gt = flat_frames([204, 153, 102])
                        expected_gt[0] = expected_bordered_frame(204, 2)
                        if vis_n_context is None:
                            expected_gt[1] = expected_bordered_frame(153, 2)
                            expected_gt[2] = expected_bordered_frame(102, 2)
                        expected = np.concatenate([expected, expected_gt], axis=-1)
                    np.testing.assert_array_equal(actual, expected)

    def test_explicit_positive_width_still_controls_edge_thickness(self):
        actual = self.emit(gt_border_width=1)
        expected = flat_frames([204, 102, 153])
        expected[0] = expected_bordered_frame(204, 1)
        np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
