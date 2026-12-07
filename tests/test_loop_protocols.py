"""Release trajectory scope; frame, pose and validity ordering must stay aligned."""
import contextlib
import io
from pathlib import Path
import random
import tempfile
import unittest

from omegaconf import OmegaConf
import torch

from datasets.video.base_video import BaseAdvancedVideoDataset


class IndexedVideo(BaseAdvancedVideoDataset):
    def _should_download(self):
        return False

    def download_dataset(self):
        raise AssertionError('No download needed')

    def load_metadata(self):
        return [dict(video_paths='clip', video_pts=torch.arange(256), video_fps=1)]

    def build_transform(self):
        return lambda video: video

    def load_video(self, metadata, start_frame, end_frame=None):
        return torch.arange(start_frame, end_frame).reshape(-1, 1, 1, 1)

    def load_cond(self, metadata, start_frame, end_frame):
        return torch.arange(start_frame, end_frame).reshape(-1, 1)

    def _process_external_cond(self, cond):
        return cond[::self.frame_skip]


class LoopProtocolTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / 'metadata').mkdir()
        state = random.getstate()
        self.addCleanup(random.setstate, state)

    def dataset(self, **overrides):
        settings = dict(save_dir=str(self.root), resolution=1, subdataset_size=None,
            external_cond_dim=1, external_cond_stack=False, frame_skip=5,
            max_frames=8, n_frames=41, filter_min_len=None, num_eval_videos=None,
            fixed_validation=True, fixed_validation_start_frame=7,
            loop_closing_augmentation=True)
        settings.update(overrides)
        return IndexedVideo(OmegaConf.create(settings), 'validation')

    def test_v1_v2_keep_frame_pose_and_validity_order(self):
        for count in (8, 41):
            for version in (1, 2):
                with self.subTest(count=count, version=version), contextlib.redirect_stdout(io.StringIO()):
                    data = self.dataset(n_frames=count, loop_closing_augmentation_version=version)
                    item = data[0]
                    even = list(range(0, count, 2))
                    odd = list(range(1, count, 2))
                    order = even[::-1] + odd if version == 1 else even + odd[::-1]
                    expected = torch.tensor([7 + 5 * i for i in order])
                    torch.testing.assert_close(item['videos'].flatten(), expected)
                    torch.testing.assert_close(item['conds'].flatten(), expected)
                    self.assertTrue(item['nonterminal'].all())
                    self.assertEqual(item['nonterminal'].numel(), count)

    def test_disabled_loop_keeps_chronological_frames(self):
        with contextlib.redirect_stdout(io.StringIO()):
            item = self.dataset(loop_closing_augmentation=False)[0]
        torch.testing.assert_close(item['videos'].flatten(), torch.arange(41) * 5 + 7)

    def test_retired_loop_versions_fail_explicitly(self):
        for version in (0, 3, 4, 5, 6):
            with self.subTest(version=version), self.assertRaisesRegex(ValueError, '1.*2'):
                self.dataset(loop_closing_augmentation_version=version)

    def test_retired_pose_overrides_do_not_silently_change_input(self):
        for option in ('reverse_augmentation', 'inplace_rotate_augmentation', 'custom_augmentation'):
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, option):
                self.dataset(**{option: True})


if __name__ == '__main__':
    unittest.main()
