"""Evaluation order and manifest rows must stay consistent across runs."""
import contextlib
import io
import json
from pathlib import Path
import random
import tempfile
import unittest

from omegaconf import OmegaConf
import torch

from datasets.video.base_video import BaseAdvancedVideoDataset
from datasets.video.realestate10k import RealEstate10KAdvancedVideoDataset


class InMemoryVideos(BaseAdvancedVideoDataset):
    """Keep production indexing/loading flow; replace only disk video I/O."""

    def _should_download(self):
        return False

    def download_dataset(self):
        raise AssertionError("No download needed")

    def load_metadata(self):
        return [{"video_paths": f"scene{i}", "video_pts": torch.arange(4),
                 "video_fps": 1, "identity": i} for i in range(4)]

    def build_transform(self):
        return lambda video: video

    def load_video(self, metadata, start_frame, end_frame=None):
        values = torch.arange(start_frame, end_frame) + 100 * metadata["identity"]
        return values.reshape(-1, 1, 1, 1)

    def load_cond(self, metadata, start_frame, end_frame):
        raise AssertionError("This fixture has no external conditions")


class DatasetOrderTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "metadata").mkdir()
        state = random.getstate()
        self.addCleanup(random.setstate, state)

    def dataset(self, split="validation", epoch=None, **options):
        config = dict(
            save_dir=str(self.root), resolution=1, subdataset_size=None,
            external_cond_dim=0, external_cond_stack=False, frame_skip=1,
            max_frames=3, n_frames=3, filter_min_len=None, num_eval_videos=None)
        config.update(options)
        cfg = OmegaConf.create(config)
        with contextlib.redirect_stdout(io.StringIO()):
            return InMemoryVideos(cfg, split, current_epoch=epoch)

    def first_pixels(self, dataset):
        with contextlib.redirect_stdout(io.StringIO()):
            loader = torch.utils.data.DataLoader(dataset, batch_size=1, num_workers=0)
            return [batch["videos"][0, 0, 0, 0, 0].item() for batch in loader]

    def test_fixed_validation_follows_metadata_order(self):
        for split in ("validation", "test"):
            for cap, expected in ((None, [0, 100, 200, 300]), (2, [0, 100]),
                                  (8, [0, 100, 200, 300])):
                with self.subTest(split=split, cap=cap):
                    ds = self.dataset(split, fixed_validation=True, num_eval_videos=cap)
                    self.assertEqual(len(ds), len(expected))
                    self.assertEqual(self.first_pixels(ds), expected)

    def test_shuffled_evaluation_keeps_deterministic_order_and_clip_selection(self):
        for split in ("validation", "test"):
            for cap, expected in ((None, [200, 1, 201, 100, 0, 101, 301, 300]),
                                  (2, [1, 200]), (8, [1, 200, 101, 301])):
                with self.subTest(split=split, cap=cap):
                    ds = self.dataset(split, num_eval_videos=cap)
                    self.assertEqual(len(ds), len(expected))
                    self.assertEqual(self.first_pixels(ds), expected)
                    repeated = self.dataset(split, num_eval_videos=cap)
                    self.assertEqual(self.first_pixels(repeated), expected)

    def test_manifest_preserves_repeated_video_rows_and_ignores_cap(self):
        path = self.root / "manifest.json"
        with path.open("w") as stream:
            json.dump({"samples": [
                {"original_video_idx": v, "start_frame_index": s}
                for v, s in ((2, 1), (0, 0), (2, 0), (1, 1))]}, stream)
        expected = [201, 0, 200, 101]
        ds = self.dataset(fixed_validation=True,
                          fixed_validation_manifest=str(path), num_eval_videos=1)
        self.assertEqual(len(ds), len(expected))
        self.assertEqual(self.first_pixels(ds), expected)
        self.assertEqual([ds.get_fixed_validation_sample(i)["sample_idx"] for i in range(len(ds))],
                         list(range(len(expected))))

    def test_training_split_is_unavailable(self):
        with self.assertRaisesRegex(ValueError, 'validation and test'):
            self.dataset(split='training')

    def test_partial_re10k_keeps_full_clip_order_and_start_frames(self):
        videos = self.root / "test_256"
        poses = self.root / "test_poses"
        videos.mkdir()
        poses.mkdir()
        paths = [videos / f"scene{i}.mp4" for i in range(4)]
        for path in paths:
            path.touch()
            (poses / f"{path.stem}.pt").touch()
        torch.save({"video_paths": paths, "video_pts": [torch.arange(12)] * 4,
                    "video_fps": [10] * 4}, self.root / "metadata/test.pt")
        cfg = OmegaConf.create(dict(save_dir=str(self.root), resolution=256, frame_skip=1,
            n_frames=3, max_frames=3, maximize_training_data=False, augmentation={},
            subdataset_size=None, external_cond_dim=16, external_cond_stack=False,
            filter_min_len=None, num_eval_videos=4))
        with contextlib.redirect_stdout(io.StringIO()):
            full = RealEstate10KAdvancedVideoDataset(cfg, "validation")
            order = [full.get_clip_location(i) for i in range(len(full))]
            paths[order[0][0]].unlink()
            (poses / f"{paths[order[1][0]].stem}.pt").unlink()
            subset = RealEstate10KAdvancedVideoDataset(cfg, "validation")
            self.assertEqual([subset.get_clip_location(i) for i in range(len(subset))], order[2:])
            cfg.num_eval_videos = 1
            limited = RealEstate10KAdvancedVideoDataset(cfg, "validation")
            self.assertEqual(len(limited), 1)
            self.assertEqual(limited.get_clip_location(0), order[2])


if __name__ == "__main__":
    unittest.main()
