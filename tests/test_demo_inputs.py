import tempfile
import unittest
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image
import torch

from datasets.video.utils.transform import VideoTransform
from tools.demo import load_scene


class DemoInputTests(unittest.TestCase):
    def test_one_image_observation(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = np.arange(12 * 12 * 3, dtype=np.uint8).reshape(12, 12, 3)
            Image.fromarray(source).save(folder / 'scene_01.png')
            trajectory = np.ones((41, 16), dtype=np.float32)
            np.save(folder / 'scene_01.npy', trajectory)
            observations, poses = load_scene(folder, 'scene_01', 41, 12, 1)
            self.assertTrue(torch.equal(observations[0], torch.from_numpy(source).permute(2, 0, 1).float() / 255))
            self.assertTrue(torch.equal(poses, torch.from_numpy(trajectory)))

    def test_lossless_video_prefix_and_native_aspect_ratio(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            rgb = np.random.default_rng(7).integers(0, 256, (4, 12, 18, 3), dtype=np.uint8)
            imageio.mimwrite(folder / 'scene_01.mp4', rgb, fps=5, codec='libx264rgb',
                             pixelformat='rgb24', macro_block_size=1, output_params=['-crf', '0'])
            np.save(folder / 'scene_01.npy', np.ones((6, 16), dtype=np.float32))
            observations, _ = load_scene(folder, 'scene_01', 6, 12, 4)
            expected = VideoTransform((12, 12))(torch.from_numpy(rgb).permute(0, 3, 1, 2).float() / 255)
            self.assertTrue(torch.equal(expected, observations))
            for wrong_count in (2, 5):
                with self.assertRaisesRegex(ValueError, 'frames'):
                    load_scene(folder, 'scene_01', 6, 12, wrong_count)


if __name__ == '__main__':
    unittest.main()
