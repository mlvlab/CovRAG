"""Check reference-pose conversion during inference."""
from types import SimpleNamespace
import unittest

import torch
from lightning.pytorch import LightningModule

from algorithms.dfot.dfot_video_pose import DFoTVideoPose


class MemoryPosePathTests(unittest.TestCase):
    def model(self):
        # Avoid allocating the large backbone; keep real inherited pose paths.
        model = DFoTVideoPose.__new__(DFoTVideoPose)
        LightningModule.__init__(model)
        model.x_shape = [3, 2, 2]
        model.cfg = SimpleNamespace(max_frames=8, n_frames=8,
                                    logging=SimpleNamespace())
        model.memory_condition_length = 2
        return model

    def poses(self):
        extrinsics = torch.eye(4)[:3].expand(1, 8, 3, 4).clone()
        extrinsics[0, :, 0, 3] = torch.arange(8.)
        intrinsics = torch.tensor([1., 1., .5, .5]).expand(1, 8, 4)
        return torch.cat([intrinsics, extrinsics.flatten(-2)], dim=-1)

    def check_groups(self, converted, count):
        self.assertEqual(converted.shape, (1, count * 3, 6, 2, 2))
        self.assertTrue(torch.isfinite(converted).all())
        # Each group is normalized to its main frame, hence zero ray moments
        # for that frame. Reference moments must not all be zero.
        torch.testing.assert_close(converted[:, ::3, 3:], torch.zeros_like(converted[:, ::3, 3:]))
        self.assertGreater(converted[:, 1::3, 3:].abs().sum().item(), 0)

    def test_rollout_groups_main_and_reference_poses(self):
        model = self.model()
        result = model._prepare_conditions(2, 2, self.poses(), h=4)
        self.check_groups(result, 4)


if __name__ == '__main__':
    unittest.main()
