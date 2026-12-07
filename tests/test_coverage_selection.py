"""CPU characterization of the production depth-coverage greedy path."""
import ast
from pathlib import Path
import unittest

import numpy as np
import torch
from einops import rearrange


SOURCE = Path(__file__).resolve().parents[1] / "algorithms/dfot/retrieval.py"
tree = ast.parse(SOURCE.read_text())
names = {"CoverageMaximizationRetrieval", "w2cs_to_c2ws", "cond_to_c2ws",
         "relative_cam2world", "get_scale_factor"}
module = ast.Module(body=[node for node in tree.body
                          if getattr(node, "name", "") in names], type_ignores=[])


class _VGGTStub(torch.nn.Module):
    """Avoid loading external weights; geometry and selection stay real."""


scope = dict(torch=torch, nn=torch.nn, np=np, rearrange=rearrange,
             Path=Path, load_vggt=_VGGTStub)
exec(compile(module, str(SOURCE), "exec"), scope)
Coverage = scope["CoverageMaximizationRetrieval"]


def _fixture(context_full=False, use_default_window=False):
    window_arg = {} if use_default_window else {
        "vggt_input_window": 10, "coverage_gain_threshold": 0}
    model = Coverage(device="cpu", dtype=torch.float32, max_len=12,
                     context_window=2, memory_condition_length=2, **window_arg)
    model.depth_map = torch.empty(12, 2, 2, 1)
    model.depth_conf = torch.empty(12, 2, 2)

    def predictions(frames):
        n = frames.shape[1]
        extrinsic = torch.eye(4).repeat(n, 1, 1)[:, :3]
        extrinsic[:, 0, 3] = -torch.arange(n, dtype=torch.float32) * n
        return (torch.ones(n, 2, 2, 1), extrinsic,
                torch.eye(3).repeat(n, 1, 1), torch.ones(n, 2, 2))

    model.get_depth_map = predictions
    ctx = torch.ones(2, 2) if context_full else torch.zeros(2, 2)
    model.get_context_coverage = lambda **kwargs: (ctx.clone(), torch.eye(3)[None], None)
    masks = {0: [[1, 0], [0, 0]],
             1: [[1, 1], [0, 0]],
             2: [[0, 0], [1, 1]]}

    def history_coverage(tgt_idx, history_idx, vggt_tgt_c2w, vggt_tgt_intrinsic):
        return torch.tensor(masks[history_idx], dtype=torch.float32), None

    model.get_history_coverage = history_coverage
    frames = torch.arange(12).float().reshape(1, 12, 1, 1, 1).expand(-1, -1, 3, 2, 2)
    extrinsic = torch.eye(4).repeat(12, 1, 1)[:, :3]
    extrinsic[:, 0, 3] = -torch.arange(12)
    cond = torch.cat((torch.ones(12, 4), extrinsic.flatten(1)), 1)[None]
    return model, frames, cond


class CoverageSelectionTests(unittest.TestCase):
    def test_default_constructor_uses_supported_progressive_window(self):
        model, frames, cond = _fixture(use_default_window=True)
        for token in (5, 6, 7, 8, 9, 10, 11):
            model(frames[:, :token], cond, token, cache_only=True)
        self.assertEqual(model.scale_factor, 10)
        self.assertEqual(model.cached_until, 11)

    def test_greedy_tie_break_and_cumulative_coverage(self):
        model, frames, cond = _fixture()
        indices, context_mask, retrieved_masks, gains = model(
            frames[:, :5], cond, 5, target_span=1)
        np.testing.assert_array_equal(indices, [[1, 2]])
        np.testing.assert_array_equal(gains, [[2, 2]])
        self.assertEqual(context_mask.shape, (1, 3, 2, 2))
        self.assertEqual(retrieved_masks.shape, (2, 3, 2, 2))

    def test_zero_gain_falls_back_to_recent_context(self):
        model, frames, cond = _fixture(context_full=True)
        indices, _, retrieved_masks, gains = model(frames[:, :5], cond, 5)
        np.testing.assert_array_equal(indices, [[3, 4]])
        np.testing.assert_array_equal(gains, [[0, 0]])
        self.assertIsNone(retrieved_masks)

    def test_multitarget_gain_is_sum_over_targets(self):
        model, frames, cond = _fixture()
        indices, _, _, gains = model(frames[:, :5], cond, 5, target_span=2)
        np.testing.assert_array_equal(indices, [[1, 2]])
        np.testing.assert_array_equal(gains, [[4, 4]])

    def test_depth_projection_keeps_identity_view_coverage(self):
        model, _, _ = _fixture()
        depth = torch.ones(1, 3, 3, 1)
        intrinsic = torch.eye(3)[None]
        source_pose = torch.eye(4)[None]
        mask, z_buffer = model.compute_coverage(
            depth, intrinsic, source_pose, intrinsic[0], source_pose[0], H=3, W=3)
        torch.testing.assert_close(
            mask, torch.tensor([[1., 1., 0.], [1., 1., 0.], [0., 0., 0.]]))
        torch.testing.assert_close(z_buffer[:2, :2], torch.ones(2, 2))


if __name__ == "__main__":
    unittest.main()
