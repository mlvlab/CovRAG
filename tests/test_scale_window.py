"""Exercise real cache/scale code, replacing only costly VGGT predictions.

The AST loader avoids eager imports/model downloads of unrelated backends.
"""
import ast
import inspect
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from einops import rearrange


SOURCE = Path(__file__).resolve().parents[1] / "algorithms/dfot/retrieval.py"
tree = ast.parse(SOURCE.read_text())
names = {"CoverageMaximizationRetrieval", "w2cs_to_c2ws", "cond_to_c2ws",
         "relative_cam2world", "get_scale_factor"}
module = ast.Module(body=[n for n in tree.body if getattr(n, "name", "") in names], type_ignores=[])
scope = dict(torch=torch, nn=torch.nn, np=np, rearrange=rearrange, Path=Path, json=json)
exec(compile(module, str(SOURCE), "exec"), scope)
Coverage = scope["CoverageMaximizationRetrieval"]


def make_model():
    model = Coverage.__new__(Coverage)
    torch.nn.Module.__init__(model)
    model.scale_trace_path = None
    model.scale_factor = None
    model.cached_until = 0
    model.vggt_input_window = 10
    model.context_window = 2
    model.memory_condition_length = 2
    for key, shape in {"depth_map": (20, 2, 2, 1), "depth_conf": (20, 2, 2),
                       "vggt_intrinsic": (20, 3, 3), "vggt_c2ws": (20, 4, 4)}.items():
        model.register_buffer(key, torch.full(shape, float("nan")))

    def predictions(frames):
        n = frames.shape[1]
        token = int(frames.max().item()) + 1
        extrinsic = torch.eye(4).repeat(n, 1, 1)[:, :3]
        # GT centers lie at x=i; VGGT centers lie at x=i*token.
        extrinsic[:, 0, 3] = -torch.arange(n) * token
        return (torch.full((n, 2, 2, 1), float(token)), extrinsic,
                torch.full((n, 3, 3), float(token + 100)),
                torch.full((n, 2, 2), float(token + 200)))
    model.get_depth_map = predictions
    return model


FRAMES = torch.arange(20).float().reshape(1, 20, 1, 1, 1).expand(-1, -1, 3, 2, 2)
extrinsic = torch.eye(4).repeat(20, 1, 1)[:, :3]
extrinsic[:, 0, 3] = -torch.arange(20)
CONDS = torch.cat((torch.ones(20, 4), extrinsic.flatten(1)), 1).unsqueeze(0)


def step(model, token):
    return model(FRAMES[:, :token], CONDS, token, cache_only=True)


class ScaleWindowTests(unittest.TestCase):
    def test_progressive_scale_updates_through_ten_not_eleven(self):
        m = make_model()
        observed = []
        for t in range(5, 13):
            step(m, t)
            observed.append(m.scale_factor)
        self.assertEqual(observed, [5, 6, 7, 8, 9, 10, 10, 10])

    def test_progressive_rewrites_all_four_caches_then_appends(self):
        m = make_model()
        for t in range(5, 11):
            step(m, t)
            self.assertTrue(torch.all(m.depth_map[:t] == t))
            self.assertTrue(torch.all(m.depth_conf[:t] == t + 200))
            self.assertTrue(torch.all(m.vggt_intrinsic[:t] == t + 100))
            torch.testing.assert_close(m.vggt_c2ws[:t, 0, 3], torch.arange(t).float() * t)
        frozen = {k: getattr(m, k)[:10].clone() for k in
                  ("depth_map", "depth_conf", "vggt_intrinsic", "vggt_c2ws")}
        for t in (11, 12):
            step(m, t)
            for k, value in frozen.items():
                self.assertTrue(torch.equal(getattr(m, k)[:10], value), k)
            self.assertEqual(m.depth_map[t - 1, 0, 0, 0], t)
            self.assertEqual(m.vggt_c2ws[t - 1, 0, 3], (t - 1) * 10)

    def test_new_rollout_at_five_resets_previous_scale(self):
        m = make_model()
        for t in range(5, 13):
            step(m, t)
        step(m, 5)
        self.assertEqual(m.cached_until, 5)
        self.assertEqual(m.scale_factor, 5)
        self.assertTrue(torch.all(m.depth_map[:5] == 5))

    def test_trace_exposes_update_boundaries(self):
        m = make_model()
        with tempfile.TemporaryDirectory() as directory:
            m.scale_trace_path = str(Path(directory) / "trace.jsonl")
            for t in range(5, 13):
                step(m, t)
            trace = Path(m.scale_trace_path)
            self.assertTrue(trace.exists())
            rows = [json.loads(line) for line in trace.read_text().splitlines()]
        self.assertEqual([r["curr_token"] for r in rows if r["scale_updated"]], list(range(5, 11)))
        self.assertEqual([r["cache_update_start"] for r in rows], [0, 0, 0, 0, 0, 0, 10, 11])


if __name__ == "__main__":
    unittest.main()
