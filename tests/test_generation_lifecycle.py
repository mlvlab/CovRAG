"""Lifecycle checks independent of optional geometry weights and large models."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch


def method(name):
    source = Path(__file__).resolve().parents[1] / 'algorithms/dfot/dfot_video.py'
    cls = next(n for n in ast.parse(source.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == 'DFoTVideo')
    node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = {'torch': torch}
    tree = ast.Module(body=[ast.ImportFrom(module='__future__',
        names=[ast.alias(name='annotations')], level=0), node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(tree), str(source), 'exec'), namespace)
    return namespace[name]


class GenerationLifecycleTests(unittest.TestCase):
    def test_validation_end_resets_state_without_benchmark_models(self):
        def unavailable_metric(_):
            raise RuntimeError('Benchmark models must not be called by validation')
        model = SimpleNamespace(generator=object(), num_logged_videos=3,
            is_latent_diffusion=False, tasks=['prediction'],
            trainer=SimpleNamespace(sanity_checking=False),
            _metrics=unavailable_metric, log_dict=lambda *a, **k: None)
        method('on_validation_epoch_end')(model)
        self.assertIsNone(model.generator)
        self.assertEqual(model.num_logged_videos, 0)

    def test_pixel_batch_preserves_explicit_masks(self):
        videos = torch.arange(6.).reshape(1, 2, 3, 1, 1)
        masks = torch.tensor([[True, False]])
        model = SimpleNamespace(device=torch.device('cpu'),
            is_latent_diffusion=False, is_latent_video_vae=False,
            _normalize_x=lambda value: (value - 0.5) / 0.5)
        xs, cond, actual_masks, gt = method('on_after_batch_transfer')(
            model, {'videos': videos, 'masks': masks}, 0)
        self.assertTrue(torch.equal(xs, 2 * videos - 1))
        self.assertTrue(torch.equal(actual_masks, masks))
        self.assertIsNone(cond)
        self.assertIsNone(gt)


if __name__ == '__main__':
    unittest.main()
