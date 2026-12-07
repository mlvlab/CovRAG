import importlib
from types import SimpleNamespace
import unittest
import math

import torch


class BackboneScopeTests(unittest.TestCase):
    def test_shared_positional_embedding_retains_pixel_model_values(self):
        cls = importlib.import_module(
            'algorithms.dfot.backbones.modules.positional_embeddings'
        ).SinusoidalPositionalEmbedding
        embedding = cls(embed_dim=4, shape=(2,))
        actual = embedding(torch.zeros(1, 2, 4))
        expected = torch.tensor([[[0, 0, 1, 1],
            [math.sin(1), math.sin(.01), math.cos(1), math.cos(.01)]]])
        torch.testing.assert_close(actual, expected)
        self.assertEqual(list(embedding.state_dict()), [])

    def test_unsupported_backbone_has_actionable_error(self):
        from algorithms.dfot.diffusion.discrete_diffusion import DiscreteDiffusion
        holder = SimpleNamespace(backbone_cfg=SimpleNamespace(name='unsupported'))
        with self.assertRaisesRegex(ValueError, 'u_vit3d_pose'):
            DiscreteDiffusion._build_model(holder)


if __name__ == '__main__':
    unittest.main()
