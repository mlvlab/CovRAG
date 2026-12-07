import unittest
from types import SimpleNamespace
import numpy as np
import torch
from algorithms.dfot.dfot_video import DFoTVideo


class ObservedPrefixTests(unittest.TestCase):
    def rollout(self, n_observed):
        initial = 2 if n_observed > 1 else 1
        length = n_observed + 6
        seen = []
        sampled = []
        observations = torch.arange(n_observed, dtype=torch.float32).reshape(1, -1, 1, 1, 1)
        poses = torch.arange(length).reshape(1, -1, 1)
        def retrieve(video, cond, token, *, target_span, cache_only=False):
            self.assertEqual(video.shape[1], token)
            torch.testing.assert_close(video[:, :min(token, n_observed)], observations[:, :token])
            seen.append((token, cache_only))
            return np.array([[0, 0]]), None, None, np.zeros((1, 2))

        def sample(batch_size, *, context, context_mask, conditions, **kwargs):
            target = context_mask[0] == 0
            sampled.extend(conditions[0,target,0].tolist())
            self.assertEqual(context[0,-2:].flatten().tolist(), [0., 0.])
            result = context.clone()
            result[:, target] = -1
            return result, None

        model = SimpleNamespace(max_tokens=8, memory_condition_length=2,
            use_causal_mask=False, chunk_size=1, x_shape=[1,1,1], device=torch.device('cpu'),
            sampling_timesteps=1, save_retrieval_info=False, retrieval_model_name='coverage_maximization',
            retrieval_model=retrieve, _sample_sequence=sample, _unnormalize_x=lambda x: x,
            _prepare_conditions=lambda *args: None)
        prefix = observations if n_observed > initial else None
        result, _, _ = DFoTVideo._predict_sequence(model, observations[:,:initial],
            length=length, conditions=poses, sliding_context_len=2, observed_prefix=prefix)
        torch.testing.assert_close(result[:, :n_observed], observations)
        self.assertTrue((result[:, n_observed:] == -1).all())
        self.assertEqual(sampled, list(range(n_observed,length)))
        return seen

    def test_dl3dv_warms_cache_then_generates(self):
        calls = self.rollout(200)
        self.assertEqual([t for t, cached in calls if cached], list(range(5,200)))
        self.assertEqual([t for t, cached in calls if not cached], [200,204])

    def test_re10k_starts_generating_after_first_image(self):
        calls = self.rollout(1)
        self.assertEqual(calls, [(1, False),(6,False)])
