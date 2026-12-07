"""Continuous-time model predictions on the discrete sampling schedule."""
import torch

from .discrete_diffusion import DiscreteDiffusion, ModelPrediction


class ContinuousDiffusion(DiscreteDiffusion):
    def __init__(self, cfg, backbone_cfg, x_shape, max_tokens, external_cond_dim):
        super().__init__(cfg, backbone_cfg, x_shape, max_tokens, external_cond_dim)
        self.precond_scale = cfg.precond_scale

    def model_predictions(self, x, k, external_cond=None, external_cond_mask=None, input_pose_condition=None):
        model_output = self.model(
            x, self.precond_scale * self.logsnr[k], external_cond, external_cond_mask, input_pose_condition
        )

        if self.objective == "pred_noise":
            pred_noise = torch.clamp(model_output, -self.clip_noise, self.clip_noise)
            x_start = self.predict_start_from_noise(x, k, pred_noise)

        elif self.objective == "pred_x0":
            x_start = model_output
            pred_noise = self.predict_noise_from_start(x, k, x_start)

        elif self.objective == "pred_v":
            v = model_output
            x_start = self.predict_start_from_v(x, k, v)
            pred_noise = self.predict_noise_from_v(x, k, v)

        model_pred = ModelPrediction(pred_noise, x_start, model_output)

        return model_pred
