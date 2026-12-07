import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from utils.geometry_dependencies import load_vggt, pose_encoding_to_extri_intri


def w2cs_to_c2ws(extrinsic):
    '''
    extrinsic: [n, 3, 4]
    Returns:
        c2ws_mat: (n, 4, 4)
    '''
    w2c_mat = extrinsic
    w2c_mat_4x4 = torch.tile(torch.eye(4), (extrinsic.shape[0], 1, 1)).to(extrinsic.device)
    
    w2c_mat_4x4[:, :3, :] = w2c_mat

    # Disable autocast for numerical stability in matrix inversion
    with torch.amp.autocast('cuda', enabled=False):
        w2c_mat_4x4 = w2c_mat_4x4.float()
        return torch.linalg.inv(w2c_mat_4x4)

def cond_to_c2ws(cond):
    '''
    cond: (N, 16)
    '''
    _, RT = cond.split([4, 12], dim=-1)
    w2c_mat = rearrange(RT, "t (i j) -> t i j", i=3, j=4)

    w2c_mat_4x4 = torch.tile(torch.eye(4), (cond.shape[0], 1, 1)).to(cond.device)
    
    w2c_mat_4x4[:, :3, :] = w2c_mat

    # Disable autocast for numerical stability in matrix inversion
    with torch.amp.autocast('cuda', enabled=False):
        w2c_mat_4x4 = w2c_mat_4x4.float()
        return torch.linalg.inv(w2c_mat_4x4)


def relative_cam2world(cam2world: torch.Tensor) -> torch.Tensor:
    """
    Compute relative camera-to-world pose matrices
    w.r.t the first frame.

    Args:
        cam2world: [N, 4, 4] camera-to-world matrices

    Returns:
        rel_cam2world: [N, 4, 4] relative camera-to-world matrices
    """
    assert cam2world.ndim == 3 and cam2world.shape[1:] == (4, 4)
    
    # Disable autocast for numerical stability in matrix inversion
    with torch.amp.autocast('cuda', enabled=False):
        cam2world = cam2world.float()
        base_inv = torch.linalg.inv(cam2world[0])
        
        rel_cam2world = base_inv @ cam2world

    return rel_cam2world

def get_scale_factor(vggt_c2ws_norm: torch.Tensor, 
                    gt_c2ws_norm: torch.Tensor,
                    vggt_window_length: int) -> float:
    
    vggt_center = vggt_c2ws_norm[:, :3, 3]
    vggt_origin = vggt_center[0]
    vggt_scale = torch.linalg.norm(vggt_center - vggt_origin, dim=-1).sum()

    gt_center = gt_c2ws_norm[:vggt_window_length, :3, 3]
    gt_origin = gt_center[0]
    gt_scale = torch.linalg.norm(gt_center - gt_origin, dim=-1).sum()

    scale_factor = (vggt_scale / gt_scale).item()

    gt_to_vggt_c2ws_norm = gt_c2ws_norm.clone()
    gt_to_vggt_c2ws_norm[:, :3, 3] *= scale_factor

    return scale_factor, gt_to_vggt_c2ws_norm


class CoverageMaximizationRetrieval(nn.Module):
    def __init__(
        self,
        device,
        dtype,
        max_len: int,
        context_window: int,
        memory_condition_length: int,
        vggt_input_window: int = 10,
        coverage_gain_threshold: int = 0,
        scale_trace_path: str | None = None,
    ):
        super().__init__()
        self.scale_trace_path = scale_trace_path
        self.model = load_vggt().to(device)
        self.model.eval()
        self.dtype = dtype
        self.coverage_gain_threshold = coverage_gain_threshold
        self.last_selection_stats = None
        self.register_buffer('depth_map', torch.empty(max_len, 518, 518, 1, device=device))
        self.register_buffer('depth_conf', torch.empty(max_len, 518, 518, device=device))
        self.register_buffer('vggt_intrinsic', torch.empty(max_len, 3, 3, device=device))
        self.register_buffer('vggt_c2ws', torch.empty(max_len, 4, 4, device=device))
        self.scale_factor = None
        self.cached_until = 0
        self.vggt_input_window = vggt_input_window
        self.memory_condition_length = memory_condition_length
        self.context_window = context_window

    @torch.no_grad()
    def get_depth_map(self,
                    frames: torch.Tensor,
                    ):
        '''
        frames: (B, T, 3, H, W)
        cond: (B, T, 16)
        Returns:
            depth_map: (N, H, W, 1)
            vggt_extrinsic: (N, 4, 4)
            vggt_intrinsic: (N, 3, 3)
        '''

        frames = F.interpolate(frames[0], size=(518, 518), mode='bilinear', align_corners=False).unsqueeze(0)

        with torch.amp.autocast('cuda', dtype=self.dtype):
            aggregated_tokens_list, ps_idx = self.model.aggregator(frames)
        
        pose_enc = self.model.camera_head(aggregated_tokens_list)[-1]

        vggt_extrinsic, vggt_intrinsic = pose_encoding_to_extri_intri(pose_enc, frames.shape[-2:])

        vggt_depth_map, vggt_depth_conf = self.model.depth_head(aggregated_tokens_list, frames, ps_idx)

        return vggt_depth_map[0], vggt_extrinsic[0], vggt_intrinsic[0], vggt_depth_conf[0]

    def get_context_coverage(self, ctx_start_idx: int, ctx_end_idx: int, vggt_tgt_c2w: torch.Tensor):
        vggt_c2ws_norm = relative_cam2world(torch.cat([self.vggt_c2ws[ctx_start_idx:ctx_end_idx], vggt_tgt_c2w], dim=0)) # (context_length + 1, 4, 4)
        vggt_depth_map = self.depth_map[ctx_start_idx:ctx_end_idx] # (context_length, H, W, 1)
        vggt_intrinsic = self.vggt_intrinsic[ctx_start_idx:ctx_end_idx] # (context_length, 3, 3)
        mask, _ = self.compute_coverage(vggt_depth_map, vggt_intrinsic, vggt_c2ws_norm[:ctx_end_idx-ctx_start_idx], vggt_intrinsic[-1], vggt_c2ws_norm[-1])
        return mask, vggt_intrinsic[-1:], None

    def get_history_coverage(self, 
                             tgt_idx: int,
                             history_idx: int,
                             vggt_tgt_c2w: torch.Tensor,
                             vggt_tgt_intrinsic: torch.Tensor,
                             ):

        '''
        tgt_idx: int
        history_idx: int
        vggt_tgt_c2w: (1, 4, 4)
        vggt_tgt_intrinsic: (1, 3, 3)

        return:
            mask: (H, W)
        '''
        history_c2ws = self.vggt_c2ws[history_idx:history_idx+1] # (1, 4, 4)
        history_intrinsic = self.vggt_intrinsic[history_idx:history_idx+1] # (1, 3, 3)
        history_depth_map = self.depth_map[history_idx: history_idx+1] # (1, H, W, 1)

        mask, _ = self.compute_coverage(history_depth_map, history_intrinsic, history_c2ws, vggt_tgt_intrinsic[0], vggt_tgt_c2w[0])
        return mask, None
    
    def forward(self, 
                video_frames: torch.Tensor,
                cond: torch.Tensor,
                curr_token: int,
                target_span: int = 1,
                cache_only: bool = False,
    ):
        '''
        video_frames: (B, T, 3, H, W)
        cond: (B, N, 16)
        curr_token: int
        '''

        assert video_frames.shape[0] == cond.shape[0] == 1
        assert video_frames.shape[1] == curr_token
        self.last_selection_stats = None

        if curr_token < self.context_window:
            # New rollout starts from small curr_token; clear cache progress marker.
            self.cached_until = 0
            self.scale_factor = None
            random_idx = [i for i in range(curr_token)] + [0] * (self.memory_condition_length - curr_token)
            return np.array(random_idx).reshape(1, self.memory_condition_length), None, None, np.zeros_like(np.array(random_idx).reshape(1, self.memory_condition_length))

        tgt_idx = curr_token # to be generated
        ctx_start_idx = curr_token - self.context_window
        ctx_end_idx = curr_token
        history_start_idx = 0
        history_end_idx = curr_token - self.context_window
        vggt_start_idx = max(0, curr_token - self.vggt_input_window)
        vggt_end_idx = curr_token

        input_frames = video_frames[:, vggt_start_idx: vggt_end_idx, ...] # (1, vggt_input_window, 3, H, W)
        depth_map, vggt_extrinsic, vggt_intrinsic, depth_conf = self.get_depth_map(input_frames)

        # If token index goes backwards, assume a new rollout and restart cache tracking.
        if curr_token < self.cached_until:
            self.cached_until = 0
            self.scale_factor = None

        refresh_initial_window = vggt_start_idx == 0
        scale_updated = refresh_initial_window
        if scale_updated:
            vggt_c2ws = w2cs_to_c2ws(vggt_extrinsic)
            vggt_c2ws_norm = relative_cam2world(vggt_c2ws) # (curr_token, 4, 4)
            gt_c2ws = cond_to_c2ws(torch.cat([cond[0][: vggt_end_idx], cond[0][tgt_idx: tgt_idx+1]], dim=0)) # (curr_token + 1, 4, 4)
            gt_c2ws_norm = relative_cam2world(gt_c2ws) # (curr_token + 1, 4, 4)

            self.scale_factor, gt_to_vggt_c2ws_norm = get_scale_factor(vggt_c2ws_norm, gt_c2ws_norm, vggt_window_length=vggt_end_idx)
        else:
            gt_c2ws = cond_to_c2ws(torch.cat([cond[0][: vggt_end_idx], cond[0][tgt_idx: tgt_idx+1]], dim=0)) # (curr_token + 1, 4, 4)
            gt_c2ws_norm = relative_cam2world(gt_c2ws) # (curr_token + 1, 4, 4)
            gt_to_vggt_c2ws_norm = gt_c2ws_norm.clone()
            if self.scale_factor is not None:
                gt_to_vggt_c2ws_norm[:, :3, 3] *= self.scale_factor

        # Refresh earlier depths and aligned poses while the first VGGT window grows.
        # Once the window slides, append only newly observed frames.
        update_start_idx = 0 if refresh_initial_window else max(vggt_start_idx, self.cached_until)
        if update_start_idx < vggt_end_idx:
            local_start = update_start_idx - vggt_start_idx
            self.depth_map[update_start_idx:vggt_end_idx] = depth_map[local_start:]
            self.depth_conf[update_start_idx:vggt_end_idx] = depth_conf[local_start:]
            self.vggt_intrinsic[update_start_idx:vggt_end_idx] = vggt_intrinsic[local_start:]
            self.vggt_c2ws[update_start_idx:vggt_end_idx] = gt_to_vggt_c2ws_norm[update_start_idx:vggt_end_idx]
            self.cached_until = vggt_end_idx

        if self.scale_trace_path is not None:
            trace_path = Path(self.scale_trace_path)
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            event = {
                'policy': 'progressive_window',
                'curr_token': curr_token,
                'vggt_start_idx': vggt_start_idx,
                'vggt_end_idx': vggt_end_idx,
                'scale_factor': self.scale_factor,
                'scale_updated': scale_updated,
                'cache_update_start': update_start_idx,
                'cached_until': self.cached_until,
                'cache_only': cache_only,
            }
            with trace_path.open('a', encoding='utf-8') as trace:
                trace.write(json.dumps(event, allow_nan=False) + '\n')

        if cache_only:
            if curr_token >= self.memory_condition_length:
                random_idx = list(range(curr_token - self.memory_condition_length, curr_token))
            else:
                random_idx = [i for i in range(curr_token)] + [0] * (
                    self.memory_condition_length - curr_token
                )
            return (
                np.array(random_idx).reshape(1, self.memory_condition_length),
                None,
                None,
                np.zeros((1, self.memory_condition_length), dtype=np.float32),
            )

        vggt_tgt_c2w = gt_to_vggt_c2ws_norm[-1:]

        max_target_idx = min(curr_token + max(1, int(target_span)), cond.shape[1])
        target_indices = list(range(curr_token, max_target_idx))
        if len(target_indices) == 0:
            target_indices = [curr_token]

        # Memory candidates precede the recent context window.
        history_range = range(history_start_idx, history_end_idx)

        target_ctx_coverage_masks = []
        target_history_coverage_masks = []
        ctx_coverage_mask_rgb = None

        for target_i, target_idx in enumerate(target_indices):
            if target_idx == curr_token:
                target_vggt_tgt_c2w = vggt_tgt_c2w
            else:
                target_gt_c2ws = cond_to_c2ws(
                    torch.cat([cond[0][:vggt_end_idx], cond[0][target_idx: target_idx + 1]], dim=0)
                )
                target_gt_c2ws_norm = relative_cam2world(target_gt_c2ws)
                target_gt_to_vggt_c2ws_norm = target_gt_c2ws_norm.clone()
                if self.scale_factor is not None:
                    target_gt_to_vggt_c2ws_norm[:, :3, 3] *= self.scale_factor
                target_vggt_tgt_c2w = target_gt_to_vggt_c2ws_norm[-1:]

            ctx_coverage_mask, vggt_tgt_intrinsic, _ = self.get_context_coverage(
                ctx_start_idx=ctx_start_idx,
                ctx_end_idx=ctx_end_idx,
                vggt_tgt_c2w=target_vggt_tgt_c2w,
            )
            history_coverage_mask_list = []
            for history_idx in history_range:
                history_coverage_mask, _ = self.get_history_coverage(
                    tgt_idx, history_idx, target_vggt_tgt_c2w, vggt_tgt_intrinsic
                )
                history_coverage_mask_list.append(history_coverage_mask)

            if target_i == 0:
                ctx_coverage_mask_rgb = (
                    ctx_coverage_mask.unsqueeze(0)
                    .unsqueeze(0)
                    .repeat(1, 3, 1, 1)
                    .detach()
                    .cpu()
                    .numpy()
                )

            target_ctx_coverage_masks.append(ctx_coverage_mask)
            target_history_coverage_masks.append(history_coverage_mask_list)

        selected_indices = []
        best_gains = []
        retrieved_coverage_mask_list = []
        num_history_candidates = len(target_history_coverage_masks[0]) if len(target_history_coverage_masks) > 0 else 0

        for i in range(self.memory_condition_length):
            best_idx = ctx_end_idx - (self.memory_condition_length - i)
            best_gain = 0

            has_missing_region = any(
                (ctx_mask == 0).sum() != 0 for ctx_mask in target_ctx_coverage_masks
            )
            if has_missing_region:
                for j in range(num_history_candidates):
                    if j in selected_indices:
                        continue
                    gain = 0
                    for target_i in range(len(target_indices)):
                        missing_region = (target_ctx_coverage_masks[target_i] == 0)
                        if missing_region.sum() == 0:
                            continue
                        gain += (
                            missing_region
                            & (target_history_coverage_masks[target_i][j] == 1)
                        ).sum().item()

                    if gain > best_gain and (gain > self.coverage_gain_threshold):
                        best_gain = gain
                        best_idx = j

                if best_idx < num_history_candidates:
                    for target_i in range(len(target_indices)):
                        target_ctx_coverage_masks[target_i] = torch.maximum(
                            target_ctx_coverage_masks[target_i],
                            target_history_coverage_masks[target_i][best_idx],
                        )
                    history_coverage_mask_rgb = (
                        target_history_coverage_masks[0][best_idx]
                        .unsqueeze(0)
                        .unsqueeze(0)
                        .repeat(1, 3, 1, 1)
                    )
                    retrieved_coverage_mask_list.append(
                        history_coverage_mask_rgb.detach().cpu().numpy()
                    )

            selected_indices.append(best_idx)
            best_gains.append(best_gain)

        self.last_selection_stats = {
            "selection_strategy": "greedy",
            "curr_token": int(curr_token),
            "selected_indices": [int(v) for v in selected_indices],
            "greedy_indices": [int(v) for v in selected_indices],
            "greedy_marginal_gains": [int(v) for v in best_gains],
            "greedy_utility": int(sum(best_gains)),
        }

        if len(retrieved_coverage_mask_list) > 0:
            retrieved_coverage_masks = np.concatenate(retrieved_coverage_mask_list, axis=0)
        else:
            retrieved_coverage_masks = None

        return (
            np.array(selected_indices).reshape(1, self.memory_condition_length),
            ctx_coverage_mask_rgb,
            retrieved_coverage_masks,
            np.array(best_gains).reshape(1, self.memory_condition_length),
        )

    def compute_coverage(
        self,
        src_depths: torch.Tensor,         # [N, H, W, 1]
        src_K: torch.Tensor,              # [N, 3, 3]
        src_Tcw: torch.Tensor,            # [N, 4, 4] camera-to-world
        tgt_K: torch.Tensor,              # [3, 3]
        tgt_Tcw: torch.Tensor,            # [4, 4]
        H: int = 518,
        W: int = 518,
    ) -> torch.Tensor:
        """
        Compute target coverage mask using Z-buffered projection.
        Returns:
            mask: [H, W] float tensor in [0, 1]
        """

        device = src_depths.device
        dtype = torch.float32                # float32 for numerical stability
        N = src_depths.shape[0]

        tgt_Tcw = tgt_Tcw.to(dtype)
        tgt_Twc = torch.linalg.inv(tgt_Tcw)

        INF = 1e6
        z_buffer = torch.full((H, W), INF, device=device, dtype=dtype)
        mask = torch.zeros((H, W), device=device, dtype=dtype)

        y, x = torch.meshgrid(
            torch.arange(H, device=device, dtype=dtype),
            torch.arange(W, device=device, dtype=dtype),
            indexing='ij'
        )
        homog = torch.stack([x, y, torch.ones_like(x)], dim=-1).reshape(-1, 3).T  # [3, HW]

        for i in range(N):
            depth = src_depths[i, ..., 0].reshape(-1).to(dtype)     # [HW]

            valid = depth > 0

            if valid.sum() == 0:
                continue

            depth_i = depth[valid]                                 # [N_valid]
            pix_i = homog[:, valid]                                # [3,N_valid]

            Kinv = torch.linalg.inv(src_K[i].to(dtype))
            pts_cam = Kinv @ pix_i * depth_i.unsqueeze(0)          # [3,N_valid]

            pts_cam_h = torch.cat([pts_cam, torch.ones(1, pts_cam.shape[1], device=device, dtype=dtype)], dim=0)
            pts_world = src_Tcw[i].to(dtype) @ pts_cam_h           # [4,N_valid]

            pts_tgt = tgt_Twc @ pts_world                          # [4,N_valid]
            xyz = pts_tgt[:3]                                      # [3,N_valid]
            z = xyz[2]

            # remove points behind the camera
            positive = z > 1e-6
            if positive.sum() == 0:
                continue

            xyz = xyz[:, positive]
            z = z[positive]

            uv = tgt_K.to(dtype) @ xyz
            u = uv[0] / uv[2]
            v = uv[1] / uv[2]

            in_bounds = (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
            if in_bounds.sum() == 0:
                continue

            u = u[in_bounds]
            v = v[in_bounds]
            z = z[in_bounds]

            ui = u.long()
            vi = v.long()

            old_z = z_buffer[vi, ui]
            update = z < old_z

            if update.sum() > 0:
                z_buffer[vi[update], ui[update]] = z[update].float()
                mask[vi[update], ui[update]] = 1.0

        return mask, z_buffer
