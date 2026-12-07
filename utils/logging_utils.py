from typing import Optional, List, Dict, Any
import wandb
import numpy as np
import torch
import json

import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from pathlib import Path
import imageio

plt.set_loglevel("warning")


def _time_crop_for_given_context(
    n_frames: int, n_given: int, n_context: int
) -> tuple:
    """
    For visualization: from total n_frames, show only
    [max(0, n_given - n_context), n_frames) so the first visible frames are the
    last n_context (or fewer) of the given segment.

    Returns (t_start, n_replace_in_window, n_border) where
    n_replace_in_window = number of given frames in the cropped window,
    n_border = red border on the first n_border frames in the window
    (min(n_context, n_replace_in_window)).
    """
    t_start = max(0, int(n_given) - int(n_context))
    t_start = min(t_start, max(0, n_frames - 1))
    n_rep = max(0, int(n_given) - t_start)
    n_bor = min(int(n_context), n_rep)
    return t_start, n_rep, n_bor


from einops import rearrange


def log_video(
    observation_hats: List[torch.Tensor] | torch.Tensor,
    observation_gt: Optional[torch.Tensor] = None,
    step=0,
    namespace="train",
    prefix="video",
    postfix=[],
    captions=[],
    indent=0,
    context_frames=0,
    color=(255, 0, 0),
    logger=None,
    n_frames=None,
    raw_dir=None,
    concat_gt=False,
    gt_border_width=2,
    vis_n_context: Optional[int] = None,
    start_frame: int = 0,
):
    """
    take in video tensors in range [-1, 1] and log into wandb

    :param observation_gt: ground-truth observation tensor of shape (batch, frame, channel, height, width)
    :param observation_hats: list of predicted observation tensor of shape (batch, frame, channel, height, width)
    :param step: an int indicating the step number
    :param namespace: a string specify a name space this video logging falls under, e.g. train, val
    :param prefix: a string specify a prefix for the video name
    :param postfix: a list of strings specify postfixes for the video name
    :param context_frames: an int indicating how many frames in observation_hat are ground truth given as context
    :param color: a tuple of 3 numbers specifying the color of the border for ground truth frames
    :param logger: optional logger to use. use global wandb if not specified
    :param vis_n_context: if set and context_frames is an int, crop time to
        [max(0, n_given - vis_n_context), T); red border only on the first
        min(vis_n_context, n_given - t_start) frames in the crop.
    :param start_frame: drop the first start_frame frames before visualization/logging
    """
    if not logger:
        logger = wandb
    if isinstance(observation_hats, torch.Tensor):
        observation_hats = [observation_hats]
    if observation_gt is None:
        observation_gt = torch.zeros_like(observation_hats[0])
    observation_gt = observation_gt.type_as(observation_hats[0])

    n_T = observation_hats[0].shape[1]
    start_frame = max(0, int(start_frame))
    if start_frame > 0:
        if start_frame >= n_T:
            # Keep at least one frame to avoid empty-stack failures in video writers.
            start_frame = n_T - 1
        observation_gt = observation_gt[:, start_frame:]
        observation_hats = [h[:, start_frame:] for h in observation_hats]
        n_T = observation_hats[0].shape[1]

    effective_context_frames = context_frames
    if isinstance(context_frames, int):
        effective_context_frames = max(int(context_frames) - start_frame, 0)

    use_vis_crop = (
        vis_n_context is not None
        and isinstance(effective_context_frames, int)
        and int(effective_context_frames) > 0
    )
    if use_vis_crop:
        t0, n_rep, n_bor = _time_crop_for_given_context(
            n_T, int(effective_context_frames), int(vis_n_context)
        )
        if t0 > 0:
            observation_gt = observation_gt[:, t0:]
            observation_hats = [h[:, t0:] for h in observation_hats]
        replace_idx = torch.arange(
            0, n_rep, device=observation_gt.device, dtype=torch.long
        )
        border_idx = torch.arange(0, n_bor, device=observation_gt.device, dtype=torch.long)
    else:
        if isinstance(context_frames, int):
            replace_idx = torch.arange(
                int(context_frames), device=observation_gt.device, dtype=torch.long
            )
        else:
            replace_idx = context_frames
        border_idx = replace_idx
    if replace_idx.numel() > 0:
        for observation_hat in observation_hats:
            observation_hat[:, replace_idx] = observation_gt[:, replace_idx]

    border_idx_cpu = border_idx.detach().cpu().long()

    if raw_dir is not None:
        raw_dir = Path(raw_dir)
        raw_dir.mkdir(parents=True, exist_ok=True)
        observation_gt_np, observation_hat_np = map(
            lambda x: (
                np.clip(x.detach().cpu().numpy(), a_min=0.0, a_max=1.0) * 255
            ).astype(np.uint8),
            (observation_gt, observation_hats[0]),
        )

        for i, (gt, hat) in enumerate(zip(observation_gt_np, observation_hat_np)):
            sample_id = f"{i + indent:04d}"
            (raw_dir / sample_id).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(raw_dir / f"{sample_id}/data.npz", gt=gt, gen=hat)

            frames = [np.transpose(frame, (1, 2, 0)) for frame in hat]
            imageio.mimwrite(
                (raw_dir / sample_id) / "gen_preview.mp4",
                frames,
                fps=20,
                macro_block_size=None,
            )

    if replace_idx.numel() > 0:
        _cf, _indices = torch.meshgrid(
            replace_idx,
            torch.tensor([0, -1], device=observation_gt.device, dtype=torch.long),
            indexing="ij",
        )
    gt_for_vis = observation_gt.clone()
    if concat_gt:
        c0 = color[0] / 255.0
        c1 = color[1] / 255.0
        c2 = color[2] / 255.0
        w = max(int(gt_border_width), 1)
        if use_vis_crop and border_idx.numel() > 0:
            gi = border_idx
            # GT strip: red border only on the context_length prefix
            gt_for_vis[:, gi, 0, :w, :] = c0
            gt_for_vis[:, gi, 1, :w, :] = c1
            gt_for_vis[:, gi, 2, :w, :] = c2
            gt_for_vis[:, gi, 0, -w:, :] = c0
            gt_for_vis[:, gi, 1, -w:, :] = c1
            gt_for_vis[:, gi, 2, -w:, :] = c2
            gt_for_vis[:, gi, 0, :, :w] = c0
            gt_for_vis[:, gi, 1, :, :w] = c1
            gt_for_vis[:, gi, 2, :, :w] = c2
            gt_for_vis[:, gi, 0, :, -w:] = c0
            gt_for_vis[:, gi, 1, :, -w:] = c1
            gt_for_vis[:, gi, 2, :, -w:] = c2
        elif not use_vis_crop:
            gt_for_vis[:, :, 0, :w, :] = c0
            gt_for_vis[:, :, 1, :w, :] = c1
            gt_for_vis[:, :, 2, :w, :] = c2
            gt_for_vis[:, :, 0, -w:, :] = c0
            gt_for_vis[:, :, 1, -w:, :] = c1
            gt_for_vis[:, :, 2, -w:, :] = c2
            gt_for_vis[:, :, 0, :, :w] = c0
            gt_for_vis[:, :, 1, :, :w] = c1
            gt_for_vis[:, :, 2, :, :w] = c2
            gt_for_vis[:, :, 0, :, -w:] = c0
            gt_for_vis[:, :, 1, :, -w:] = c1
            gt_for_vis[:, :, 2, :, -w:] = c2

    c0 = color[0] / 255.0
    c1 = color[1] / 255.0
    c2 = color[2] / 255.0
    w = max(int(gt_border_width), 1)
    for observation_hat in observation_hats:
        observation_hat[:, border_idx_cpu, 0, :w, :] = c0
        observation_hat[:, border_idx_cpu, 1, :w, :] = c1
        observation_hat[:, border_idx_cpu, 2, :w, :] = c2
        observation_hat[:, border_idx_cpu, 0, -w:, :] = c0
        observation_hat[:, border_idx_cpu, 1, -w:, :] = c1
        observation_hat[:, border_idx_cpu, 2, -w:, :] = c2
        observation_hat[:, border_idx_cpu, 0, :, :w] = c0
        observation_hat[:, border_idx_cpu, 1, :, :w] = c1
        observation_hat[:, border_idx_cpu, 2, :, :w] = c2
        observation_hat[:, border_idx_cpu, 0, :, -w:] = c0
        observation_hat[:, border_idx_cpu, 1, :, -w:] = c1
        observation_hat[:, border_idx_cpu, 2, :, -w:] = c2

    videos_to_concat = list(observation_hats) + ([gt_for_vis] if concat_gt else [])
    video = torch.cat(videos_to_concat, -1).detach().cpu().numpy()
    if n_frames is not None:
        video = rearrange(
            video, "(b n) t c h w -> b (n t) c h w", n=n_frames // video.shape[1]
        )

    video = (np.clip(video, a_min=0.0, a_max=1.0) * 255).astype(np.uint8)
    n_samples = len(video)
    if isinstance(captions, str):
        captions = [captions] * n_samples
    for i in range(n_samples):
        name = f"{namespace}/{prefix}_{i + indent:04d}" + (
            f"_{postfix[i]}" if i < len(postfix) else ""
        )
        caption = captions[i] if i < len(captions) else None
        logger.log(
            {
                name: wandb.Video(video[i], fps=5, caption=caption),
                "trainer/global_step": step,
            }
        )

def log_video_with_retrieval_info(
    observation_hats: List[torch.Tensor] | torch.Tensor,
    observation_gt: Optional[torch.Tensor] = None,
    step=0,
    namespace="train",
    prefix="video",
    postfix=[],
    captions=[],
    indent=0,
    context_frames=0,
    color=(255, 0, 0),
    logger=None,
    n_frames=None,
    raw_dir=None,
    retrieval_info_dict=None,
    concat_gt=False,
    gt_border_width=2,
    vis_n_context: Optional[int] = None,
    start_frame: int = 0,
):
    """
    take in video tensors in range [-1, 1] and log into wandb

    :param observation_gt: ground-truth observation tensor of shape (batch, frame, channel, height, width)
    :param observation_hats: list of predicted observation tensor of shape (batch, frame, channel, height, width)
    :param step: an int indicating the step number
    :param namespace: a string specify a name space this video logging falls under, e.g. train, val
    :param prefix: a string specify a prefix for the video name
    :param postfix: a list of strings specify postfixes for the video name
    :param context_frames: an int (all given) or tensor (e.g. endpoints for interpolation)
    :param color: a tuple of 3 numbers specifying the color of the border for ground truth frames
    :param logger: optional logger to use. use global wandb if not specified
    :param gt_border_width: border width; 0 disables prediction and GT border painting
    :param vis_n_context: for int context_frames, crop time to [max(0, n_given - vis_n_context), T)
        and border only the first min(vis_n_context, n_given - t_start) frames
    :param start_frame: drop the first start_frame frames before visualization/logging
    """
    if not logger:
        logger = wandb
    if isinstance(observation_hats, torch.Tensor):
        observation_hats = [observation_hats]
    if observation_gt is None:
        observation_gt = torch.zeros_like(observation_hats[0])
    observation_gt = observation_gt.type_as(observation_hats[0])

    n_T = observation_hats[0].shape[1]
    t_slice_start = 0
    start_frame = max(0, int(start_frame))
    if start_frame > 0:
        if start_frame >= n_T:
            # Keep at least one frame to avoid empty-stack failures in video writers.
            start_frame = n_T - 1
        observation_gt = observation_gt[:, start_frame:]
        observation_hats = [h[:, start_frame:] for h in observation_hats]
        n_T = observation_hats[0].shape[1]
        t_slice_start = start_frame
    effective_context_frames = context_frames
    if isinstance(context_frames, int):
        effective_context_frames = max(int(context_frames) - start_frame, 0)
    elif torch.is_tensor(context_frames):
        effective_context_frames = context_frames - start_frame

    use_vis_crop = (
        vis_n_context is not None
        and isinstance(context_frames, int)
        and int(context_frames) > 0
    )
    if use_vis_crop:
        t0, n_rep, n_bor = _time_crop_for_given_context(
            n_T, int(effective_context_frames), int(vis_n_context)
        )
        t_slice_start += t0
        if t0 > 0:
            observation_gt = observation_gt[:, t0:]
            observation_hats = [h[:, t0:] for h in observation_hats]
        replace_idx = torch.arange(
            0, n_rep, device=observation_gt.device, dtype=torch.long
        )
        border_idx = torch.arange(0, n_bor, device=observation_gt.device, dtype=torch.long)
    else:
        if isinstance(effective_context_frames, int):
            replace_idx = torch.arange(
                int(effective_context_frames), device=observation_gt.device, dtype=torch.long
            )
        else:
            replace_idx = effective_context_frames
        border_idx = replace_idx
    if not torch.is_tensor(replace_idx):
        replace_idx = torch.as_tensor(
            replace_idx, device=observation_gt.device, dtype=torch.long
        )
    if not torch.is_tensor(border_idx):
        border_idx = torch.as_tensor(
            border_idx, device=observation_gt.device, dtype=torch.long
        )
    replace_idx = replace_idx[
        torch.logical_and(replace_idx >= 0, replace_idx < n_T)
    ].long()
    border_idx = border_idx[
        torch.logical_and(border_idx >= 0, border_idx < n_T)
    ].long()
    if replace_idx.numel() > 0:
        for observation_hat in observation_hats:
            observation_hat[:, replace_idx] = observation_gt[:, replace_idx]

    if raw_dir is not None:
        raw_dir = Path(raw_dir)
        raw_dir.mkdir(parents=True, exist_ok=True)
        observation_gt_np, observation_hat_np = map(
            lambda x: (
                np.clip(x.detach().cpu().numpy(), a_min=0.0, a_max=1.0) * 255
            ).astype(np.uint8),
            (observation_gt, observation_hats[0]),
        )

        for i, (gt, hat) in enumerate(zip(observation_gt_np, observation_hat_np)):
            sample_id = f"{i + indent:04d}"
            (raw_dir / sample_id).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(raw_dir / f"{sample_id}/data.npz", gt=gt, gen=hat)

            frames = [np.transpose(frame, (1, 2, 0)) for frame in hat]
            imageio.mimwrite(
                (raw_dir / sample_id) / "gen_preview.mp4",
                frames,
                fps=20,
                macro_block_size=None,
            )

    if replace_idx.numel() > 0:
        _cf, _indices = torch.meshgrid(
            replace_idx,
            torch.tensor([0, -1], device=observation_gt.device, dtype=torch.long),
            indexing="ij",
        )
    context_frames_np = border_idx.detach().cpu().numpy().astype(np.int64)
    
    video_full, video_generated = custom_video_visualization(
        observation_hats[0],
        retrieval_info_dict,
        retrieval_key_offset=t_slice_start,
    )
    # Pred-only raw gif should not include context borders.
    video_pred_gif = np.array(video_generated, copy=True)
    border_enabled = int(gt_border_width) != 0
    w = max(int(gt_border_width), 1)
    if border_enabled and len(context_frames_np) > 0:
        video_generated[:, context_frames_np, 0, :w, :] = 255
        video_generated[:, context_frames_np, 1, :w, :] = 0
        video_generated[:, context_frames_np, 2, :w, :] = 0
        video_generated[:, context_frames_np, 0, -w:, :] = 255
        video_generated[:, context_frames_np, 1, -w:, :] = 0
        video_generated[:, context_frames_np, 2, -w:, :] = 0
        video_generated[:, context_frames_np, 0, :, :w] = 255
        video_generated[:, context_frames_np, 1, :, :w] = 0
        video_generated[:, context_frames_np, 2, :, :w] = 0
        video_generated[:, context_frames_np, 0, :, -w:] = 255
        video_generated[:, context_frames_np, 1, :, -w:] = 0
        video_generated[:, context_frames_np, 2, :, -w:] = 0

    # Pred-only (same slice, no GT concat), for disk / raw_video.

    if concat_gt:
        gt_video = (
            np.clip(observation_gt.detach().cpu().numpy(), a_min=0.0, a_max=1.0) * 255
        ).astype(np.uint8)
        if border_enabled and use_vis_crop and len(context_frames_np) > 0:
            gi = context_frames_np
            gt_video[:, gi, 0, :w, :] = 255
            gt_video[:, gi, 1, :w, :] = 0
            gt_video[:, gi, 2, :w, :] = 0
            gt_video[:, gi, 0, -w:, :] = 255
            gt_video[:, gi, 1, -w:, :] = 0
            gt_video[:, gi, 2, -w:, :] = 0
            gt_video[:, gi, 0, :, :w] = 255
            gt_video[:, gi, 1, :, :w] = 0
            gt_video[:, gi, 2, :, :w] = 0
            gt_video[:, gi, 0, :, -w:] = 255
            gt_video[:, gi, 1, :, -w:] = 0
            gt_video[:, gi, 2, :, -w:] = 0
        elif border_enabled:
            gt_video[:, :, 0, :w, :] = 255
            gt_video[:, :, 1, :w, :] = 0
            gt_video[:, :, 2, :w, :] = 0
            gt_video[:, :, 0, -w:, :] = 255
            gt_video[:, :, 1, -w:, :] = 0
            gt_video[:, :, 2, -w:, :] = 0
            gt_video[:, :, 0, :, :w] = 255
            gt_video[:, :, 1, :, :w] = 0
            gt_video[:, :, 2, :, :w] = 0
            gt_video[:, :, 0, :, -w:] = 255
            gt_video[:, :, 1, :, -w:] = 0
            gt_video[:, :, 2, :, -w:] = 0
        # Concatenate generated and GT on width axis: (H, 2W).
        video_generated = np.concatenate([video_generated, gt_video], axis=-1)
    
    n_samples = len(video_generated)
    if isinstance(captions, str):
        captions = [captions] * n_samples

    for i in range(n_samples):
        name = f"{namespace}/{prefix}_{i + indent:04d}" + (
            f"_{postfix[i]}" if i < len(postfix) else ""
        )
        caption = captions[i] if i < len(captions) else None
        
        logger.log(
            {
                name: wandb.Video(video_generated[i], fps=5, caption=caption),
                "trainer/global_step": step,
            }
        )
        
        if hasattr(logger, 'dir') and logger.dir is not None:
            wandb_dir = Path(logger.dir)
        else:
            wandb_dir = Path(wandb.run.dir)
        gif_filename = f"{prefix}_{i + indent:04d}" + (
            f"_{postfix[i]}" if i < len(postfix) else ""
        ) + "_full.gif"
        gif_path = wandb_dir / "media" / "videos" / "full_video" / gif_filename
        gif_path.parent.mkdir(parents=True, exist_ok=True)
        
        video_frames = video_full[i].transpose(0, 2, 3, 1)  # [frame, height, width, channels]
        imageio.mimwrite(str(gif_path), video_frames, fps=10, loop=0)

        raw_gif_name = f"{prefix}_{i + indent:04d}" + (
            f"_{postfix[i]}" if i < len(postfix) else ""
        ) + ".gif"
        raw_gif_path = wandb_dir / "media" / "videos" / "raw_video" / raw_gif_name
        raw_gif_path.parent.mkdir(parents=True, exist_ok=True)
        raw_frames = video_pred_gif[i].transpose(0, 2, 3, 1)
        imageio.mimwrite(str(raw_gif_path), raw_frames, fps=5, loop=0)

        if retrieval_info_dict is not None:

            depth_map = retrieval_info_dict.get('depth_map')
            depth_conf = retrieval_info_dict.get('depth_conf')
            depth_masks = retrieval_info_dict.get('depth_masks')
            if (
                t_slice_start > 0
                and depth_map is not None
                and depth_conf is not None
                and depth_masks is not None
            ):
                depth_map = depth_map[t_slice_start:]
                depth_conf = depth_conf[t_slice_start:]
                depth_masks = depth_masks[t_slice_start:]
            if depth_map is not None and depth_conf is not None and depth_masks is not None:
                
                gen_video_frames = video_generated[i]
                
                n_frames = depth_map.shape[0]
                n_frame_cols = 2
                n_rows = (n_frames + n_frame_cols - 1) // n_frame_cols
                n_cols = n_frame_cols * 4
                
                fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.5, n_rows * 3))
                axes = axes.reshape(n_rows, n_cols)
                
                for frame_idx in range(n_frames):
                    row = frame_idx // n_frame_cols
                    col_base = (frame_idx % n_frame_cols) * 4
                    
                    ax_rgb = axes[row, col_base]
                    rgb_frame = gen_video_frames[frame_idx].transpose(1, 2, 0)  # [H, W, C]
                    ax_rgb.imshow(rgb_frame)
                    ax_rgb.set_title(f'Frame {frame_idx} RGB', fontsize=7)
                    ax_rgb.axis('off')
                    
                    ax_depth = axes[row, col_base + 1]
                    frame_data = depth_map[frame_idx, :, :, 0]
                    im_depth = ax_depth.imshow(frame_data, cmap='viridis')
                    fig.colorbar(im_depth, ax=ax_depth, fraction=0.046, pad=0.04)
                    ax_depth.set_title(f'Frame {frame_idx} Depth\n[{frame_data.min():.2f}, {frame_data.max():.2f}]', fontsize=7)
                    ax_depth.axis('off')
                    
                    ax_conf = axes[row, col_base + 2]
                    conf_data = depth_conf[frame_idx]
                    im_conf = ax_conf.imshow(conf_data, cmap='plasma')
                    fig.colorbar(im_conf, ax=ax_conf, fraction=0.046, pad=0.04)
                    ax_conf.set_title(f'Frame {frame_idx} Conf\n[{conf_data.min():.2f}, {conf_data.max():.2f}]', fontsize=7)
                    ax_conf.axis('off')
                    
                    ax_mask = axes[row, col_base + 3]
                    mask_data = depth_masks[frame_idx]
                    im_mask = ax_mask.imshow(mask_data, vmin=0, vmax=1)
                    fig.colorbar(im_mask, ax=ax_mask, fraction=0.046, pad=0.04)
                    ax_mask.set_title(f'Frame {frame_idx} Mask\n[{mask_data.min():.2f}, {mask_data.max():.2f}]', fontsize=7)
                    ax_mask.axis('off')
                
                for row in range(n_rows):
                    for col in range(n_cols):
                        frame_idx = row * n_frame_cols + col // 4
                        if frame_idx >= n_frames:
                            axes[row, col].axis('off')
                
                plt.suptitle('RGB Frame, Depth Map, Confidence & Mask Visualization', fontsize=12)
                plt.tight_layout()
                
                if hasattr(logger, 'dir') and logger.dir is not None:
                    depth_wandb_dir = Path(logger.dir)
                else:
                    depth_wandb_dir = Path(wandb.run.dir)
                
                depth_dir = depth_wandb_dir / "media" / "videos" / "depth_maps"
                depth_dir.mkdir(parents=True, exist_ok=True)
                
                depth_filename = f"{prefix}_{i + indent:04d}" + (
                    f"_{postfix[i]}" if i < len(postfix) else ""
                ) + "_depth_and_conf.png"
                depth_path = depth_dir / depth_filename
                
                plt.savefig(str(depth_path), dpi=150, bbox_inches='tight')
                plt.close(fig)
                
            # Save compact, JSON-serializable retrieval metadata. Large arrays
            # used for visualization remain excluded.
            indices_dict = {}
            for frame_key, frame_data in retrieval_info_dict.items():
                if 'retrieved_indices' in frame_data:
                    compact_frame_data = {
                        'retrieved_indices': frame_data['retrieved_indices']
                    }
                    if 'best_gains' in frame_data:
                        compact_frame_data['best_gains'] = frame_data['best_gains']
                    if 'selection_stats' in frame_data:
                        compact_frame_data['selection_stats'] = frame_data[
                            'selection_stats'
                        ]
                    indices_dict[frame_key] = compact_frame_data
            
            if hasattr(logger, 'dir') and logger.dir is not None:
                wandb_dir = Path(logger.dir)
            else:
                wandb_dir = Path(wandb.run.dir)
            
            json_dir = wandb_dir / "media" / "videos" / "retrieval_indices"
            json_dir.mkdir(parents=True, exist_ok=True)
            
            json_filename = f"{prefix}_{i + indent:04d}" + (
                f"_{postfix[i]}" if i < len(postfix) else ""
            ) + "_retrieval.json"
            json_path = json_dir / json_filename
            
            with open(json_path, "w") as f:
                json.dump(indices_dict, f, indent=2)
            
            wandb.save(str(json_path), base_path=str(wandb_dir))

def custom_video_visualization(
    observation_hats: torch.Tensor,
    retrieval_info_dict: Optional[Dict[str, Any]] = None,
    retrieval_key_offset: int = 0,
):
    """
    Create a video visualization that concatenates generated video with retrieval frames,
    coverage mask, and historical mask. Masks are overlaid on the generated frames with transparency.
    
    Args:
        observation_hats: Generated video tensor of shape [1, n_frame, 3, 256, 256] in range [0, 1]
        retrieval_info_dict: Dictionary keyed by frame index (as string) containing:
            - 'retrieved_frames': [n_retrieved_frames, 3, 256, 256] in range [0, 1]
            - 'ctx_coverage_mask': [1, 3, 518, 518] coverage mask in range [0, 1] (optional)
            - 'retrieved_coverage_masks': [n_retrieved_frames, 3, 518, 518] historical mask in range [0, 1] (optional)
    
    Returns:
        Concatenated video numpy array of shape [1, n_frame, 3, height, width] in range [0, 255] uint8
    """
    observation_hat_np = observation_hats.detach().cpu().numpy()
    observation_hat_np = np.clip(observation_hat_np, a_min=0.0, a_max=1.0)
    
    batch_size, n_frames, channels, height, width = observation_hat_np.shape
    target_h, target_w = height, width
    
    def resize_image(img, target_h, target_w, interpolation=Image.NEAREST):
        """Resize image to target dimensions. Input: [H, W, C] in range [0, 1]"""
        if img.shape[:2] == (target_h, target_w):
            return img
        img_pil = Image.fromarray((img * 255).astype(np.uint8))
        img_resized = img_pil.resize((target_w, target_h), interpolation)
        return np.array(img_resized).astype(np.float32) / 255.0

    def blur_soft_mask(mask_rgb: np.ndarray, radius: float = 0.8) -> np.ndarray:
        """Apply a light blur to reduce resize edge artifacts."""
        pil = Image.fromarray((np.clip(mask_rgb, 0.0, 1.0) * 255).astype(np.uint8))
        pil = pil.filter(ImageFilter.GaussianBlur(radius=radius))
        return np.array(pil).astype(np.float32) / 255.0

    def to_binary_mask(mask_rgb: np.ndarray, threshold: float = 0.0) -> np.ndarray:
        """Convert mask [H, W, C] in [0, 1] to hard binary mask."""
        if threshold <= 0:
            mask_bin = (mask_rgb.mean(axis=2, keepdims=True) > 0.0).astype(np.float32)
        else:
            mask_bin = (mask_rgb.mean(axis=2, keepdims=True) >= threshold).astype(np.float32)
        return np.repeat(mask_bin, 3, axis=2)

    def smooth_then_binarize_mask(
        mask_rgb: np.ndarray,
        blur_radius: float = 1.0,
    ) -> np.ndarray:
        """
        Apply smoothing first, then hard-binarize with >0 rule.
        """
        smoothed = blur_soft_mask(mask_rgb, radius=blur_radius)
        return to_binary_mask(smoothed, threshold=0.0)
    
    def add_text_to_frame(img, text, position='top-left', font_size=20):
        """Add text annotation to frame. Input: [H, W, C] in range [0, 1], returns same format."""
        img_uint8 = (img * 255).astype(np.uint8)
        img_pil = Image.fromarray(img_uint8)
        draw = ImageDraw.Draw(img_pil)
        
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
        except:
            font = ImageFont.load_default()
        
        h, w = img.shape[:2]
        if position == 'top-left':
            x, y = 5, 5
        elif position == 'top-right':
            bbox = draw.textbbox((0, 0), text, font=font)
            text_w = bbox[2] - bbox[0]
            x, y = w - text_w - 5, 5
        elif position == 'bottom-left':
            bbox = draw.textbbox((0, 0), text, font=font)
            text_h = bbox[3] - bbox[1]
            x, y = 5, h - text_h - 5
        elif position == 'bottom-right':
            bbox = draw.textbbox((0, 0), text, font=font)
            text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
            x, y = w - text_w - 5, h - text_h - 5
        else:
            x, y = 5, 5
        
        # Draw text with black outline for better visibility
        outline_width = 2
        for dx in [-outline_width, 0, outline_width]:
            for dy in [-outline_width, 0, outline_width]:
                if dx != 0 or dy != 0:
                    draw.text((x + dx, y + dy), text, font=font, fill=(0, 0, 0))
        draw.text((x, y), text, font=font, fill=(255, 255, 255))
        
        return np.array(img_pil).astype(np.float32) / 255.0

    processed_frames = []
    clean_generated_frames = []  # Store clean frames without annotations for video_generated_only

    # Keep a fixed number of context slots across all frames so stacked frame
    # tensors have identical shapes.
    n_ctx_slots = 5
    if retrieval_info_dict is not None:
        for frame_data in retrieval_info_dict.values():
            if (
                isinstance(frame_data, dict)
                and frame_data.get("ctx_frames") is not None
            ):
                n_ctx_slots = int(frame_data["ctx_frames"].shape[0])
    
    for frame_idx in range(n_frames):
        gen_frame = observation_hat_np[:, frame_idx]
        global_f = frame_idx + int(retrieval_key_offset)
        frame_key = str(global_f)
                
        if retrieval_info_dict is not None and frame_key in retrieval_info_dict:
            frame_data = retrieval_info_dict[frame_key]
            
            if 'ctx_frames' in frame_data and frame_data['ctx_frames'] is not None:
                ctx_indices = retrieval_info_dict[frame_key]['ctx_indices'][0]
                ctx_frames = np.clip(frame_data['ctx_frames'], a_min=0.0, a_max=1.0)
                ctx_frames = np.transpose(ctx_frames, (0, 2, 3, 1))
                
                annotated_ctx_frames = []
                for i, ctx_frame in enumerate(ctx_frames):
                    if i < len(ctx_indices):
                        annotated_frame = add_text_to_frame(ctx_frame, f"{ctx_indices[i]}", position='top-left', font_size=16)
                    else:
                        annotated_frame = ctx_frame
                    annotated_ctx_frames.append(annotated_frame)
                ctx_frames = np.stack(annotated_ctx_frames, axis=0)
                if ctx_frames.shape[0] > n_ctx_slots:
                    ctx_frames = ctx_frames[:n_ctx_slots]
                elif ctx_frames.shape[0] < n_ctx_slots:
                    pad_ctx = np.zeros(
                        (n_ctx_slots - ctx_frames.shape[0], target_h, target_w, 3),
                        dtype=np.float32,
                    )
                    ctx_frames = np.concatenate([ctx_frames, pad_ctx], axis=0)
            else:
                ctx_frames = np.zeros((n_ctx_slots, target_h, target_w, 3), dtype=np.float32)

            if 'retrieved_frames' in frame_data and frame_data['retrieved_frames'] is not None:
                retrieved_indices = retrieval_info_dict[frame_key]['retrieved_indices'][0]
                if 'best_gains' in retrieval_info_dict[frame_key]:
                    best_gains = retrieval_info_dict[frame_key]['best_gains'][0]
                else:
                    best_gains = np.zeros(len(retrieved_indices), dtype=np.float32)
                retrieved_frames = np.clip(frame_data['retrieved_frames'], a_min=0.0, a_max=1.0)
                retrieved_frames = np.transpose(retrieved_frames, (0, 2, 3, 1))
                n_retrieved = retrieved_frames.shape[0]
                if n_retrieved >= 2:
                    retrieval_frames_pair = retrieved_frames[:2]
                elif n_retrieved == 1:
                    retrieval_frames_pair = np.concatenate([retrieved_frames, np.zeros_like(retrieved_frames)], axis=0)
                else:
                    retrieval_frames_pair = np.zeros((2, target_h, target_w, 3), dtype=np.float32)
                
                annotated_retrieved_frames = []
                for i, retrieved_frame in enumerate(retrieval_frames_pair):
                    if i < len(retrieved_indices):
                        annotated_frame = add_text_to_frame(retrieved_frame, f"{retrieved_indices[i]} (gain: {best_gains[i]:.2f})", position='top-left', font_size=13)
                    else:
                        annotated_frame = retrieved_frame
                    annotated_retrieved_frames.append(annotated_frame)
                retrieval_frames_pair = np.stack(annotated_retrieved_frames, axis=0)
            else:
                retrieval_frames_pair = np.zeros((2, target_h, target_w, 3), dtype=np.float32)
            
            has_coverage_mask = 'ctx_coverage_mask' in frame_data and frame_data['ctx_coverage_mask'] is not None
            ctx_coverage_pixel_count = None
            if has_coverage_mask:
                coverage_mask_raw = frame_data['ctx_coverage_mask']
                # Use the original-resolution mask for stable counting, independent of resize mode.
                ctx_coverage_scalar = np.mean(coverage_mask_raw[0], axis=0)
                ctx_coverage_pixel_count = int((ctx_coverage_scalar > 0.5).sum())
                coverage_mask_cl = np.transpose(coverage_mask_raw[0], (1, 2, 0))
                coverage_mask = resize_image(
                    coverage_mask_cl, target_h, target_w, interpolation=Image.NEAREST
                )
            else:
                coverage_mask = np.zeros((target_h, target_w, 3), dtype=np.float32)
            
            has_historical_mask = 'retrieved_coverage_masks' in frame_data and frame_data['retrieved_coverage_masks'] is not None
            if has_historical_mask:
                historical_mask_raw = frame_data['retrieved_coverage_masks']
                historical_mask_cl = np.transpose(historical_mask_raw, (0, 2, 3, 1))
                n_historical = historical_mask_cl.shape[0]
                historical_mask_resized_list = []
                historical_mask_exists = []

                for i in range(min(n_historical, 2)):
                    hist_resized = resize_image(
                        historical_mask_cl[i],
                        target_h,
                        target_w,
                        interpolation=Image.NEAREST,
                    )
                    historical_mask_resized_list.append(hist_resized)
                    historical_mask_exists.append(True)
                if len(historical_mask_resized_list) == 1:
                    historical_mask_resized_list.append(np.zeros((target_h, target_w, 3), dtype=np.float32))
                    historical_mask_exists.append(False)
                elif len(historical_mask_resized_list) == 0:
                    historical_mask_resized_list = [
                        np.zeros((target_h, target_w, 3), dtype=np.float32),
                        np.zeros((target_h, target_w, 3), dtype=np.float32)
                    ]
                    historical_mask_exists = [False, False]
                historical_masks = np.stack(historical_mask_resized_list, axis=0)
            else:
                historical_masks = np.zeros((2, target_h, target_w, 3), dtype=np.float32)
                historical_mask_exists = [False, False]
        else:
            ctx_frames = np.zeros((n_ctx_slots, target_h, target_w, 3), dtype=np.float32)
            retrieval_frames_pair = np.zeros((2, target_h, target_w, 3), dtype=np.float32)
            coverage_mask = np.zeros((target_h, target_w, 3), dtype=np.float32)
            historical_masks = np.zeros((2, target_h, target_w, 3), dtype=np.float32)
            has_coverage_mask = False
            has_historical_mask = False
            historical_mask_exists = [False, False]
        
        batch_frames = []
        batch_clean_frames = []
        for b in range(batch_size):
            gen_frame_b = gen_frame[b]
            gen_frame_b = np.transpose(gen_frame_b, (1, 2, 0))
            
            gen_frame_clean = gen_frame_b.copy()
            
            gen_frame_b_annotated = add_text_to_frame(
                gen_frame_b, f"{global_f}", position='top-left', font_size=16
            )
            
            # Make target image itself globally lighter in overlay panels.
            # 1.0 keeps original target, lower values increase "transparent/faded" look.
            target_base_opacity = 0.6
            overlay_base = (
                target_base_opacity * gen_frame_b
                + (1.0 - target_base_opacity) * np.ones_like(gen_frame_b)
            )

            hard_alpha = 0.7
            coverage_mask_vis = smooth_then_binarize_mask(coverage_mask, blur_radius=1.0)
            historical_masks_vis = np.stack(
                [
                    smooth_then_binarize_mask(historical_masks[0], blur_radius=1.0),
                    smooth_then_binarize_mask(historical_masks[1], blur_radius=1.0),
                ],
                axis=0,
            )
            coverage_color = np.array([1.0, 0.2, 0.2])
            historical_color_1_blue = np.array([0.2, 0.2, 1.0])
            historical_color_1_red = np.array([1.0, 0.2, 0.2])
            historical_color_2 = np.array([0.2, 0.2, 1.0])

            if has_coverage_mask:
                coverage_mask_colored = coverage_mask_vis * coverage_color
                mask_frame_1 = (1 - hard_alpha) * overlay_base + hard_alpha * coverage_mask_colored
            else:
                mask_frame_1 = np.zeros((target_h, target_w, 3), dtype=np.float32)

            if has_coverage_mask and historical_mask_exists[0]:
                combined_mask_2 = coverage_mask_colored.copy()
                historical_mask_1_colored_blue = historical_masks_vis[0] * historical_color_1_blue
                hist_weight = historical_masks_vis[0]
                combined_mask_2 = (
                    combined_mask_2 * (1 - hist_weight)
                    + historical_mask_1_colored_blue * hist_weight
                )
                combined_mask_2 = np.clip(combined_mask_2, 0.0, 1.0)
                mask_frame_2 = (1 - hard_alpha) * overlay_base + hard_alpha * combined_mask_2
            else:
                mask_frame_2 = np.zeros((target_h, target_w, 3), dtype=np.float32)

            if has_coverage_mask and historical_mask_exists[0] and historical_mask_exists[1]:
                combined_mask_3 = coverage_mask_colored.copy()
                historical_mask_1_colored_red = historical_masks_vis[0] * historical_color_1_red
                hist1_weight = historical_masks_vis[0]
                combined_mask_3 = (
                    combined_mask_3 * (1 - hist1_weight)
                    + historical_mask_1_colored_red * hist1_weight
                )
                historical_mask_2_colored = historical_masks_vis[1] * historical_color_2
                hist2_weight = historical_masks_vis[1]
                combined_mask_3 = (
                    combined_mask_3 * (1 - hist2_weight)
                    + historical_mask_2_colored * hist2_weight
                )
                combined_mask_3 = np.clip(combined_mask_3, 0.0, 1.0)
                mask_frame_3 = (1 - hard_alpha) * overlay_base + hard_alpha * combined_mask_3
            else:
                mask_frame_3 = np.zeros((target_h, target_w, 3), dtype=np.float32)

            if has_coverage_mask and ctx_coverage_pixel_count is not None:
                mask_frame_1 = add_text_to_frame(
                    mask_frame_1,
                    f"ctx covered: {ctx_coverage_pixel_count}",
                    position='top-left',
                    font_size=13,
                )
            
            empty_space = np.zeros((target_h, target_w, 3), dtype=np.float32)
            
            # First row: annotated generated frame + context frames (variable count)
            row1_cells = [
                gen_frame_b_annotated,
                *ctx_frames,
            ]
            
            # Second row: empty + retrieved(2) + hard coverage overlays(3)
            row2_cells = [
                empty_space,
                retrieval_frames_pair[0],
                retrieval_frames_pair[1],
                mask_frame_1,
                mask_frame_2,
                mask_frame_3,
            ]

            # Keep row layout fixed across all timesteps to avoid stack shape mismatch.
            n_cols = max(len(row1_cells), len(row2_cells))
            if len(row1_cells) < n_cols:
                row1_cells.extend(
                    [np.zeros_like(empty_space) for _ in range(n_cols - len(row1_cells))]
                )
            if len(row2_cells) < n_cols:
                row2_cells.extend(
                    [np.zeros_like(empty_space) for _ in range(n_cols - len(row2_cells))]
                )

            row1 = np.concatenate(row1_cells, axis=1)
            row2 = np.concatenate(row2_cells, axis=1)
            frame_combined = np.concatenate([row1, row2], axis=0)
            
            batch_frames.append(frame_combined)
            batch_clean_frames.append(gen_frame_clean)
        
        frame_batch = np.stack(batch_frames, axis=0)
        processed_frames.append(frame_batch)
        
        clean_frame_batch = np.stack(batch_clean_frames, axis=0)
        clean_generated_frames.append(clean_frame_batch)
    
    video = np.stack(processed_frames, axis=1)
    video = np.transpose(video, (0, 1, 4, 2, 3))
    video = (np.clip(video, a_min=0.0, a_max=1.0) * 255).astype(np.uint8)
    
    video_generated_clean = np.stack(clean_generated_frames, axis=1)  # [batch, frame, height, width, channels]
    video_generated_clean = np.transpose(video_generated_clean, (0, 1, 4, 2, 3))  # [batch, frame, channels, height, width]
    video_generated_only = (np.clip(video_generated_clean, a_min=0.0, a_max=1.0) * 255).astype(np.uint8)
    
    return video, video_generated_only
