from typing import Optional, Any, Dict, Callable, Tuple
from omegaconf import DictConfig
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from lightning.pytorch.utilities.types import STEP_OUTPUT
from einops import rearrange, repeat, reduce
from tqdm import tqdm
from algorithms.common.base_pytorch_algo import BasePytorchAlgo
from utils.print_utils import cyan
from utils.distributed_utils import rank_zero_print, is_rank_zero
from utils.logging_utils import log_video_with_retrieval_info
from .diffusion import (
    DiscreteDiffusion,
    ContinuousDiffusion,
)
from .history_guidance import HistoryGuidance


class DFoTVideo(BasePytorchAlgo):
    """
    Generate videos with Diffusion Forcing Transformer (DFoT).
    """

    def __init__(self, cfg: DictConfig):
        self.x_shape = list(cfg.x_shape)
        self.chunk_size = cfg.chunk_size
        self.external_cond_dim = cfg.external_cond_dim * (
            cfg.frame_skip if cfg.external_cond_stack else 1
        )

        self.use_causal_mask = cfg.diffusion.use_causal_mask
        self.timesteps = cfg.diffusion.timesteps
        self.sampling_timesteps = cfg.diffusion.sampling_timesteps
        self.clip_noise = cfg.diffusion.clip_noise
        self.is_full_sequence = cfg.get("is_full_sequence", False)

        self.logging = cfg.logging
        self.tasks = [
            task
            for task in ["prediction", "interpolation"]
            if getattr(cfg.tasks, task).enabled
        ]
        self.num_logged_videos = 0
        self.generator = None

        self.memory_condition_length = getattr(cfg, 'memory_condition_length', 0)
        self.mask_memory_external_conditions = getattr(
            cfg, "mask_memory_external_conditions", False
        )

        self.retrieval_model_name = getattr(cfg, 'retrieval_model_name', None)
        if self.tasks and self.memory_condition_length and self.retrieval_model_name is None:
            raise ValueError("Memory-conditioned inference requires coverage_maximization retrieval")
        if self.retrieval_model_name not in (None, "coverage_maximization"):
            raise ValueError("Only CoVRAG coverage maximization is supported.")
        self.coverage_gain_threshold = getattr(cfg, 'coverage_gain_threshold', 0)

        self.save_retrieval_info = getattr(cfg, 'save_retrieval_info', False)
        sliding_context_len = getattr(cfg.tasks.prediction, "sliding_context_len", None)
        default_vis_context_length = (
            5 if sliding_context_len is None else int(sliding_context_len)
        )
        retrieval_vis_context_length = getattr(
            cfg, "retrieval_vis_context_length", default_vis_context_length
        )
        self.retrieval_vis_context_length = (
            default_vis_context_length
            if retrieval_vis_context_length is None
            else int(retrieval_vis_context_length)
        )
        self.retrieval_vis_context_length = max(1, self.retrieval_vis_context_length)

        super().__init__(cfg)

    def _build_model(self):

        diffusion_cls = (
            ContinuousDiffusion
            if self.cfg.diffusion.is_continuous
            else DiscreteDiffusion
        )

        self.diffusion_model = diffusion_cls(
            cfg=self.cfg.diffusion,
            backbone_cfg=self.cfg.backbone,
            x_shape=self.x_shape,
            max_tokens=self.max_tokens,
            external_cond_dim=self.external_cond_dim,
        )
        self.register_data_mean_std(self.cfg.data_mean, self.cfg.data_std)

        self.retrieval_model = None
        if self.tasks and self.retrieval_model_name == "coverage_maximization":
            from .retrieval import CoverageMaximizationRetrieval
            dtype = (torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8
                     else torch.float16) if torch.cuda.is_available() else torch.float32
            self.retrieval_model = CoverageMaximizationRetrieval(
                device=self.device,
                dtype=dtype,
                max_len=self.cfg.n_frames,
                vggt_input_window=getattr(self.cfg, "vggt_input_window", 10),
                context_window=self.cfg.tasks.prediction.sliding_context_len,
                memory_condition_length=self.memory_condition_length,
                coverage_gain_threshold=self.coverage_gain_threshold,
                scale_trace_path=getattr(self.cfg, "vggt_scale_trace_path", None),
            )

    # In these pixel-space models, each temporal token is one video frame.
    def _n_frames_to_n_tokens(self, n_frames: int) -> int:
        return n_frames

    # The model can process at most max_frames in one forward pass.
    @property
    def max_frames(self) -> int:
        return self.cfg.max_frames

    @property
    def max_tokens(self) -> int:
        return self._n_frames_to_n_tokens(self.max_frames)

    # Validation rollouts can span more frames than a single forward pass.
    @property
    def n_frames(self) -> int:
        return self.cfg.n_frames

    @property
    def n_context_frames(self) -> int:
        return self.cfg.context_frames

    @property
    def n_tokens(self) -> int:
        return self._n_frames_to_n_tokens(self.n_frames)

    @property
    def n_context_tokens(self) -> int:
        return self._n_frames_to_n_tokens(self.n_context_frames)

    def on_after_batch_transfer(
        self, batch: Dict, dataloader_idx: int
    ) -> Tuple[Tensor, Optional[Tensor], Tensor, Optional[Tensor]]:
        """Normalize pixel-space videos and preserve optional dataset masks."""
        xs = self._normalize_x(batch["videos"])
        conditions = batch.get("conds", None)
        masks = batch.get("masks")
        if masks is None:
            masks = torch.ones(*xs.shape[:2], device=self.device, dtype=torch.bool)
        return xs, conditions, masks, None

    @torch.no_grad()
    def validation_step(self, batch, batch_idx, namespace="validation") -> STEP_OUTPUT:
        """Validation step"""

        if not (
            self.trainer.sanity_checking and not self.cfg.logging.sanity_generation
        ):
            all_videos, retrieval_info_dict = self._sample_all_videos(batch, batch_idx, namespace)
            self._log_videos(all_videos, retrieval_info_dict, namespace)

    def on_validation_epoch_start(self) -> None:
        if self.cfg.logging.deterministic is not None:
            self.generator = torch.Generator(device=self.device).manual_seed(
                self.global_rank
                + self.trainer.world_size * self.cfg.logging.deterministic
            )

    def on_validation_epoch_end(self, namespace="validation") -> None:
        self.generator = None
        self.num_logged_videos = 0

    def test_step(self, *args: Any, **kwargs: Any) -> STEP_OUTPUT:
        return self.validation_step(*args, **kwargs, namespace="test")

    def on_test_epoch_start(self) -> None:
        self.on_validation_epoch_start()

    def on_test_epoch_end(self) -> None:
        self.on_validation_epoch_end(namespace="test")

    def _sample_all_videos(
        self, batch, batch_idx, namespace="validation"
    ) -> Optional[Dict[str, Tensor]]:
        xs, conditions, *_, gt_videos = batch
        all_videos: Dict[str, Tensor] = {"gt": xs}
        retrieval_info_dict = None

        for task in self.tasks:
            sample_fn = (
                self._predict_videos
                if task == "prediction"
                else self._interpolate_videos
            )
            all_videos[task], retrieval_info_dict = sample_fn(xs, conditions=conditions)

        all_videos = {k: v for k, v in all_videos.items() if v is not None}
        all_videos = {k: self._unnormalize_x(v).detach() for k, v in all_videos.items()}

        if "prediction" in all_videos:
            all_videos["prediction"][:, : self.n_context_frames] = all_videos["gt"][
                :, : self.n_context_frames
            ]
        return all_videos, retrieval_info_dict

    def _predict_videos(
        self, xs: Tensor, conditions: Optional[Tensor] = None
    ) -> Tensor:
        """
        Predict the videos with the given context, using sliding window rollouts if necessary.
        Optionally, if cfg.tasks.prediction.keyframe_density < 1, predict the keyframes first,
        then interpolate the missing intermediate frames.
        """
        xs_pred = xs.clone()

        history_guidance = HistoryGuidance.from_config(
            config=self.cfg.tasks.prediction.history_guidance,
            timesteps=self.timesteps,
        )

        density = self.cfg.tasks.prediction.keyframe_density or 1
        keyframe_indices = (
            torch.linspace(0, xs_pred.shape[1] - 1, round(density * xs_pred.shape[1]))
            .round()
            .long()
        )
        given_frames = getattr(self.cfg.tasks.prediction, "given_frames", self.n_context_frames)
        if not self.n_context_frames <= given_frames <= xs.shape[1]:
            raise ValueError("given_frames must cover the initial context and fit the rollout")
        keyframe_indices = torch.cat(
            [torch.arange(given_frames), keyframe_indices]
        ).unique()
        key_conditions = (
            conditions[:, keyframe_indices] if conditions is not None else None
        )

        xs_pred_key, _, retrieval_info_dict = self._predict_sequence(
            xs_pred[:, : self.n_context_tokens],
            length=len(keyframe_indices),
            conditions=key_conditions,
            history_guidance=history_guidance,
            reconstruction_guidance=self.cfg.diffusion.reconstruction_guidance,
            sliding_context_len=self.cfg.tasks.prediction.sliding_context_len
            or self.max_tokens // 2,
            observed_prefix=xs[:, :given_frames] if given_frames > self.n_context_frames else None,
        )
        xs_pred[:, keyframe_indices] = xs_pred_key

        if len(keyframe_indices) < xs_pred.shape[1]:
            context_mask = torch.zeros(xs_pred.shape[:2], device=self.device).bool()
            context_mask[:, keyframe_indices] = True
            xs_pred = self._interpolate_videos(
                context=xs_pred,
                context_mask=context_mask,
                conditions=conditions,
            )

        return xs_pred, retrieval_info_dict

    def _pad_to_max_tokens(self, y: Optional[Tensor]) -> Tensor:
        """Given a tensor y of shape (B, T, ...), pad it at the end across the time dimension to have a length of self.max_tokens."""
        if y is None:
            return y
        if y.shape[1] < self.max_tokens:
            y = torch.cat(
                [
                    y,
                    repeat(
                        y[:, -1:],
                        "b 1 ... -> b t ...",
                        t=self.max_tokens - y.shape[1],
                    ),
                ],
                dim=1,
            )
        return y

    def _interpolate_videos(
        self,
        context: Tensor,
        context_mask: Optional[Tensor] = None,
        conditions: Optional[Tensor] = None,
    ) -> Tensor:
        """
        A general method for frame interpolation. Given a video of any length > 2, when the left and right key frames are known, it (iteratively, if necessary) interpolates the video, filling out all missing frames.

        The logic is as follows:
        1. If the distance between adjacent key frames >= self.max_tokens - 1, it will first infer equally spaced self.max_tokens - 2 frames between the key frames.
        2. Otherwise, it will increase the number of key frames until right before the distance between adjacent key frames > self.max_tokens - 1, then pad the video with with the last key frame (to keep the model input size self.max_tokens).
        3. Repeat the above process until all missing frames are filled.

        Args:
            context (Tensor, "B T C H W"): The video including the context frames.
            context_mask (Optional[Tensor], "B T"): The mask for the context frames. True for the context frames, False otherwise. If None, *only the first and last frames* are considered as key frames. It is assumed that context_mask is identical for all videos in the batch, as "interpolation plan" depends on the context_mask.
            conditions (Optional[Tensor], "B T ..."): The external conditions for the video.
            history_guidance (Optional[HistoryGuidance]): The history guidance object - if None, it will be initialized from the config.
        """
        if context_mask is None:
            context_mask = torch.zeros(
                context.shape[0], context.shape[1], device=self.device
            ).bool()
            context_mask[:, [0, -1]] = True
        else:
            assert context_mask[
                :, [0, -1]
            ].all(), "The first and last frames must be known to interpolate."

        # enable using different history guidance scheme for interpolation
        history_guidance = HistoryGuidance.from_config(
            config=self.cfg.tasks.interpolation.history_guidance,
            timesteps=self.timesteps,
        )

        plan = []
        plan_mask = context_mask[0].clone()
        while not plan_mask.all():
            key_frames = torch.where(plan_mask)[0]
            current_plan = []  # plan for the current iteration
            current_chunk = None  # chunk to be merged with the next chunk
            for left, right in zip(key_frames[:-1], key_frames[1:]):
                if current_chunk is not None:
                    if (
                        len(current_chunk) + right - left <= self.max_tokens
                    ):
                        current_chunk = torch.cat(
                            [
                                current_chunk,
                                torch.arange(
                                    left + 1,
                                    right + 1,
                                    device=self.device,
                                ),
                            ]
                        )
                        continue
                    current_plan.append(current_chunk)
                    current_chunk = None

                if right - left == 1:
                    continue

                if right - left >= self.max_tokens - 1:
                    current_plan.append(
                        torch.linspace(left, right, self.max_tokens, device=self.device)
                        .round()
                        .long()
                    )
                else:
                    current_chunk = torch.arange(left, right + 1, device=self.device)
            if current_chunk is not None:
                current_plan.append(current_chunk)
            for frames in current_plan:
                plan_mask[frames] = True
            plan.append(current_plan)

        xs = context.clone()
        context_mask = context_mask.clone()
        max_batch_size = self.cfg.tasks.interpolation.max_batch_size
        pbar = tqdm(
            total=sum(
                [
                    (
                        (len(frames) + max_batch_size - 1) // max_batch_size
                        if max_batch_size
                        else 1
                    )
                    for frames in plan
                ]
            )
            * self.sampling_timesteps,
            initial=0,
            desc="Interpolating with DFoT",
            leave=False,
        )
        for current_plan in plan:
            current_context = []
            current_context_mask = []
            current_conditions = [] if conditions is not None else None
            for frames in current_plan:
                current_context.append(self._pad_to_max_tokens(xs[:, frames]))
                current_context_mask.append(
                    self._pad_to_max_tokens(context_mask[:, frames])
                )
                if conditions is not None:
                    current_conditions.append(
                        self._pad_to_max_tokens(conditions[:, frames])
                    )
            current_context, current_context_mask, current_conditions = map(
                lambda y: torch.cat(y, 0) if y is not None else None,
                (current_context, current_context_mask, current_conditions),
            )
            xs_pred = []
            # Interpolate the video in parallel,
            # while keeping the batch size smaller than the maximum batch size to avoid memory errors
            max_batch_size = (
                self.cfg.tasks.interpolation.max_batch_size or current_context.shape[0]
            )
            for (
                current_context_chunk,
                current_context_mask_chunk,
                current_conditions_chunk,
            ) in zip(
                current_context.split(max_batch_size, 0),
                current_context_mask.split(max_batch_size, 0),
                (
                    current_conditions.split(max_batch_size, 0)
                    if current_conditions is not None
                    else [None] * (current_context.shape[0] // max_batch_size)
                ),
            ):
                batch_size = current_context_chunk.shape[0]
                xs_pred_chunk, _ = self._sample_sequence(
                    batch_size=batch_size,
                    context=current_context_chunk,
                    context_mask=current_context_mask_chunk.long(),
                    conditions=current_conditions_chunk,
                    history_guidance=history_guidance,
                    pbar=pbar,
                )
                xs_pred.append(xs_pred_chunk)

            xs_pred = torch.cat(xs_pred, 0)
            for frames, pred in zip(current_plan, xs_pred.chunk(len(current_plan), 0)):
                xs[:, frames] = pred[:, : len(frames)]
                context_mask[:, frames] = True
        pbar.close()
        return xs

    def _log_videos(self, all_videos: Dict[str, Tensor], retrieval_info_dict: Dict[int, np.ndarray], namespace: str) -> None:
        """Log videos during validation/test step."""
        all_videos = self.gather_data(all_videos)
        batch_size, n_frames = all_videos["gt"].shape[:2]

        if not (
            is_rank_zero
            and self.logger
            and self.num_logged_videos < self.logging.max_num_videos
        ):
            return

        num_videos_to_log = min(
            self.logging.max_num_videos - self.num_logged_videos,
            batch_size,
        )
        cut_videos = lambda x: x[:num_videos_to_log]
        for task in self.tasks:
            log_video_with_retrieval_info(
                cut_videos(all_videos[task]),
                cut_videos(all_videos["gt"]),
                step=None if namespace == "test" else self.global_step,
                namespace=f"{task}_vis",
                logger=self.logger.experiment,
                indent=self.num_logged_videos,
                raw_dir=self.logging.raw_dir,
                context_frames=(
                    getattr(self.cfg.tasks.prediction, "given_frames", self.n_context_frames)
                    if task == "prediction"
                    else torch.tensor(
                        [0, n_frames - 1], device=self.device, dtype=torch.long
                    )
                ),
                captions=f"{task} | gt",
                retrieval_info_dict=retrieval_info_dict,
                concat_gt=getattr(self.logging, "concat_gt_vis", False),
                gt_border_width=getattr(self.logging, "gt_border_width", 2),
                vis_n_context=(
                    self.n_context_frames if task == "prediction" else None
                ),
            )

        self.num_logged_videos += batch_size

    @torch.no_grad()
    def _process_conditions(
        self,
        conditions: Optional[Tensor],
        noise_levels: Optional[Tensor] = None,
    ) -> Optional[Tensor]:
        """
        Post-process the conditions before feeding them to the model.
        For example, conditions that should be computed relatively (e.g. relative poses)
        should be processed here instead of the dataset.

        Args:
            conditions (Optional[Tensor], "B T ..."): The external conditions for the video.
            noise_levels (Optional[Tensor], "B T"): Current noise levels for each token during sampling
        """

        if conditions is None:
            return conditions
        match self.cfg.external_cond_processing:
            case "mask_first":
                mask = torch.ones_like(conditions)
                mask[:, :1, : self.external_cond_dim] = 0
                return conditions * mask
            case _:
                raise NotImplementedError(
                    f"External condition processing {self.cfg.external_cond_processing} is not implemented."
                )

    def _mask_memory_external_conditions(
        self, conditions: Optional[Tensor]
    ) -> Optional[Tensor]:
        """
        Zero external conditions on memory tokens only.
        Memory-pose conditioning for retrieval attention is passed separately via
        `input_pose_condition`, so we only suppress the main diffusion condition path.
        """
        if (
            conditions is None
            or self.memory_condition_length <= 0
            or not self.mask_memory_external_conditions
        ):
            return conditions
        if conditions.shape[1] < self.memory_condition_length:
            raise ValueError(
                "memory_condition_length must be <= number of condition tokens."
            )
        conditions = conditions.clone()
        conditions[:, -self.memory_condition_length :] = 0
        return conditions

    def _generate_scheduling_matrix(
        self,
        horizon: int,
        padding: int = 0,
    ):
        match self.cfg.scheduling_matrix:
            case "full_sequence":
                scheduling_matrix = np.arange(self.sampling_timesteps, -1, -1)[
                    :, None
                ].repeat(horizon, axis=1)
            case "autoregressive":
                scheduling_matrix = self._generate_pyramid_scheduling_matrix(
                    horizon, self.sampling_timesteps
                )

        scheduling_matrix = torch.from_numpy(scheduling_matrix).long()

        scheduling_matrix = self.diffusion_model.ddim_idx_to_noise_level(
            scheduling_matrix
        )

        # Padded entries have the highest noise level.
        scheduling_matrix = F.pad(
            scheduling_matrix, (0, padding, 0, 0), value=self.timesteps - 1
        )

        return scheduling_matrix

    def _predict_sequence(
        self,
        context: torch.Tensor,
        length: Optional[int] = None,
        conditions: Optional[torch.Tensor] = None,
        guidance_fn: Optional[Callable] = None,
        reconstruction_guidance: float = 0.0,
        history_guidance: Optional[HistoryGuidance] = None,
        sliding_context_len: Optional[int] = None,
        return_all: bool = False,
        observed_prefix: Optional[Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Predict a sequence given context tokens at the beginning, using sliding window if necessary.
        Args
        ----
        context: torch.Tensor, Shape (batch_size, init_context_len, *self.x_shape)
            Initial context tokens to condition on
        length: Optional[int]
            Desired number of tokens in sampled sequence.
            If None, fall back to to self.max_tokens, and
            If bigger than self.max_tokens, sliding window sampling will be used.
        conditions: Optional[torch.Tensor], Shape (batch_size, conditions_len, ...)
            Unprocessed external conditions for sampling, e.g. action or text, optional
        guidance_fn: Optional[Callable]
            Guidance function for sampling
        reconstruction_guidance: float
            Scale of reconstruction guidance (from Video Diffusion Models Ho. et al.)
        history_guidance: Optional[HistoryGuidance]
            History guidance object that handles compositional generation
        sliding_context_len: Optional[int]
            Max context length when using sliding window. -1 to use max_tokens - 1.
            Has no influence when length <= self.max_tokens as no sliding window is needed.
        return_all: bool
            Whether to return all steps of the sampling process.

        Returns
        -------
        xs_pred: torch.Tensor, Shape (batch_size, length, *self.x_shape)
            Predicted sequence with both context and generated tokens
        record: Optional[torch.Tensor], Shape (num_steps, batch_size, length, *self.x_shape)
            Record of all steps of the sampling process
        """
        if length is None:
            length = self.max_tokens
        if sliding_context_len is None:
            if self.max_tokens < length:
                raise ValueError(
                    "when length > max_tokens, sliding_context_len must be specified."
                )
            else:
                sliding_context_len = self.max_tokens - 1
        if sliding_context_len == -1:
            sliding_context_len = self.max_tokens - 1

        batch_size, gt_len, *_ = context.shape
        if sliding_context_len < gt_len:
            raise ValueError(
                "sliding_context_len is expected to be >= length of initial context,"
                f"got {sliding_context_len}. If you are trying to use max context, "
                "consider specifying sliding_context_len=-1."
            )

        chunk_size = self.chunk_size if self.use_causal_mask else self.max_tokens

        observed_length = gt_len if observed_prefix is None else observed_prefix.shape[1]
        if not gt_len <= observed_length <= length:
            raise ValueError("The observed prefix must cover the initial context and fit the rollout")
        # DL3DV initializes the geometry cache with five observed views and grows it one view at a time.
        initial_window = min(5, observed_length)
        xs_pred = observed_prefix[:, :initial_window] if initial_window > gt_len else context
        curr_token = xs_pred.shape[1]
        x_shape = self.x_shape
        record = None
        pbar = tqdm(
            total=self.sampling_timesteps
            * (
                1
                + (length - sliding_context_len - 1)
                // (self.max_tokens - sliding_context_len - self.memory_condition_length)
            ),
            initial=0,
            desc="Predicting with DFoT",
            leave=False,
            disable=True,
        )


        if self.save_retrieval_info:
            retrieval_info_dict = dict()
        else:
            retrieval_info_dict = None


        if retrieval_info_dict is not None:
            for i in range(length):
                retrieval_info_dict[str(i)] = dict()


        while curr_token < length:
            if record is not None:
                raise ValueError("return_all is not supported if using sliding window.")
            observing = curr_token < observed_length
            c = min(5 if observing else sliding_context_len, curr_token)
            h = min(length - curr_token, self.max_tokens - c - self.memory_condition_length)
            if observing:
                h = min(h, 1)
            elif chunk_size > 0:
                h = min(h, chunk_size)
            if h <= 0:
                raise ValueError("The context and memory must leave room for another frame")
            l = c + h + self.memory_condition_length
            pad = torch.zeros((batch_size, h, *x_shape)).to(self.device)
            # context is last c tokens out of the sequence of generated/gt tokens
            # pad to length that's required by _sample_sequence

            random_idx = None
            if self.memory_condition_length > 0:
                random_idx, ctx_coverage_mask, retrieved_coverage_masks, best_gains = self.retrieval_model(
                    self._unnormalize_x(xs_pred),
                    conditions,
                    curr_token,
                    target_span=h,
                    cache_only=observing,
                )
                batch_idx = torch.arange(batch_size, device=self.device).unsqueeze(1)  # [B, 1]
                memory_context = xs_pred[batch_idx, random_idx]
                pad = torch.cat([pad, memory_context], 1)
                memory_cond_slice = conditions[batch_idx, random_idx]
            context = torch.cat([xs_pred[:, -c:], pad], 1)
            # calculate number of model generated tokens (not GT context tokens)
            generated_len = curr_token - max(curr_token - c, gt_len)
            context_mask = torch.ones((batch_size, c), dtype=torch.long)
            if generated_len > 0:
                context_mask[:, -generated_len:] = 2
            pad = torch.zeros((batch_size, h), dtype=torch.long)
            if self.memory_condition_length > 0:
                memory_context_mask = (
                    torch.ones((batch_size, self.memory_condition_length), dtype=torch.long)
                    + 1
                )
                pad = torch.cat([pad, memory_context_mask], 1)

            context_mask = torch.cat([context_mask, pad.long()], 1).to(context.device)

            cond_len = l if self.use_causal_mask else self.max_tokens
            cond_slice = None

            if conditions is not None:
                cond_slice = conditions[
                    :, curr_token - c : curr_token - c + cond_len - self.memory_condition_length
                ]

            input_pose_condition = None
            if self.memory_condition_length > 0:
                cond_slice = torch.cat([cond_slice, memory_cond_slice], 1)
                input_pose_condition = self._prepare_conditions(
                    0, self.memory_condition_length, cond_slice, h
                )
            
            if retrieval_info_dict is not None and self.memory_condition_length > 0:
                vis_ctx_len = self.retrieval_vis_context_length
                all_ctx_indices = np.arange(curr_token - c, curr_token)
                vis_ctx_indices = all_ctx_indices[-vis_ctx_len:]
                retrieval_info_dict[str(curr_token)]['ctx_indices'] = vis_ctx_indices.reshape(1, -1).tolist()
                retrieval_info_dict[str(curr_token)]['retrieved_indices'] = random_idx.tolist()

                # Visualization keeps a fixed context panel size configured by retrieval_vis_context_length.
                ctx_frames = np.zeros((vis_ctx_len, 3, 256, 256))
                all_ctx_frames = self._unnormalize_x(
                    xs_pred[:, curr_token - c:curr_token]
                )[0].detach().cpu().numpy()
                vis_ctx_frames = all_ctx_frames[-vis_ctx_len:]
                ctx_frames[-vis_ctx_frames.shape[0]:] = vis_ctx_frames
                retrieved_frames = self._unnormalize_x(memory_context)[0].detach().cpu().numpy() # [n_retrieved_frames, 3, 256, 256]
                retrieval_info_dict[str(curr_token)]['ctx_frames'] = ctx_frames
                retrieval_info_dict[str(curr_token)]['retrieved_frames'] = retrieved_frames
                if self.retrieval_model_name == 'coverage_maximization':
                    retrieval_info_dict[str(curr_token)]['coverage_vis_mode'] = 'hard'
                    if ctx_coverage_mask is not None:
                        retrieval_info_dict[str(curr_token)]['ctx_coverage_mask'] = ctx_coverage_mask
                    if retrieved_coverage_masks is not None:
                        retrieval_info_dict[str(curr_token)]['retrieved_coverage_masks'] = retrieved_coverage_masks
                    retrieval_info_dict[str(curr_token)]['best_gains'] = best_gains.tolist()
                    selection_stats = getattr(
                        self.retrieval_model, "last_selection_stats", None
                    )
                    if selection_stats is not None:
                        retrieval_info_dict[str(curr_token)]['selection_stats'] = (
                            selection_stats
                        )
            
            if observing:
                xs_pred = observed_prefix[:, :curr_token + h]
                curr_token += h
                continue

            new_pred, record = self._sample_sequence(
                batch_size,
                length=l,
                context=context,
                context_mask=context_mask,
                conditions=cond_slice,
                input_pose_condition=input_pose_condition,
                guidance_fn=guidance_fn,
                reconstruction_guidance=reconstruction_guidance,
                history_guidance=history_guidance,
                return_all=return_all,
                pbar=pbar,
            )
            if self.memory_condition_length > 0:
                xs_pred = torch.cat([xs_pred, new_pred[:, -h-self.memory_condition_length:-self.memory_condition_length]], 1)
            else:
                xs_pred = torch.cat([xs_pred, new_pred[:, -h:]], 1)
            curr_token = xs_pred.shape[1]
        if (
            retrieval_info_dict is not None
            and self.retrieval_model_name == 'coverage_maximization'
        ):
            retrieval_info_dict['depth_map'] = self.retrieval_model.depth_map.detach().cpu().numpy()
            retrieval_info_dict['depth_conf'] = self.retrieval_model.depth_conf.detach().cpu().numpy()
            retrieval_info_dict['depth_masks'] = np.zeros_like(self.retrieval_model.depth_conf.detach().cpu().numpy())

        pbar.close()
        return xs_pred, record, retrieval_info_dict

    def _extend_x_dim(self, x: torch.Tensor) -> torch.Tensor:
        """Extend the tensor by adding dimensions at the end to match x_stacked_shape."""
        return rearrange(x, "... -> ..." + " 1" * len(self.x_shape))
    
    def _prepare_conditions(self, start_frame, memory_condition_length, cond_slice, h):
        input_pose_condition = []
        for i in range(start_frame, self.max_tokens-memory_condition_length):
            input_pose_condition.append(
                self._convert_to_plucker(
                    torch.cat([cond_slice[:, i:i+1], cond_slice[:,-memory_condition_length:]], dim=1).clone(),
                )
            )
        return torch.cat(input_pose_condition, dim=1)

    def _sample_sequence(
        self,
        batch_size: int,
        length: Optional[int] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        conditions: Optional[torch.Tensor] = None,
        input_pose_condition: Optional[torch.Tensor] = None,
        guidance_fn: Optional[Callable] = None,
        reconstruction_guidance: float = 0.0,
        history_guidance: Optional[HistoryGuidance] = None,
        return_all: bool = False,
        pbar: Optional[tqdm] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        The unified sampling method, with length up to maximum token size.
        context of length can be provided along with a mask to achieve conditioning.

        Args
        ----
        batch_size: int
            Batch size of the sampling process
        length: Optional[int]
            Number of frames in sampled sequence
            If None, fall back to length of context, and then fall back to `self.max_tokens`
        context: Optional[torch.Tensor], Shape (batch_size, length, *self.x_shape)
            Context tokens to condition on. Assumed to be same across batch.
            Tokens that are specified as context by `context_mask` will be used for conditioning,
            and the rest will be discarded.
        context_mask: Optional[torch.Tensor], Shape (batch_size, length)
            Mask for context
            0 = To be generated, 1 = Ground truth context, 2 = Generated context
            Some sampling logic may discriminate between ground truth and generated context.
        conditions: Optional[torch.Tensor], Shape (batch_size, length (causal) or self.max_tokens (noncausal), ...)
            Unprocessed external conditions for sampling
        guidance_fn: Optional[Callable]
            Guidance function for sampling
        history_guidance: Optional[HistoryGuidance]
            History guidance object that handles compositional generation
        return_all: bool
            Whether to return all steps of the sampling process
        Returns
        -------
        xs_pred: torch.Tensor, Shape (batch_size, length, *self.x_shape)
            Complete sequence containing context and generated tokens
        record: Optional[torch.Tensor], Shape (num_steps, batch_size, length, *self.x_shape)
            All recorded intermediate results during the sampling process
        """
        x_shape = self.x_shape

        if length is None:
            length = self.max_tokens if context is None else context.shape[1]
        if length > self.max_tokens:
            raise ValueError(
                f"length is expected to <={self.max_tokens}, got {length}."
            )

        if context is not None:
            if context_mask is None:
                raise ValueError("context_mask must be provided if context is given.")
            if context.shape[0] != batch_size:
                raise ValueError(
                    f"context batch size is expected to be {batch_size} but got {context.shape[0]}."
                )
            if context.shape[1] != length:
                raise ValueError(
                    f"context length is expected to be {length} but got {context.shape[1]}."
                )
            if tuple(context.shape[2:]) != tuple(x_shape):
                raise ValueError(
                    f"context shape not compatible with x_stacked_shape {x_shape}."
                )

        if context_mask is not None:
            if context is None:
                raise ValueError("context must be provided if context_mask is given. ")
            if context.shape[:2] != context_mask.shape:
                raise ValueError("context and context_mask must have the same shape.")

        if conditions is not None:
            if self.use_causal_mask and conditions.shape[1] != length:
                raise ValueError(
                    f"for causal models, conditions length is expected to be {length}, got {conditions.shape[1]}."
                )
            elif not self.use_causal_mask and conditions.shape[1] != self.max_tokens:
                raise ValueError(
                    f"for noncausal models, conditions length is expected to be {self.max_tokens}, got {conditions.shape[1]}."
                )

        horizon = length if self.use_causal_mask else self.max_tokens
        padding = horizon - length
        xs_pred = torch.randn(
            (batch_size, horizon, *x_shape),
            device=self.device,
            generator=self.generator,
        )
        xs_pred = torch.clamp(xs_pred, -self.clip_noise, self.clip_noise)

        if context is None:
            context = torch.zeros_like(xs_pred)
            context_mask = torch.zeros_like(
                (batch_size, horizon), dtype=torch.long, device=self.device
            )
        elif padding > 0:
            context_pad = torch.zeros(
                (batch_size, padding, *x_shape), device=self.device
            )
            # NOTE: In context mask, -1 = padding, 0 = to be generated, 1 = GT context, 2 = generated context
            context_mask_pad = -torch.ones(
                (batch_size, padding), dtype=torch.long, device=self.device
            )
            context = torch.cat([context, context_pad], 1)
            context_mask = torch.cat([context_mask, context_mask_pad], 1)

        if history_guidance is None:
            # by default, use conditional sampling
            history_guidance = HistoryGuidance.conditional(
                timesteps=self.timesteps,
            )

        xs_pred = torch.where(self._extend_x_dim(context_mask) >= 1, context, xs_pred)

        scheduling_matrix = self._generate_scheduling_matrix(
            horizon - padding,
            padding,
        )
        scheduling_matrix = scheduling_matrix.to(self.device)
        scheduling_matrix = repeat(scheduling_matrix, "m t -> m b t", b=batch_size)
        # fill context tokens' noise levels as -1 in scheduling matrix
        if not self.is_full_sequence:
            scheduling_matrix = torch.where(
                context_mask[None] >= 1, -1, scheduling_matrix
            )

        # prune scheduling matrix to remove identical adjacent rows
        diff = scheduling_matrix[1:] - scheduling_matrix[:-1]
        skip = torch.argmax((~reduce(diff == 0, "m b t -> m", torch.all)).float())
        scheduling_matrix = scheduling_matrix[skip:]

        record = [] if return_all else None

        if pbar is None:
            pbar = tqdm(
                total=scheduling_matrix.shape[0] - 1,
                initial=0,
                desc="Sampling with DFoT",
                leave=False,
            )

        for m in range(scheduling_matrix.shape[0] - 1):
            from_noise_levels = scheduling_matrix[m]
            to_noise_levels = scheduling_matrix[m + 1]

            # update context mask by changing 0 -> 2 for fully generated tokens
            context_mask = torch.where(
                torch.logical_and(context_mask == 0, from_noise_levels == -1),
                2,
                context_mask,
            )

            xs_pred_prev = xs_pred.clone()
            if return_all:
                record.append(xs_pred.clone())

            conditions_mask = None
            with history_guidance(context_mask) as history_guidance_manager:
                nfe = history_guidance_manager.nfe
                pbar.set_postfix(NFE=nfe)
                xs_pred, from_noise_levels, to_noise_levels, conditions_mask = (
                    history_guidance_manager.prepare(
                        xs_pred,
                        from_noise_levels,
                        to_noise_levels,
                        replacement_fn=self.diffusion_model.q_sample,
                        replacement_only=self.is_full_sequence,
                    )
                )

                if reconstruction_guidance > 0:

                    def composed_guidance_fn(
                        xk: torch.Tensor,
                        pred_x0: torch.Tensor,
                        alpha_cumprod: torch.Tensor,
                    ) -> torch.Tensor:
                        loss = (
                            F.mse_loss(pred_x0, context, reduction="none")
                            * alpha_cumprod.sqrt()
                        )
                        _context_mask = rearrange(
                            context_mask.bool(),
                            "b t -> b t" + " 1" * len(x_shape),
                        )
                        # scale inversely proportional to the number of context frames
                        loss = torch.sum(
                            loss
                            * _context_mask
                            / _context_mask.sum(dim=1, keepdim=True).clamp(min=1),
                        )
                        likelihood = -reconstruction_guidance * 0.5 * loss
                        return likelihood

                else:
                    composed_guidance_fn = guidance_fn

                processed_conditions = self._mask_memory_external_conditions(
                    self._process_conditions(
                        (
                            repeat(
                                conditions,
                                "b ... -> (b nfe) ...",
                                nfe=nfe,
                            ).clone()
                            if conditions is not None
                            else None
                        ),
                        from_noise_levels,
                    )
                )
                xs_pred = self.diffusion_model.sample_step(
                    xs_pred,
                    from_noise_levels,
                    to_noise_levels,
                    processed_conditions,
                    conditions_mask,
                    guidance_fn=composed_guidance_fn,
                    input_pose_condition=repeat(input_pose_condition, "b ... -> (b nfe) ...", nfe=nfe).clone() if input_pose_condition is not None else None,
                )

                xs_pred = history_guidance_manager.compose(xs_pred)

            # only replace the tokens being generated (revert context tokens)
            xs_pred = torch.where(
                self._extend_x_dim(context_mask) == 0, xs_pred, xs_pred_prev
            )
            pbar.update(1)

        if return_all:
            record.append(xs_pred.clone())
            record = torch.stack(record)
        if padding > 0:
            xs_pred = xs_pred[:, :-padding]
            record = record[:, :, :-padding] if return_all else None

        return xs_pred, record

    def _normalize_x(self, xs):
        shape = [1] * (xs.ndim - self.data_mean.ndim) + list(self.data_mean.shape)
        mean = self.data_mean.reshape(shape)
        std = self.data_std.reshape(shape)
        return (xs - mean) / std

    def _unnormalize_x(self, xs):
        shape = [1] * (xs.ndim - self.data_mean.ndim) + list(self.data_mean.shape)
        mean = self.data_mean.reshape(shape)
        std = self.data_std.reshape(shape)
        return xs * std + mean

    def _compile_checkpoint(self, checkpoint: Dict[str, Any]):
        """Converts the state_dict to the format expected by the compiled model."""
        # The saved config can say compile=True even when torch.compile is disabled.
        # Match the actual runtime wrapper, and normalize already-compiled keys once.
        compiled = hasattr(self.diffusion_model, "_orig_mod")
        normalized = {
            k.replace("diffusion_model._orig_mod.", "diffusion_model."): v
            for k, v in checkpoint["state_dict"].items()
        }
        checkpoint["state_dict"] = {
            (k.replace("diffusion_model.", "diffusion_model._orig_mod.") if compiled else k): v
            for k, v in normalized.items()
        }

    def _should_include_in_checkpoint(self, key: str) -> bool:
        return key.startswith("diffusion_model.model") or key.startswith(
            "diffusion_model._orig_mod.model"
        )

    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        self._compile_checkpoint(checkpoint)
        super().on_load_checkpoint(checkpoint)

        new_state_dict = {}
        for key, value in self.state_dict().items():
            if (
                self._should_include_in_checkpoint(key)
                and key in checkpoint["state_dict"]
            ):
                new_state_dict[key] = checkpoint["state_dict"][key]
            else:
                new_state_dict[key] = value

        ignored_keys = [
            key
            for key in checkpoint["state_dict"].keys()
            if not self._should_include_in_checkpoint(key)
        ]
        if ignored_keys:
            rank_zero_print(
                cyan("The following keys are ignored from the checkpoint:"),
                ignored_keys,
            )
        missing_keys = [
            key
            for key in self.state_dict().keys()
            if self._should_include_in_checkpoint(key)
            and key not in checkpoint["state_dict"]
        ]
        if missing_keys:
            rank_zero_print(
                cyan("The following keys are not found in the checkpoint:"),
                missing_keys,
            )
            if self.cfg.checkpoint.strict:
                raise ValueError(
                    "Thus, the checkpoint cannot be loaded. To ignore this error, turn off strict checkpoint loading by setting `algorithm.checkpoint.strict=False`."
                )
            else:
                rank_zero_print(
                    cyan(
                        "Strict checkpoint loading is turned off, so using the initialized value for the missing keys."
                    )
                )
        checkpoint["state_dict"] = new_state_dict

    def _load_ema_weights_to_state_dict(self, checkpoint: Dict[str, Any]) -> None:
        if (
            checkpoint.get("pretrained_ema", False)
            and len(checkpoint["optimizer_states"]) == 0
        ):
            # NOTE: for lightweight EMA-only ckpts for releasing pretrained models,
            # we already have EMA weights in the state_dict
            return
        ema_weights = checkpoint["optimizer_states"][0]["ema"]
        parameter_keys = [
            "diffusion_model." + k for k, _ in self.diffusion_model.named_parameters()
        ]
        assert len(parameter_keys) == len(
            ema_weights
        ), "Number of original weights and EMA weights do not match."
        for key, weight in zip(parameter_keys, ema_weights):
            checkpoint["state_dict"][key] = weight
