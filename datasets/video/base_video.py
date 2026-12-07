from typing import Literal, List, Dict, Any, Callable, Tuple, Optional
from abc import ABC, abstractmethod
import json
import random
import bisect
from pathlib import Path
from omegaconf import DictConfig
import torch
import torch.nn.functional as F
from torchvision.datasets.video_utils import _VideoTimestampsDataset, _collate_fn
from tqdm import tqdm
from einops import rearrange
from utils.distributed_utils import rank_zero_print
from utils.print_utils import cyan
from datasets.video.utils import read_video, VideoTransform

SPLIT = Literal["validation", "test"]


class BaseVideoDataset(torch.utils.data.Dataset, ABC):
    """
    Common base class for video dataset.
    Methods here are shared between simple and advanced video datasets

    Folder structure of each dataset:
    - {save_dir} (prepared dataset root)
        - /{split}
            - data files (e.g. 000001.mp4, 000001.pt)
        - /metadata
            - {split}.pt
    """

    _ALL_SPLITS = ["validation", "test"]
    metadata: Dict[str, Any]

    def __init__(
        self,
        cfg: DictConfig,
        split: SPLIT = "validation",
    ):
        super().__init__()
        if split not in ("validation", "test"):
            raise ValueError("The released dataset supports validation and test splits only.")
        self.cfg = cfg
        self.split = split
        self.resolution = cfg.resolution
        self.save_dir = Path(cfg.save_dir)
        self.split_dir = self.save_dir / split
        metadata_subdir = getattr(cfg, "metadata_subdir", "metadata")
        self.metadata_dir = self.save_dir / metadata_subdir

        if self._should_download():
            self.download_dataset()
        if not self.metadata_dir.exists():
            self.metadata_dir.mkdir(exist_ok=True, parents=True)
            for split in self._ALL_SPLITS:
                self.build_metadata(split)

        self.metadata = self.load_metadata()
        self.augment_dataset()
        self.transform = self.build_transform()

    def _should_download(self) -> bool:
        """
        Check if the dataset should be downloaded
        """
        return not (self.save_dir / self.split).exists()

    @abstractmethod
    def download_dataset(self) -> None:
        """
        Download dataset from the internet and build it in save_dir
        """
        raise NotImplementedError

    def build_metadata(self, split: SPLIT) -> None:
        """
        Build metadata for the dataset and save it in metadata_dir
        This may vary depending on the dataset.
        Default:
        ```
        {
            "video_paths": List[str],
            "video_pts": List[str],
            "video_fps": List[float],
        }
        ```
        """
        video_paths = sorted(list((self.save_dir / split).glob("**/*.mp4")), key=str)
        dl: torch.utils.data.DataLoader = torch.utils.data.DataLoader(
            _VideoTimestampsDataset(video_paths),
            batch_size=16,
            num_workers=64,
            collate_fn=_collate_fn,
        )
        video_pts: List[torch.Tensor] = (
            []
        )  # each entry is a tensor of shape (num_frames, )
        video_fps: List[float] = []

        with tqdm(total=len(dl), desc=f"Building metadata for {split}") as pbar:
            for batch in dl:
                pbar.update(1)
                batch_pts, batch_fps = list(zip(*batch))
                batch_pts = [
                    torch.as_tensor(pts, dtype=torch.long) for pts in batch_pts
                ]
                video_pts.extend(batch_pts)
                video_fps.extend(batch_fps)

        metadata = {
            "video_paths": video_paths,
            "video_pts": video_pts,
            "video_fps": video_fps,
        }
        torch.save(metadata, self.metadata_dir / f"{split}.pt")

    def subsample(
        self,
        metadata: List[Dict[str, Any]],
        filter_fn: Callable[[Dict[str, Any]], bool],
        filter_msg: str,
    ) -> List[Dict[str, Any]]:
        """
        Subsample the dataset with the given filter function
        """
        before_len = len(metadata)
        metadata = [
            video_metadata for video_metadata in metadata if filter_fn(video_metadata)
        ]
        after_len = len(metadata)
        rank_zero_print(
            cyan(
                f"{self.split}: {after_len} / {before_len} videos will be used after filtering out {filter_msg}"
            ),
        )
        return metadata

    def augment_dataset(self) -> None:
        """
        Augment the dataset
        """
        # pylint: disable=assignment-from-none
        augmentation = self._build_data_augmentation()
        if augmentation is not None:
            self.metadata = self._augment_dataset(self.metadata, *augmentation)

    def _augment_dataset(
        self,
        metadata: List[Dict[str, Any]],
        augment_fn: Callable[[Dict[str, Any]], List[Dict[str, Any]]],
        augment_msg: str,
    ) -> List[Dict[str, Any]]:
        """
        Augment the dataset (corresponds to metadata) with the given augment function

        Args:
            metadata: list of video metadata - stands for the dataset
            augment_fn: function that takes video metadata and returns a list of augmented video metadata
        """
        before_len = len(metadata)
        metadata = [
            augmented_video_metadata
            for video_metadata in metadata
            for augmented_video_metadata in augment_fn(video_metadata)
        ]
        after_len = len(metadata)
        rank_zero_print(
            cyan(
                f"{self.split}: {before_len} -> {after_len} videos after augmenting with {augment_msg}"
            ),
        )
        return metadata

    def _build_data_augmentation(
        self,
    ) -> Optional[Tuple[Callable[[Dict[str, Any]], List[Dict[str, Any]]], str]]:
        """
        Build a data augmentation (composed of augment_fn and augment_msg) that will be applied to the dataset

        if None, no data augmentation will be applied
        """
        return None

    def load_metadata(self) -> List[Dict[str, Any]]:
        """
        Load metadata from metadata_dir
        """
        metadata = torch.load(
            self.metadata_dir / f"{self.split}.pt", weights_only=False
        )
        return [
            {key: metadata[key][i] for key in metadata.keys()}
            for i in range(len(metadata["video_paths"]))
        ]

    def video_length(self, video_metadata: Dict[str, Any]) -> int:
        """
        Return the length of the video at idx
        """
        return len(video_metadata["video_pts"])

    def build_transform(self) -> Callable[[torch.Tensor], torch.Tensor]:
        """
        Build a transform that will be applied to each video frame.
        (e.g. resize, center crop)
        """
        return VideoTransform((self.resolution, self.resolution))

    def load_video(
        self,
        video_metadata: Dict[str, Any],
        start_frame: int,
        end_frame: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Load video from video_idx with given start_frame and end_frame (exclusive)
        if end_frame is None, load until the end of the video
        return shape: (T, C, H, W)
        """
        if end_frame is None:
            end_frame = self.video_length(video_metadata)
        video_path, video_pts = (
            video_metadata["video_paths"],
            video_metadata["video_pts"],
        )
        start_pts = video_pts[start_frame].item()
        end_pts = video_pts[end_frame - 1].item()
        video = read_video(video_path, start_pts, end_pts)
        return video.permute(0, 3, 1, 2) / 255.0


class BaseAdvancedVideoDataset(BaseVideoDataset):
    """
    Base class for video dataset
    that load video clips with given resolution and frame skip
    Videos may be of variable lengths.
    """

    cumulative_sizes: List[int]
    idx_remap: List[int]

    def __init__(
        self,
        cfg: DictConfig,
        split: SPLIT = "validation",
        current_epoch: Optional[int] = None,
    ):
        super().__init__(cfg, split)

        self.external_cond_dim = cfg.external_cond_dim * (
            cfg.frame_skip if cfg.external_cond_stack else 1
        )
        self.n_frames = 1 + (cfg.n_frames - 1) * cfg.frame_skip
        self.frame_skip = cfg.frame_skip
        self.memory_condition_length = getattr(cfg, "memory_condition_length", 0)
        
        for retired in ('reverse_augmentation', 'inplace_rotate_augmentation', 'custom_augmentation'):
            if cfg.get(retired, False):
                raise ValueError(f'{retired} is not part of the CoVRAG release protocols.')
        self.loop_closing_augmentation = getattr(cfg, 'loop_closing_augmentation', False)
        if self.loop_closing_augmentation:
            self.loop_closing_augmentation_version = getattr(cfg, 'loop_closing_augmentation_version', 1)
            if self.loop_closing_augmentation_version not in (1, 2):
                raise ValueError('CoVRAG loop_closing_augmentation_version must be 1 or 2.')
        self.loop_closing_source_frames = self.n_frames

        self.fixed_validation = bool(
            getattr(cfg, "fixed_validation", False)
        ) and self.split in ("validation", "test")
        self.fixed_validation_start_frame = int(
            getattr(cfg, "fixed_validation_start_frame", 0)
        )
        self.fixed_validation_manifest = getattr(
            cfg, "fixed_validation_manifest", None
        )
        self.fixed_validation_samples: Optional[List[Dict[str, Any]]] = None

        if self.fixed_validation_manifest is not None:
            if not self.fixed_validation:
                raise ValueError(
                    "fixed_validation_manifest requires fixed_validation=true "
                    "on the validation or test split"
                )
            self.fixed_validation_samples = self._load_fixed_validation_manifest(
                self.fixed_validation_manifest
            )

        if self.fixed_validation_samples is None:
            if cfg.filter_min_len is None:
                self.filter_min_len = self.loop_closing_source_frames
            else:
                self.filter_min_len = cfg.filter_min_len

            min_len_for_exclude = self.filter_min_len
            if self.fixed_validation and self.fixed_validation_start_frame > 0:
                min_len_for_exclude = max(
                    min_len_for_exclude,
                    self.fixed_validation_start_frame + self.loop_closing_source_frames,
                )
            self.metadata = self.exclude_short_videos(self.metadata, min_len_for_exclude)
        else:
            # Manifest entries have already been validated individually. Keeping the
            # original metadata intact prevents short-video filtering from shifting
            # the stable validation video indices.
            self.filter_min_len = self.loop_closing_source_frames

        self.on_before_prepare_clips()
        # When overriding __init__ in a subclass,
        # no more dataset filtering should be performed after prepare_clips is called (i.e. after super().__init__())
        # Instead, override on_before_prepare_clips to perform additional modifications before prepare_clips
        self.prepare_clips()

    def _load_fixed_validation_manifest(
        self, manifest_path: str
    ) -> List[Dict[str, Any]]:
        path = Path(manifest_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Fixed-validation manifest not found: {path}")

        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        if not isinstance(payload, dict) or not isinstance(payload.get("samples"), list):
            raise ValueError(
                "Fixed-validation manifest must be a JSON object containing a samples list"
            )

        manifest_cfg = payload.get("config", {})
        expected_n_frames = manifest_cfg.get("n_frames")
        if expected_n_frames is not None and int(expected_n_frames) != int(self.cfg.n_frames):
            raise ValueError(
                f"Manifest n_frames={expected_n_frames} does not match "
                f"dataset.n_frames={self.cfg.n_frames}"
            )
        expected_frame_skip = manifest_cfg.get("frame_skip")
        if expected_frame_skip is not None and int(expected_frame_skip) != int(self.cfg.frame_skip):
            raise ValueError(
                f"Manifest frame_skip={expected_frame_skip} does not match "
                f"dataset.frame_skip={self.cfg.frame_skip}"
            )

        samples: List[Dict[str, Any]] = []
        for sample_idx, raw_sample in enumerate(payload["samples"]):
            if not isinstance(raw_sample, dict):
                raise ValueError(f"Manifest sample {sample_idx} must be an object")
            if "original_video_idx" not in raw_sample:
                raise ValueError(
                    f"Manifest sample {sample_idx} is missing original_video_idx"
                )
            original_video_idx = int(raw_sample["original_video_idx"])
            start_frame_index = int(raw_sample.get("start_frame_index", 0))
            if not 0 <= original_video_idx < len(self.metadata):
                raise IndexError(
                    f"Manifest sample {sample_idx} has original_video_idx="
                    f"{original_video_idx}, but metadata has {len(self.metadata)} videos"
                )
            if start_frame_index < 0:
                raise ValueError(
                    f"Manifest sample {sample_idx} has negative start_frame_index="
                    f"{start_frame_index}"
                )

            video_metadata = self.metadata[original_video_idx]
            video_length = self.video_length(video_metadata)
            max_start = video_length - self.loop_closing_source_frames
            if start_frame_index > max_start:
                raise ValueError(
                    f"Manifest sample {sample_idx} (original_video_idx="
                    f"{original_video_idx}) requests start_frame_index={start_frame_index}, "
                    f"but valid range is 0..{max_start} for video_length={video_length}"
                )

            expected_scene_id = raw_sample.get("scene_id")
            video_path = video_metadata.get("video_paths")
            actual_scene_id = Path(video_path).name if video_path is not None else None
            if (
                expected_scene_id is not None
                and actual_scene_id is not None
                and str(expected_scene_id) != actual_scene_id
            ):
                raise ValueError(
                    f"Manifest sample {sample_idx} scene mismatch: "
                    f"expected {expected_scene_id}, metadata index {original_video_idx} "
                    f"contains {actual_scene_id}"
                )

            sample = dict(raw_sample)
            sample["sample_idx"] = sample_idx
            sample["original_video_idx"] = original_video_idx
            sample["start_frame_index"] = start_frame_index
            sample["video_length"] = video_length
            if actual_scene_id is not None:
                sample["scene_id"] = actual_scene_id
            samples.append(sample)

        if not samples:
            raise ValueError(f"Fixed-validation manifest contains no samples: {path}")
        return samples

    def get_fixed_validation_sample(self, idx: int) -> Optional[Dict[str, Any]]:
        """Return normalized manifest metadata for an evaluation sample, if enabled."""
        if self.fixed_validation_samples is None:
            return None
        if not 0 <= idx < len(self.fixed_validation_samples):
            raise IndexError(idx)
        return dict(self.fixed_validation_samples[idx])

    @property
    def use_evaluation_subdataset(self) -> bool:
        """
        Check if using deterministic subdataset for evaluation
        """
        return self.cfg.num_eval_videos is not None

    def on_before_prepare_clips(self) -> None:
        """
        Additional setup before preparing clips (e.g. excluding invalid videos)
        """
        return

    def prepare_clips(self) -> None:
        """
        Compute cumulative sizes for the dataset and update self.cumulative_sizes
        Shuffle the dataset with a fixed seed
        """
        n_videos = len(self.metadata)
        if self.fixed_validation_samples is not None:
            # __getitem__ resolves each manifest row directly. A video may appear
            # multiple times with different start frames, so the regular one-row-
            # per-video cumulative mapping is intentionally bypassed.
            self.cumulative_sizes = list(range(1, n_videos + 1))
            self.idx_remap = list(range(len(self.fixed_validation_samples)))
            return
        if self.fixed_validation:
            # One "clip" per video at fixed_validation_start_frame (see __getitem__); metadata order, no shuffling.
            if n_videos == 0:
                self.cumulative_sizes = []
            else:
                self.cumulative_sizes = list(range(1, n_videos + 1))
        else:
            num_clips = torch.as_tensor(
                [
                    max(
                        self.video_length(video_metadata)
                        - self.loop_closing_source_frames
                        + 1,
                        1,
                    )
                    for video_metadata in self.metadata
                ]
            )
            self.cumulative_sizes = num_clips.cumsum(0).tolist()
        self.idx_remap = self._build_idx_remap()
        if self.use_evaluation_subdataset:
            self.idx_remap = self.idx_remap[:self.cfg.num_eval_videos]

    def _build_idx_remap(self) -> List[int]:
        """Choose fixed or deterministically shuffled evaluation clips."""
        if self.fixed_validation:
            return list(range(len(self.metadata)))
        elif self.use_evaluation_subdataset:
            # deterministically choose one clip per video for evaluation
            if self.cfg.num_eval_videos > len(self.cumulative_sizes):
                rank_zero_print(
                    cyan(
                        f"There are less clips ({len(self.cumulative_sizes)}) in the dataset than the number of requested evaluation clips ({self.cfg.num_eval_videos})"
                    )
                )
            random.seed(0)
            idx_remap = []
            for start, end in zip(
                [0] + self.cumulative_sizes[:-1], self.cumulative_sizes
            ):
                idx_remap.append(random.randrange(start, end))
            random.shuffle(idx_remap)
            return idx_remap

        else:
            # shuffle but keep the same order for each epoch, so validation sample is diverse yet deterministic
            idx_remap = list(range(self.cumulative_sizes[-1]))
            random.seed(0)
            random.shuffle(idx_remap)
            return idx_remap

    def exclude_short_videos(
        self, metadata: List[Dict[str, Any]], min_frames: int
    ) -> List[Dict[str, Any]]:
        """
        Exclude videos that are shorter than n_frames
        """

        return self.subsample(
            metadata,
            lambda video_metadata: self.video_length(video_metadata) >= min_frames,
            f"videos shorter than {min_frames} frames",
        )

    def get_clip_location(self, idx: int) -> Tuple[int, int]:
        idx = self.idx_remap[idx]
        video_idx = bisect.bisect_right(self.cumulative_sizes, idx)
        if video_idx == 0:
            clip_idx = idx
        else:
            clip_idx = idx - self.cumulative_sizes[video_idx - 1]
        return video_idx, clip_idx

    @abstractmethod
    def load_cond(
        self, video_metadata: Dict[str, Any], start_frame: int, end_frame: int
    ) -> torch.Tensor:
        raise NotImplementedError

    def load_video_and_cond(
        self,
        video_metadata: Dict[str, Any],
        start_frame: int,
        end_frame: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Load video and conditions from video_idx with given start_frame and end_frame (exclusive)
        """
        video = self.load_video(video_metadata, start_frame, end_frame)
        cond = self.load_cond(video_metadata, start_frame, end_frame)
        return video, cond

    def __len__(self) -> int:
        return len(self.idx_remap)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.fixed_validation_samples is not None:
            if not 0 <= idx < len(self.fixed_validation_samples):
                raise IndexError(idx)
            sample_spec = self.fixed_validation_samples[idx]
            video_idx = sample_spec["original_video_idx"]
            clip_idx = 0
        else:
            sample_spec = None
            video_idx, clip_idx = self.get_clip_location(idx)
        video_metadata = self.metadata[video_idx]
        video_length = self.video_length(video_metadata)
        if sample_spec is not None:
            start_frame = sample_spec["start_frame_index"]
        elif self.fixed_validation:
            s = self.fixed_validation_start_frame
            start_frame = min(max(0, s), max(0, video_length - 1))
        else:
            start_frame = clip_idx
        end_frame = min(
            start_frame + self.loop_closing_source_frames, video_length
        )
        video, cond = None, None
        if self.external_cond_dim > 0:
            video, cond = self.load_video_and_cond(
                video_metadata, start_frame, end_frame
            )
        else:
            video = self.load_video(video_metadata, start_frame, end_frame)

        lens = [len(x) for x in (video, cond) if x is not None]
        assert len(set(lens)) == 1, "video and cond must have the same length"
        pad_len = self.loop_closing_source_frames - lens[0]

        nonterminal = torch.ones(self.loop_closing_source_frames, dtype=torch.bool)
        if pad_len > 0:
            if video is not None:
                video = F.pad(video, (0, 0, 0, 0, 0, 0, 0, pad_len)).contiguous()
            if cond is not None:
                cond = F.pad(cond, (0, 0, 0, pad_len)).contiguous()
            nonterminal[-pad_len:] = 0

        if self.frame_skip > 1:
            if video is not None:
                video = video[:: self.frame_skip]
            nonterminal = nonterminal[:: self.frame_skip]
        if cond is not None:
            cond = self._process_external_cond(cond)
            if self.loop_closing_augmentation:
                n_aug_frames = video.shape[0]
                even_indices = torch.arange(0, n_aug_frames, 2)
                odd_indices = torch.arange(1, n_aug_frames, 2)
                if self.loop_closing_augmentation_version == 1:
                    frame_indices = torch.cat([even_indices.flip(0), odd_indices])
                else:
                    frame_indices = torch.cat([even_indices, odd_indices.flip(0)])
                video = video[frame_indices]
                cond = cond[frame_indices]
                nonterminal = nonterminal[frame_indices]

        output = {
            "videos": self.transform(video) if video is not None else None,
            "conds": cond,
            "nonterminal": nonterminal,
        }
        return {key: value for key, value in output.items() if value is not None}

    def _process_external_cond(self, external_cond: torch.Tensor) -> torch.Tensor:
        """
        Post-processes external condition.
        Args:
            external_cond: (T, *) tensor, T = self.n_frames
        Returns:
            processed_cond: (T', *) tensor, T' = number of frames after frame skip
        By default:
            shifts external condition by self.frame_skip - 1
            so that each frame has condition corresponding to
            current and previous frames
            then stacks the conditions for skipping frames
        """
        if self.frame_skip == 1:
            return external_cond
        external_cond = F.pad(external_cond, (0, 0, self.frame_skip - 1, 0), value=0.0)
        return rearrange(external_cond, "(t fs) d -> t (fs d)", fs=self.frame_skip)
