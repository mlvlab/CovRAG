"""Read prepared DL3DV10K evaluation frames and camera trajectories."""

import numpy as np
from PIL import Image
import torch

from utils.metadata_paths import resolve_dl3dv_path
from .base_video import BaseAdvancedVideoDataset


class DL3DVVideoDataset(BaseAdvancedVideoDataset):
    def _should_download(self):
        return not (self.metadata_dir / f"{self.split}.pt").is_file()

    def download_dataset(self):
        raise FileNotFoundError(f"Expected prepared DL3DV metadata in {self.metadata_dir}")

    def load_metadata(self):
        metadata = super().load_metadata()
        prefix = self.cfg.get("metadata_path_root", "data/DL3DV-480P")
        for video in metadata:
            video["video_paths"] = resolve_dl3dv_path(video["video_paths"], self.save_dir, prefix)
            video["frame_paths"] = [
                resolve_dl3dv_path(path, self.save_dir, prefix) for path in video["frame_paths"]
            ]
        return metadata

    def load_video(self, video_metadata, start_frame, end_frame=None):
        frames = []
        for path in video_metadata["frame_paths"][start_frame:end_frame]:
            with Image.open(path) as image:
                frames.append(np.array(image.convert("RGB")))
        return torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float().div_(255)

    def load_cond(self, video_metadata, start_frame, end_frame):
        return video_metadata["conds"][start_frame:end_frame]

    def _process_external_cond(self, external_cond):
        return external_cond[::self.frame_skip].float()
