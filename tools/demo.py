"""Generate RealEstate10K and DL3DV10K videos from their released inputs."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import imageio.v2 as imageio
import numpy as np
from PIL import Image
import torch

from algorithms.dfot import DFoTVideoPose
from datasets.video.utils.transform import rescale_and_crop
from experiments.base_exp import load_custom_checkpoint


def load_scene(folder, name, n_frames, resolution, given_frames):
    """Read observed RGB frames and the intrinsics and world-to-camera pose for every frame."""
    poses = np.load(folder / f"{name}.npy", allow_pickle=False)
    if poses.shape != (n_frames, 16) or not np.isfinite(poses).all():
        raise ValueError(f"{name}: expected {n_frames} camera poses with 16 finite values each")

    if given_frames == 1:
        with Image.open(folder / f"{name}.png") as image:
            if image.size != (resolution, resolution) or image.mode != "RGB":
                raise ValueError(f"{name}: expected a {resolution} × {resolution} RGB image")
            pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None].float() / 255
    else:
        frames = []
        with imageio.get_reader(folder / f"{name}.mp4", format="FFMPEG") as reader:
            for frame in reader:
                if len(frames) >= given_frames:
                    raise ValueError(f"{name}: expected exactly {given_frames} observed frames")
                rgb = torch.from_numpy(frame.copy()).unsqueeze(0)
                frames.append(rescale_and_crop(rgb, resolution)[0])
        if len(frames) != given_frames:
            raise ValueError(f"{name}: expected {given_frames} observed frames, got {len(frames)}")
        pixels = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float() / 255
    return pixels, torch.from_numpy(poses).float()


@torch.inference_mode()
def generate_demo_videos(cfg, checkpoint, output_dir):
    if checkpoint is None:
        raise ValueError("The demo requires the checkpoint for the selected dataset")
    folder = Path(cfg.demo_inputs)
    scenes = json.loads((folder / "scenes.json").read_text())
    count = cfg.experiment.validation.limit_batch
    if not isinstance(count, int) or not 1 <= count <= len(scenes):
        raise ValueError(f"Choose between 1 and {len(scenes)} demo scenes")
    given_frames = cfg.algorithm.tasks.prediction.get("given_frames", cfg.dataset.context_length)
    if cfg.dataset.name == "realestate10k":
        if given_frames != 1 or cfg.dataset.loop_closing_augmentation_version != 2:
            raise ValueError("The RealEstate10K demos use one input image and the version 2 trajectory")
    elif given_frames != 200 or cfg.dataset.n_frames != 300:
        raise ValueError("The DL3DV10K demos use 200 observed frames and 300 camera poses")
    if not torch.cuda.is_available():
        raise RuntimeError("The CovRAG demo requires an NVIDIA GPU")

    model = DFoTVideoPose(cfg.algorithm)
    load_custom_checkpoint(model, checkpoint)
    model = model.cuda().eval()
    output_dir.mkdir(parents=True, exist_ok=True)
    for index, scene in enumerate(scenes[:count], start=1):
        name = scene["name"]
        pixels, poses = load_scene(folder, name, cfg.dataset.n_frames, cfg.dataset.resolution, given_frames)
        print(f"[{index}/{count}] Generating {name}", flush=True)
        seed = cfg.algorithm.logging.deterministic
        if seed is not None:
            torch.manual_seed(seed)
            model.generator = torch.Generator(device=model.device).manual_seed(seed)
        inputs = torch.zeros(1, len(poses), *pixels.shape[1:], device=model.device)
        inputs[0, :given_frames] = pixels.to(model.device)
        with torch.autocast("cuda", dtype=torch.float16):
            prediction, _ = model._predict_videos(model._normalize_x(inputs), poses[None].to(model.device))
            result = prediction[0] if given_frames == 1 else prediction[0, given_frames:]
            video = model._unnormalize_x(result).clamp(0, 1).mul(255).round().to(torch.uint8)
        if given_frames == 1:
            video[0] = pixels[0].mul(255).round().to(torch.uint8)
        frames = video.permute(0, 2, 3, 1).cpu().numpy()
        path = output_dir / f"{name}.mp4"
        with NamedTemporaryFile(dir=output_dir, suffix=".mp4", delete=False) as handle:
            temporary = Path(handle.name)
        try:
            imageio.mimwrite(temporary, frames, fps=5, codec="libx264", ffmpeg_params=["-crf", "16"])
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"Saved {path}", flush=True)
