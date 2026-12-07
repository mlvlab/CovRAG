"""Prepare the three DL3DV demo inputs locally from the official gated dataset."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from filelock import FileLock
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError
from imageio_ffmpeg import get_ffmpeg_exe
import numpy as np
from PIL import Image
import torch


REPO_ID = 'DL3DV/DL3DV-ALL-480P'
REVISION = '5902ed6d707cc13a7779907c1e096676f7707971'
SCENE_IDS = (
    'eb6af3becf2b369a5d075dc52ec43a9ce9a6b120e4dbde16d3540f7f44c8edbd',
    '22578f4f6f51f6e3868cced18aaf6113f1d446a5e80ba7a677b3c769ee6d3c0c',
    'a338696abef7d308aadd43689bc97419ed48a59d952daacdee7dfdc251094ee0',
)


def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _prepared(target):
    try:
        scenes = json.loads((target / 'scenes.json').read_text())
        if [scene['video_id'] for scene in scenes] != list(SCENE_IDS):
            return False
        for number, scene in enumerate(scenes, 1):
            name = f'scene_{number:02}'
            if scene['name'] != name or scene['source_revision'] != REVISION:
                return False
            for suffix in ('mp4', 'npy'):
                if _sha256(target / f'{name}.{suffix}') != scene[f'{suffix}_sha256']:
                    return False
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return True


def _scene_archive(scene_id):
    try:
        return hf_hub_download(repo_id=REPO_ID, filename=f'2K/{scene_id}.zip',
                               repo_type='dataset', revision=REVISION)
    except HfHubHTTPError as exc:
        if not isinstance(exc, GatedRepoError) and (
                exc.response is None or exc.response.status_code not in (401, 403)):
            raise
        raise RuntimeError(
            f'Request access and accept the dataset terms at https://huggingface.co/datasets/{REPO_ID}, '
            'then run hf auth login with the approved account and retry.'
        ) from exc


def _write_context(archive, image_paths, output):
    with archive.open(image_paths[0]) as stream, Image.open(stream) as image:
        width, height = image.size
    command = [
        get_ffmpeg_exe(), '-loglevel', 'error', '-nostdin', '-f', 'rawvideo',
        '-pix_fmt', 'rgb24', '-s', f'{width}x{height}', '-r', '5', '-i', 'pipe:0',
        '-an', '-c:v', 'libx264rgb', '-threads', '3', '-crf', '0',
        '-pix_fmt', 'rgb24', '-movflags', '+faststart', str(output),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for path in image_paths:
            with archive.open(path) as stream, Image.open(stream) as image:
                if image.size != (width, height):
                    raise ValueError(f'Inconsistent image resolution at {path}')
                process.stdin.write(image.convert('RGB').tobytes())
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError(f'FFmpeg could not encode {output.name}')


def _prepare_scene(output, scene_id, number):
    name = f'scene_{number:02}'
    print(f'Preparing DL3DV10K input {number}/{len(SCENE_IDS)} ({name})', flush=True)
    video_path = output / f'{name}.mp4'
    pose_path = output / f'{name}.npy'
    with ZipFile(_scene_archive(scene_id)) as archive:
        metadata = json.loads(archive.read(f'{scene_id}/transforms.json'))

        def frame_number(frame):
            return int(PurePosixPath(frame['file_path']).stem.removeprefix('frame_'))

        frames = sorted(metadata['frames'], key=frame_number)[:300]
        if len(frames) != 300 or len({frame_number(frame) for frame in frames}) != 300:
            raise ValueError(f'Expected 300 distinct camera frames for {scene_id}')
        width, height = metadata['w'], metadata['h']
        intrinsics = torch.tensor([
            metadata['fl_x'] / width, metadata['fl_y'] / height,
            metadata['cx'] / width, metadata['cy'] / height,
        ], dtype=torch.float32)
        axes = torch.diag(torch.tensor([1., -1., -1., 1.]))
        poses = []
        for frame in frames:
            c2w = torch.tensor(frame['transform_matrix'], dtype=torch.float32)
            w2c = torch.linalg.inv(axes @ c2w @ axes)
            poses.append(torch.cat((intrinsics, w2c[:3].reshape(-1))))
        poses = torch.stack(poses).numpy()
        if not np.isfinite(poses).all():
            raise ValueError(f'Invalid camera pose in {scene_id}')
        np.save(pose_path, poses, allow_pickle=False)
        images = [f"{scene_id}/images_8/{PurePosixPath(frame['file_path']).name}" for frame in frames[:200]]
        _write_context(archive, images, video_path)
    return {'name': name, 'video_id': scene_id, 'source_start_frame': 0, 'source_revision': REVISION,
            'mp4_sha256': _sha256(video_path), 'npy_sha256': _sha256(pose_path)}


def prepare_dl3dv_demo(target: Path) -> None:
    """Populate target from the user's cached or access-approved official scene archives."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(target.parent / f'.{target.name}.lock')):
        if _prepared(target):
            return
        with TemporaryDirectory(dir=target.parent, prefix=f'.{target.name}-') as directory:
            staging = Path(directory)
            scenes = [_prepare_scene(staging, scene_id, number)
                      for number, scene_id in enumerate(SCENE_IDS, 1)]
            manifest = staging / 'scenes.json'
            manifest.write_text(json.dumps(scenes, indent=2) + '\n')
            target.mkdir(exist_ok=True)
            for scene in scenes:
                for suffix in ('mp4', 'npy'):
                    filename = f"{scene['name']}.{suffix}"
                    (staging / filename).replace(target / filename)
            manifest.replace(target / manifest.name)
