import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from imageio_ffmpeg import get_ffmpeg_exe
import numpy as np
from PIL import Image

from tools import prepare_dl3dv_demo as prep


class OfficialDemoTests(unittest.TestCase):
    def test_preparation_orders_frames_keeps_prefix_and_repairs_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / 'scene.zip'
            scene = 'test-scene'
            rows = []
            with ZipFile(archive, 'w') as packed:
                for i in range(300, 0, -1):
                    filename = f'frame_{i}.png'
                    c2w = np.eye(4)
                    c2w[1, 3] = i
                    rows.append({'file_path': 'images/' + filename, 'transform_matrix': c2w.tolist()})
                    if i <= 200:
                        image = Image.new('RGB', (16, 16), (i, 0, 255 - i))
                        with io.BytesIO() as png:
                            image.save(png, format='PNG')
                            packed.writestr(f'{scene}/images_8/{filename}', png.getvalue())
                packed.writestr(f'{scene}/transforms.json', json.dumps({
                    'w': 32, 'h': 16, 'fl_x': 16, 'fl_y': 12, 'cx': 16, 'cy': 8, 'frames': rows,
                }))

            target = root / 'examples' / 'dl3dv10k'
            with patch.object(prep, 'SCENE_IDS', (scene,)), patch.object(
                    prep, 'hf_hub_download', return_value=str(archive)) as download:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    list(pool.map(prep.prepare_dl3dv_demo, (target, target)))
                download.assert_called_once_with(repo_id=prep.REPO_ID, filename=f'2K/{scene}.zip',
                                                 repo_type='dataset', revision=prep.REVISION)
                poses = np.load(target / 'scene_01.npy', allow_pickle=False)
                self.assertEqual(poses.shape, (300, 16))
                np.testing.assert_allclose(poses[:, 11], np.arange(1, 301), rtol=1e-6)
                np.testing.assert_array_equal(poses[0, :4], [0.5, 0.75, 0.5, 0.5])
                raw = subprocess.check_output([
                    get_ffmpeg_exe(), '-loglevel', 'error', '-i', str(target / 'scene_01.mp4'),
                    '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1',
                ])
                frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 16, 16, 3)
                self.assertEqual(frames[:, 0, 0].tolist(), [[i, 0, 255 - i] for i in range(1, 201)])
                prep.prepare_dl3dv_demo(target)
                self.assertEqual(download.call_count, 1)
                (target / 'scene_01.npy').write_bytes(b'corrupt')
                prep.prepare_dl3dv_demo(target)
                self.assertEqual(download.call_count, 2)
                np.testing.assert_array_equal(np.load(target / 'scene_01.npy'), poses)

    def test_gated_download_explains_access_and_leaves_no_manifest(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(
                prep, 'hf_hub_download', side_effect=prep.GatedRepoError('restricted')):
            target = Path(directory) / 'demo'
            with self.assertRaisesRegex(RuntimeError, 'hf auth login'):
                prep.prepare_dl3dv_demo(target)
            self.assertFalse((target / 'scenes.json').exists())
