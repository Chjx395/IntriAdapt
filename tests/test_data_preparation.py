"""Check raw-data units, split selection, and the on-disk evaluation contract."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from moge.utils.io import read_depth
from reproduce.data.prepare_7scenes import prepare_7scenes
from reproduce.data.prepare_scannet import prepare_scannet_video
from reproduce.data.prepare_metropolis import prepare_metropolis_val
from reproduce.data.metropolis_front import prepare_metropolis_front


def write_pair(image: Path, depth: Path, size: tuple[int, int], unit: int) -> None:
    image.parent.mkdir(parents=True, exist_ok=True)
    depth.parent.mkdir(parents=True, exist_ok=True)
    Image.new('RGB', size, (100, 120, 140)).save(image)
    values = np.full((size[1], size[0]), 2 * unit, dtype=np.uint16)
    values[0, 0], values[0, 1] = 0, 4 * unit
    Image.fromarray(values).save(depth)


class DataPreparationTests(unittest.TestCase):
    def assert_frame(self, path: Path, shape: tuple[int, int], fx: float) -> None:
        depth = read_depth(path / 'depth.png')
        self.assertEqual(depth.shape, shape)
        self.assertTrue(np.isnan(depth[0, 0]))
        self.assertAlmostEqual(float(depth[0, 1]), 4., places=4)
        self.assertAlmostEqual(float(depth[1, 1]), 2., places=4)
        with Image.open(path / 'image.jpg') as image:
            self.assertEqual(image.size, shape[::-1])
        self.assertAlmostEqual(json.loads((path / 'meta.json').read_text())['intrinsics'][0][0], fx)

    def test_7scenes_test_split_stride_and_millimeters(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp); raw = root / 'raw'; scene = raw / 'chess'
            for sequence in ('seq-01', 'seq-02'):
                for index in range(4):
                    prefix = scene / sequence / f'frame-{index:06d}'
                    write_pair(prefix.with_suffix('.color.png'), prefix.with_suffix('.depth.png'), (640, 480), 1000)
            (scene / 'TestSplit.txt').write_text('sequence1\n')
            prepare_7scenes(raw, root / 'eval', head=300, stride=3, workers=1, scenes=['chess'])
            names = (root / 'eval/.index.txt').read_text().splitlines()
            self.assertEqual(names, ['chess/seq-01/frame-000000', 'chess/seq-01/frame-000003'])
            self.assert_frame(root / 'eval' / names[0], (480, 640), 585 / 640)

    def test_scannet_depth_camera_and_numeric_frame_order(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp); extracted = root / 'raw/scene0001_00/extracted'
            for index in (3, 12):
                write_pair(extracted / 'color' / f'{index}.jpg', extracted / 'depth' / f'{index}.png', (640, 480), 1000)
            intrinsics = extracted / 'intrinsic/intrinsic_depth.txt'; intrinsics.parent.mkdir()
            intrinsics.write_text('580 0 320 0\n0 580 240 0\n0 0 1 0\n0 0 0 1\n')
            prepare_scannet_video(root / 'raw', root / 'eval', workers=1)
            names = (root / 'eval/.index_video.txt').read_text().splitlines()
            self.assertEqual(names, ['scene0001_00/color/000003', 'scene0001_00/color/000012'])
            self.assert_frame(root / 'eval' / names[0], (480, 640), 580 / 640)

    def test_metropolis_depth_scale_and_front_camera(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp); raw = root / 'raw'; metadata = raw / 'val'; metadata.mkdir(parents=True)
            (metadata / 'scene.json').write_text(json.dumps([{'token': 's1', 'name': 'sequenceA'}]))
            (metadata / 'sample.json').write_text(json.dumps([{'token': 't1', 'scene_token': 's1'}]))
            rows = []
            for camera in ('FRONT', 'BACK'):
                rgb = Path(f'sample_data/CAM_{camera}/t1.jpg'); depth = Path(f'sample_data/DEPTH_{camera}/t1.png')
                write_pair(raw / rgb, raw / depth, (1024, 1024), 256)
                rows.extend({'sample_token': 't1', 'filename': str(p)} for p in (rgb, depth))
            (metadata / 'sample_data.json').write_text(json.dumps(rows))
            prepare_metropolis_val(raw, root / 'all-cameras')
            prepare_metropolis_front(root / 'all-cameras', root / 'eval')
            names = (root / 'eval/.index.txt').read_text().splitlines()
            self.assertEqual(names, ['sequenceA/t1_FRONT'])
            self.assert_frame(root / 'eval' / names[0], (1024, 1024), .5)


if __name__ == '__main__':
    unittest.main()
