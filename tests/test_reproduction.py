import importlib.util
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]

def load_script(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'reproduce'/f'{name}.py')
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module

class ReproductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (ROOT/'.local').mkdir(exist_ok=True)

    def test_table_comparison_detects_changed_result(self):
        table=load_script('table11')
        with tempfile.TemporaryDirectory(dir=ROOT/'.local') as directory:
            root=Path(directory);results=root/'results'
            expected=table.table_reference()
            for method_index,(model,variant) in enumerate(table.METHODS):
                for dataset_index,dataset in enumerate(table.DATASETS):
                    data={group:dict(zip(['rel','delta103'],[value/100 for value in expected[group_index*6+method_index][dataset_index*2:dataset_index*2+2]])) for group_index,group in enumerate(table.GROUPS)}
                    path=results/model/variant/f'{dataset}.json';path.parent.mkdir(parents=True,exist_ok=True)
                    path.write_text(json.dumps(data))
            report=table.compare(results,root/'pass',tolerance=.011)
            self.assertTrue(report['passed']);self.assertEqual(report['checked_cells'],576)
            path=results/'moge2/ours/KITTI_09_26.json'
            data=json.loads(path.read_text());data['points_metric']['rel']+=.01
            path.write_text(json.dumps(data))
            report=table.compare(results,root/'fail',tolerance=.011)
            self.assertFalse(report['passed']);self.assertEqual(report['mismatch_count'],2)

    def test_scannet_split_and_missing_data(self):
        evaluate=load_script('evaluate')
        config=json.loads((ROOT/'configs/table11.json').read_text())
        self.assertEqual(config['datasets']['ScanNet_v2']['sequence_count'],52)
        with self.assertRaisesRegex(AssertionError,'missing frame directories'):
            evaluate.preflight(config,Path('/nonexistent-data'),['ScanNet_v2'])
        config['datasets']['ScanNet_v2']['sequence_count']=56
        with self.assertRaisesRegex(AssertionError,'52 sequences, configured protocol expects 56'):
            evaluate.preflight(config,Path('/nonexistent-data'),['ScanNet_v2'])

    def test_running_mean_camera_grouping(self):
        import numpy as np
        builder=load_script('build_splits')
        items=[]
        for index,fx in enumerate([.900,.904,.906]):
            camera=np.eye(3);camera[0,0]=fx
            items.append((str(index),camera))
        self.assertEqual([len(g) for g in builder._cluster_by_intrinsics(items,.005,'first')],[2,1])
        self.assertEqual([len(g) for g in builder._cluster_by_intrinsics(items,.005,'mean')],[3])

    def test_split_checksums_and_scannet_membership(self):
        manifest=json.loads((ROOT/'reproduce/splits/manifest.json').read_text())
        for dataset,record in manifest.items():
            raw=(ROOT/f'reproduce/splits/{dataset}.txt').read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(),record['sha256'])
            self.assertEqual(len(raw.decode().splitlines()),record['frame_count'])
        names={str(Path(row).parent) for row in (ROOT/'reproduce/splits/ScanNet_v2.txt').read_text().splitlines()}
        self.assertEqual(len(names),52)
        self.assertIn('scene0806_00/color',names)
        self.assertTrue(names.isdisjoint({'scene0736_00/color','scene0737_00/color','scene0739_00/color','scene0788_00/color'}))

    def test_intrinsics_conversion_and_supported_camera(self):
        import torch
        from intriadapt.cli import read_intrinsics
        from intriadapt.models import check_adaptation_camera
        images=torch.zeros(2,3,24,32)
        with tempfile.TemporaryDirectory(dir=ROOT/'.local') as directory:
            p=Path(directory)/'K.json';p.write_text(json.dumps({'K':[[24,0,16],[0,24,12],[0,0,1]],'convention':'pixels'}))
            k=read_intrinsics(p,24,32)
            torch.testing.assert_close(k,torch.tensor([[.75,0,.5],[0,1,.5],[0,0,1.]]))
            check_adaptation_camera(images,k)
            offcenter=k.clone();offcenter[0,2]=.4
            with self.assertRaisesRegex(AssertionError,'centered'):check_adaptation_camera(images,offcenter)
            nonsquare=k.clone();nonsquare[1,1]=1.2
            with self.assertRaisesRegex(AssertionError,'square'):check_adaptation_camera(images,nonsquare)

    def test_ray_geometry_and_sequence_weighting(self):
        import torch
        from baselines._fov_tta_utils import get_gt_rays
        from moge.utils.tools import key_average
        rays=get_gt_rays(torch.tensor([90.]),3,3,torch.device('cpu'),torch.float32)
        torch.testing.assert_close(rays[0,1,1],torch.tensor([0.,0.,1.]))
        torch.testing.assert_close(torch.linalg.vector_norm(rays,dim=-1),torch.ones(1,3,3))
        expected=torch.tensor([-2/3,-2/3,1.]);expected/=expected.norm()
        torch.testing.assert_close(rays[0,0,0],expected)
        long_sequence=key_average([{'metric':{'rel':.1}}]*9)
        short_sequence=key_average([{'metric':{'rel':.3}}])
        self.assertAlmostEqual(key_average([long_sequence,short_sequence])['metric']['rel'],.2)

if __name__=='__main__':unittest.main()
