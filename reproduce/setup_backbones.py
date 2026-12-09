"""Fetch exact external source revisions without installing unrelated model stacks."""
import argparse
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--model',choices=['all','unidepthv2','mapanything'],default='all')
args=parser.parse_args()
selected={'all':['UniDepth','MapAnything'],'unidepthv2':['UniDepth'],'mapanything':['MapAnything']}[args.model]
for name,spec in json.loads((ROOT/'reproduce/upstreams.json').read_text()).items():
    if name not in selected:continue
    directory=ROOT/spec['directory']
    if directory.exists():
        commit=subprocess.check_output(['git','-C',str(directory),'rev-parse','HEAD'],text=True).strip()
        assert commit==spec['commit'], f'{name}: unexpected checkout {commit}; expected {spec["commit"]}'
        assert not subprocess.check_output(['git','-C',str(directory),'status','--porcelain'],text=True).strip(), f'{name}: dirty checkout'
    else:
        directory.parent.mkdir(exist_ok=True,parents=True)
        subprocess.run(['git','init',str(directory)],check=True)
        subprocess.run(['git','-C',str(directory),'remote','add','origin',spec['url']],check=True)
        subprocess.run(['git','-C',str(directory),'fetch','--depth','1','origin',spec['commit']],check=True)
        subprocess.run(['git','-C',str(directory),'checkout','--detach','FETCH_HEAD'],check=True)
    print(name,spec['commit'])
