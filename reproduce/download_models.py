"""Download pinned public base checkpoints; adapter weights ship in adapters/."""
import argparse
import hashlib
import json
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--model',choices=['moge2','unidepthv2','mapanything','all'],default='all')
parser.add_argument('--output',type=Path,default=ROOT/'checkpoints')
args=parser.parse_args()
for model,spec in json.loads((ROOT/'reproduce/base_models.json').read_text()).items():
    if args.model not in {'all',model}:continue
    folder=args.output/model
    if model=='moge2':
        path=Path(hf_hub_download(repo_id=spec['repo_id'],revision=spec['revision'],filename=spec['filename'],local_dir=folder))
        digest=hashlib.sha256()
        with path.open('rb') as file:
            for chunk in iter(lambda:file.read(8*1024*1024),b''):digest.update(chunk)
        assert digest.hexdigest()==spec['recorded_sha256'], 'MoGe2 base checkpoint differs from the paper run'
    else:
        snapshot_download(repo_id=spec['repo_id'],revision=spec['revision'],allow_patterns=spec['files'],local_dir=folder)
    print(model,folder)
