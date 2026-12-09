"""Content fingerprints used to keep resumed evaluations consistent."""
from __future__ import annotations

import hashlib
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_fingerprint(path: Path) -> dict[str, str]:
    if path.is_file():
        return {path.name: sha256(path)}
    assert path.is_dir(), (
        f'Local checkpoint not found: {path}. Run reproduce/download_models.py first.'
    )
    files = sorted(p for p in path.iterdir()
                   if p.is_file() and p.suffix in {'.json', '.pt', '.pth', '.bin', '.safetensors'})
    assert any(p.suffix in {'.pt', '.pth', '.bin', '.safetensors'} for p in files), (
        f'No model weights in {path}'
    )
    return {p.name: sha256(p) for p in files}


def adapter_fingerprints(directory: Path, datasets: list[str]) -> dict:
    result = {}
    for name in datasets:
        path = directory / f'{name}_lora.pt'
        result[name] = {'weights': sha256(path)}
        metadata = path.with_suffix('.json')
        if metadata.is_file():
            result[name]['metadata'] = sha256(metadata)
    return result


def code_fingerprint(root: Path) -> str:
    files = {p for folder in ('intriadapt', 'baselines', 'moge')
             for p in (root / folder).rglob('*.py')}
    files.update(root / name for name in (
        'reproduce/evaluate.py', 'reproduce/provenance.py',
        'reproduce/upstreams.json', 'reproduce/release_environment.json',
    ))
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update((str(path.relative_to(root)) + '\0' + sha256(path) + '\n').encode())
    return digest.hexdigest()
