"""Inference and adaptation CLI. Intrinsics are explicit, never guessed."""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def read_images(path: Path):
    import numpy as np
    import torch
    from PIL import Image
    paths = [path] if path.is_file() else sorted(p for p in path.iterdir() if p.suffix.lower() in {'.png','.jpg','.jpeg','.webp'})
    assert paths, f'No RGB images found in {path}'
    images = [torch.from_numpy(np.asarray(Image.open(p).convert('RGB')).copy()).permute(2,0,1).float()/255 for p in paths]
    assert len({tuple(x.shape) for x in images}) == 1, 'All frames must have the same image size'
    return paths, torch.stack(images)


def read_intrinsics(path: Path, height: int, width: int):
    import torch
    data = json.loads(path.read_text())
    assert data['convention'] in {'normalized', 'pixels'}
    matrix = torch.tensor(data['K'], dtype=torch.float32)
    assert matrix.shape == (3,3)
    if data['convention'] == 'pixels':
        matrix = torch.diag(torch.tensor([1/width, 1/height, 1.])) @ matrix
    return matrix


def main() -> None:
    parser = argparse.ArgumentParser(description='IntriAdapt RGB + known-intrinsics inference')
    parser.add_argument('command', choices=['infer','adapt'])
    parser.add_argument('--model', choices=['moge2','unidepthv2','mapanything'], required=True)
    parser.add_argument('--checkpoint', help='Local base checkpoint or Hugging Face model ID')
    parser.add_argument('--images', type=Path, required=True, help='One image or directory of same-camera frames')
    parser.add_argument('--intrinsics', type=Path, required=True, help='JSON with K and convention: pixels or normalized')
    parser.add_argument('--adapter', type=Path, help='Load an adapter for held-out inference')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--learning-rate', type=float, default=3e-5)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--force-projection', action='store_true', help='MoGe2 final reprojection; OFF for Table XI')
    args = parser.parse_args()
    assert not args.output.exists(), f'Output exists: {args.output}; use a fresh directory'
    from .models import AdaptConfig, IntriAdapt, seed_everything
    seed_everything(args.seed)
    paths, images = read_images(args.images)
    intrinsics = read_intrinsics(args.intrinsics, *images.shape[-2:])
    model = IntriAdapt(args.model, args.checkpoint, args.device)
    if args.command == 'adapt':
        assert args.adapter is None, 'adapt starts from the base model; --adapter is for infer'
        history = model.adapt(images, intrinsics, AdaptConfig(steps=args.steps, learning_rate=args.learning_rate, batch_size=args.batch_size, seed=args.seed))
        args.output.mkdir(parents=True)
        model.save_adapter(args.output/'adapter.pt')
        (args.output/'loss.json').write_text(json.dumps(history,indent=2,allow_nan=False)+'\n')
    else:
        import numpy as np
        if args.adapter is not None:
            model.load_adapter(args.adapter)
        outputs = model.predict(images, intrinsics, args.force_projection)
        args.output.mkdir(parents=True)
        for index,(path,pred) in enumerate(zip(paths,outputs)):
            np.savez_compressed(args.output/f'{index:05d}_{path.stem}.npz', depth=pred['depth_metric'].cpu().numpy(), points=pred['points_metric'].cpu().numpy(), intrinsics=pred['intrinsics'].cpu().numpy())
    print(args.output.resolve())


if __name__ == '__main__':
    main()
