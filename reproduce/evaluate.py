"""Run the six Table XI variants with the paper metric implementation."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def preflight(config: dict, data_root: Path, datasets: list[str]) -> dict:
    """Validate all indices before loading any large model or creating outputs."""
    import hashlib
    manifest=json.loads((ROOT/config.get('split_manifest','reproduce/splits/manifest.json')).read_text())
    report={}
    for name in datasets:
        item=config['datasets'][name];split=ROOT/item['split'];raw=split.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==manifest[name]['sha256'], f'Split checksum changed: {name}'
        lines=[line.strip() for line in raw.decode().splitlines() if line.strip()]
        seqs=sorted({str(Path(line).parent) for line in lines})
        assert len(seqs)==item['sequence_count'], (
            f'{name}: index has {len(seqs)} sequences, configured protocol expects {item["sequence_count"]}.'
        )
        missing=[line for line in lines if not (data_root/item['root']/line/'meta.json').is_file()]
        assert not missing, f'{name}: {len(missing)} missing frame directories; first: {missing[:3]}'
        # Camera grouping tolerance applies to source-camera K.
        # Target-view rectification can amplify its numerical variation.
        import math
        cameras=[json.loads((data_root/item['root']/line/'meta.json').read_text())['intrinsics'] for line in lines]
        reference=cameras[0]
        for line,camera in zip(lines,cameras):
            assert len(camera)==3 and all(len(row)==3 for row in camera), f'Invalid intrinsics: {name}/{line}'
            assert all(math.isfinite(camera[i][j]) and abs(camera[i][j]-reference[i][j])<=.005 for i in range(3) for j in range(3)), f'Source-camera mismatch: {name}/{line}'
        assert len(seqs)>config['adapt_pool_size']
        report[name]={'split_sha256':manifest[name]['sha256'],'sequence_count':len(seqs),
            'adapt_sequence':seqs[config['adapt_sequence_index']],
            'held_out_sequences':seqs[config['adapt_pool_size']:],
            'split_protocol':config['split_protocol']}
    return report


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=['moge2','unidepthv2','mapanything'],required=True)
    parser.add_argument('--variant',choices=['baseline','ours','both'],default='both')
    parser.add_argument('--checkpoint',type=Path,help='Local checkpoint from reproduce/download_models.py')
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--adapter-dir',type=Path,help='Directory with {dataset}_lora.pt; otherwise train from the base model')
    parser.add_argument('--config',type=Path,default=ROOT/'configs/table11.json')
    parser.add_argument('--datasets',nargs='+',help='Default: all seven datasets')
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--smoke',action='store_true',help='Two frames, one held-out sequence, one adaptation step; not paper results')
    parser.add_argument('--preflight-only',action='store_true')
    parser.add_argument('--resume',action='store_true',help='Continue completed sequences after checking the recorded protocol')
    args=parser.parse_args()
    config=json.loads(args.config.read_text())
    datasets=args.datasets or list(config['datasets'])
    assert set(datasets)<=set(config['datasets']), 'Unknown dataset'
    preflight_report=preflight(config,args.data_root,datasets)
    if args.adapter_dir is not None and args.variant in {'ours','both'}:
        for name in datasets:
            assert (args.adapter_dir/f'{name}_lora.pt').is_file(), f'Missing adapter for {name}'
    if args.preflight_only:
        print(json.dumps(preflight_report,indent=2));return
    import torch
    from intriadapt.models import IntriAdapt,AdaptConfig,seed_everything
    from reproduce.provenance import checkpoint_fingerprint,adapter_fingerprints,code_fingerprint
    from moge.test.video_dataloader import VideoEvalDataLoaderPipeline
    from moge.test.metrics import compute_metrics
    from moge.utils.tools import key_average
    variants=['baseline','ours'] if args.variant=='both' else [args.variant]
    for variant in variants:
        destination=args.output/args.model/variant
        assert args.resume or not destination.exists(), f'Output exists: {destination}; use --resume to continue'
    checkpoint=args.checkpoint or ROOT/'checkpoints'/args.model
    if args.model=='moge2' and checkpoint.is_dir():checkpoint=checkpoint/'model.pt'
    checkpoint_hashes=checkpoint_fingerprint(checkpoint)
    code_hash=code_fingerprint(ROOT)
    adapter_hashes=adapter_fingerprints(args.adapter_dir,datasets) if args.adapter_dir is not None and 'ours' in variants else None
    adaptation=dict(config['adaptation'])
    if args.smoke:adaptation.update(steps=1,batch_size=1)
    adapter_config=AdaptConfig(**adaptation)
    provenances={}
    for variant in variants:
        provenance={'model':args.model,'variant':variant,'base_checkpoint':str(checkpoint),
            'smoke':args.smoke,
            'force_projection':False,'adaptation':adaptation,'datasets':preflight_report,
            'configuration':config,'checkpoint_sha256':checkpoint_hashes,
            'evaluation_code_sha256':code_hash,
            'adapter_sha256':adapter_hashes if variant=='ours' else None,
            'torch_version':torch.__version__,'cuda_version':torch.version.cuda}
        provenances[variant]=provenance
        run_file=args.output/args.model/variant/'run.json'
        if run_file.exists():
            assert json.loads(run_file.read_text())==provenance, 'Resume configuration differs from the recorded run'
    if args.resume and all((args.output/args.model/variant/f'{name}.json').is_file()
                           for variant in variants for name in datasets):
        print('All requested evaluations are complete; input fingerprints match.',flush=True)
        return
    seed_everything(config['adaptation']['seed'])
    model=IntriAdapt(args.model,str(checkpoint),args.device)
    for variant in variants:
        destination=args.output/args.model/variant;destination.mkdir(parents=True,exist_ok=args.resume)
        run_file=destination/'run.json'
        if not run_file.exists():run_file.write_text(json.dumps(provenances[variant],indent=2)+'\n')
        for name in datasets:
            if args.resume and (destination/f'{name}.json').is_file():
                print(f'{args.model}/{variant}/{name}: already complete',flush=True)
                continue
            model.reset()
            item=config['datasets'][name]
            loader=VideoEvalDataLoaderPipeline(path=str(args.data_root/item['root']),width=item['width'],height=item['height'],split=str(ROOT/item['split']),depth_unit=item['depth_unit'],max_frames_per_seq=2 if args.smoke else None,check_processed_intrinsics=config.get('check_processed_intrinsics',False))
            def load_sequence(index: int) -> dict:
                sequence=loader.get_sequence(index)
                assert sequence is not None, f'Failed to load {name} sequence {index}'
                assert len(sequence['frame_samples'])==len(loader.sequences[index]), f'Skipped frames in {name} sequence {index}'
                return sequence
            adapt_sequence=load_sequence(config['adapt_sequence_index'])
            camera=adapt_sequence['intrinsics']
            if variant=='ours':
                if args.adapter_dir is not None:
                    model.load_adapter(args.adapter_dir/f'{name}_lora.pt')
                else:
                    adapter_file=destination/'adapters'/f'{name}_lora.pt'
                    if args.resume and adapter_file.is_file():
                        assert adapter_file.with_suffix('.json').is_file(), 'Incomplete saved adapter metadata'
                        model.load_adapter(adapter_file)
                    else:
                        history=model.adapt(adapt_sequence['images'],camera,adapter_config)
                        model.save_adapter(adapter_file)
                        model.reset()
                        model.load_adapter(adapter_file)
                        (destination/f'{name}_adapt_loss.json').write_text(json.dumps(history,indent=2,allow_nan=False)+'\n')
            indices=list(range(config['adapt_pool_size'],len(loader)))
            if args.smoke:indices=indices[:1]
            seq_results=[]
            for index in indices:
                record_file=destination/'sequences'/name/f'{index:04d}.json'
                if args.resume and record_file.is_file():
                    record=json.loads(record_file.read_text())
                    assert record['filenames']==loader.sequences[index], 'Resume frame identities differ'
                    seq_results.append(record['sequence_metrics'])
                    continue
                seq=load_sequence(index)
                predictions=model.predict(seq['images'],seq['intrinsics'],force_projection=False)
                frame_results=[]
                for prediction,sample in zip(predictions,seq['frame_samples']):
                    sample={k:(v.to(model.device) if isinstance(v,torch.Tensor) else v) for k,v in sample.items()}
                    assert sample['depth_mask'].any(), 'No valid depth for evaluation'
                    metrics,_=compute_metrics(prediction,sample,vis=False)
                    frame_results.append(metrics)
                average=key_average(frame_results)
                seq_results.append(average)
                # Record identities and all per-frame metric values, not just means.
                record={'sequence_id':seq['sequence_id'],'filenames':seq['filenames'],
                        'frame_metrics':frame_results,'sequence_metrics':average}
                # Non-paper diagnostic fields can be NaN in the historical evaluator.
                record=clean_json(record)
                folder=destination/'sequences'/name;folder.mkdir(exist_ok=True,parents=True)
                temporary=record_file.with_suffix('.json.partial')
                temporary.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
                temporary.replace(record_file)
                print(f'{args.model}/{variant}/{name}: sequence {index}, {len(frame_results)} frames',flush=True)
            average=clean_json(key_average(seq_results))
            (destination/f'{name}.json').write_text(json.dumps(average,indent=2,allow_nan=False)+'\n')
    print('Evaluation complete. Compare fresh outputs using reproduce/table11.py --results OUTPUT.')


def clean_json(value):
    import math
    if isinstance(value,dict):return {k:clean_json(v) for k,v in value.items()}
    if isinstance(value,list):return [clean_json(v) for v in value]
    if isinstance(value,float) and not math.isfinite(value):return None
    return value


if __name__=='__main__':main()
