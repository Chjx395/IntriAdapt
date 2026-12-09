"""Compare all 576 displayed cells in Appendix Table XI against metric JSONs."""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ['7scenes','ScanNet_v2','ETH3D','KITTI_09_26','Metropolis','DIODE','HAMMER']
GROUPS = ['points_scale_invariant','points_affine_invariant','points_metric','depth_scale_invariant','depth_affine_invariant','depth_metric']
METHODS = [('mapanything','baseline'),('mapanything','ours'),('unidepthv2','baseline'),('unidepthv2','ours'),('moge2','baseline'),('moge2','ours')]


def table_reference() -> list[list[float]]:
    lines = (ROOT/'reproduce/reference/table11.tex').read_text().splitlines()
    rows = [line for line in lines if line.startswith(('MapAnything$','UniDepthV2$','MoGe2$'))]
    assert len(rows)==36
    values=[]
    for line in rows:
        cells = re.sub(r'\\textbf\{([^}]+)\}',r'\1',line).split('&')[1:]
        row=[float(re.search(r'\d+\.\d+',cell).group()) for cell in cells]
        assert len(row)==16
        values.append(row)
    return values


def compare(results: Path, output: Path, tolerance: float = .00501) -> dict:
    expected = table_reference()
    records=[]; mismatches=[]
    for group_index,group in enumerate(GROUPS):
        for method_index,(model,variant) in enumerate(METHODS):
            series = {metric:[] for metric in ['rel','delta103']}
            for dataset in DATASETS:
                path=results/model/variant/(dataset+'.json')
                assert path.is_file(), f'Missing result: {path}'
                data=json.loads(path.read_text())
                for metric in series:
                    value=float(data[group][metric]);assert math.isfinite(value),path
                    series[metric].append(value*100)
            values=[v for pair in zip(series['rel'],series['delta103']) for v in pair]
            values += [sum(series[m])/len(DATASETS) for m in series]
            for column,(actual,target) in enumerate(zip(values,expected[group_index*6+method_index])):
                record={'group':group,'model':model,'variant':variant,'dataset':(DATASETS+['Avg.'])[column//2],'metric':['rel','delta103'][column%2],'actual_x100':actual,'paper_x100':target,'absolute_difference':abs(actual-target)}
                records.append(record)
                if record['absolute_difference'] > tolerance: mismatches.append(record)
    summary=[]
    for model,variant in METHODS:
        cells=[row for row in records if row['model']==model and row['variant']==variant]
        summary.append({'model':model,'variant':variant,'cells':len(cells),
            'within_tolerance':sum(row['absolute_difference']<=tolerance for row in cells),
            'maximum_difference':max(row['absolute_difference'] for row in cells),
            'mean_difference':sum(row['absolute_difference'] for row in cells)/len(cells)})
    report={'passed':not mismatches,'checked_cells':len(records),'mismatch_count':len(mismatches),
        'tolerance_in_display_units':tolerance,'results_directory':str(results),
        'summary':summary,'mismatches':mismatches}
    output.mkdir(parents=True,exist_ok=True)
    with (output/'table11.csv').open('w') as file:
        writer=csv.DictWriter(file,fieldnames=list(records[0]),lineterminator='\n');writer.writeheader();writer.writerows(records)
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True,help='Evaluation output directory containing model/variant/dataset.json')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/table11-check')
    parser.add_argument('--tolerance',type=float,default=.2,help='Absolute tolerance in displayed units (Rel / delta times 100)')
    args=parser.parse_args();assert args.tolerance>=0
    report=compare(args.results,args.output,args.tolerance)
    print(json.dumps({k:v for k,v in report.items() if k!='mismatches'},indent=2))
    raise SystemExit(0 if report['passed'] else 1)


if __name__=='__main__':main()
