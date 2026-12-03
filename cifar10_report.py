"""Summarize completed CIFAR-10 study runs and plot mean validation curves."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


def summarize(folder):
    groups = defaultdict(list)
    for phase in ('confirm', 'decay'):
        for path in sorted(folder.glob(f'{phase}-*.csv')):
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            if len(rows) != 24 or not rows[-1]['test_loss']:
                raise ValueError(f'Incomplete confirmation run: {path}')
            groups[(rows[-1]['method'], phase)].append(rows)
    seeds = [{run[-1]['seed'] for run in runs} for runs in groups.values()]
    if len(groups) != 4 or any(s != {'23711','49003','76121'} for s in seeds):
        raise ValueError('Expected four groups with the three matched confirmation seeds')

    metrics = ('val_loss', 'val_accuracy', 'test_loss', 'test_accuracy', 'seconds')
    summary = []
    for (method, phase), runs in sorted(groups.items()):
        row = dict(method=method, schedule='constant' if phase=='confirm' else 'decay',
                   rate=runs[0][-1]['rate'], seeds=len(runs))
        row.update({k: mean(float(run[-1][k]) for run in runs) for k in metrics})
        summary.append(row)
    with (folder/'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)

    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="850" height="540">',
           '<rect width="850" height="540" fill="white"/><g font-family="sans-serif" fill="#263238">']
    for idx, (metric, title, scale) in enumerate([('val_loss','Validation loss',1),
                                                 ('val_accuracy','Validation accuracy (%)',100)]):
        top = 40 + idx*245
        curves = {key: [scale*mean(float(run[e][metric]) for run in runs) for e in range(24)]
                  for key,runs in groups.items()}
        lo = min(map(min,curves.values()))
        hi = max(map(max,curves.values()))
        y = lambda val: top + 155*(hi-val)/(hi-lo)
        svg.append(f'<text x="20" y="{top-12}">{title}</text>')
        for val in (lo,(hi+lo)/2,hi):
            h = y(val)
            svg.append(f'<path d="M70 {h}h724" stroke="#ddd"/><text x="62" y="{h+4}" text-anchor="end">{val:.2f}</text>')
        for (method,phase), curve in curves.items():
            points = ' '.join(f'{70+31.5*i},{y(val)}' for i,val in enumerate(curve))
            color = '#126e83' if method=='path' else '#b15523'
            dash = 'stroke-dasharray="6 4"' if phase=='decay' else ''
            svg.append(f'<polyline points="{points}" stroke="{color}" {dash} stroke-width="2.3" fill="none"/>')
        for epoch in (1,6,12,18,24):
            svg.append(f'<text x="{70+31.5*(epoch-1)}" y="{top+178}" text-anchor="middle">{epoch}</text>')
    svg.append('<text x="425" y="512" text-anchor="middle">Epoch · teal: path · orange: Adam · solid: constant · dashed: decay</text></g></svg>')
    (folder/'validation.svg').write_text(''.join(svg))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, nargs='?', default=Path('results/cifar10'))
    summarize(parser.parse_args().folder)
