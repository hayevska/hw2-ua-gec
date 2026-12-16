import argparse
import csv
from pathlib import Path

from gec import read_rows
from metric import edit_counts, edit_metrics

parser = argparse.ArgumentParser(description='Score the predictions of one run.')
parser.add_argument('--run', required=True, help='run name, the files are in outputs/<run>')
parser.add_argument('--second-pass', action='store_true', help='score the second pass files')
args = parser.parse_args()

folder = Path('outputs') / args.run
suffix = '_pass2_predictions' if args.second_pass else '_predictions'
results = []
for val_set in ('val_uagec', 'val_omnigec'):
    references = {row['id']: row for row in read_rows(f'data/{val_set}.csv')}
    predictions = read_rows(folder / f'{val_set}{suffix}.csv')
    outcomes = read_rows(folder / f'{val_set}{suffix}_outcomes.csv')
    counts = []
    for row in predictions:
        reference = references[row['id']]
        counts.append(edit_counts(reference['source'], reference['target'], row['correction']))
    fallbacks = sum(row['outcome'] != 'generated' for row in outcomes)
    scores = edit_metrics(counts)
    results.append({'run': args.run, 'val_set': val_set, 'documents': len(predictions), **scores,
                    'fallbacks': fallbacks})
    print(f"{val_set}: {len(predictions)} documents, F1 {scores['f1']:.4f}, precision {scores['precision']:.4f}, "
          f"recall {scores['recall']:.4f}, fallbacks: {fallbacks}")

output = folder / 'metrics.csv'
with output.open('w', encoding='utf-8', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
print(f'Saved {output}')
