import argparse
import csv
from pathlib import Path

from gec import find_data_folder, load_model, load_tokenizer, predict_batch, read_rows

parser = argparse.ArgumentParser(description='Correct the documents of a CSV file with id,source columns.')
parser.add_argument('--input', type=Path, help='CSV with id,source (default: the course test.csv)')
parser.add_argument('--output', type=Path, default=Path('submission.csv'), help='CSV with id,correction')
parser.add_argument('--adapter', help='LoRA adapter: local path or Hugging Face repo id (default: the base model)')
parser.add_argument('--test-run', action='store_true', help='only the 2 shortest documents, at most 256 new tokens')
args = parser.parse_args()

input_file = args.input or find_data_folder() / 'test.csv'
rows = read_rows(input_file)
if not rows or len({row['id'] for row in rows}) != len(rows):
    raise ValueError(f'{input_file} must contain one row per document ID.')
if args.test_run:
    rows = sorted(rows, key=lambda row: len(row['source']))[:2]

tokenizer = load_tokenizer()
model = load_model(args.adapter)
model.eval()
predictions = predict_batch(
    model, tokenizer, [row['source'] for row in rows],
    max_new_tokens=256 if args.test_run else 3072,
)

args.output.parent.mkdir(parents=True, exist_ok=True)
with args.output.open('w', encoding='utf-8', newline='') as stream:
    writer = csv.writer(stream)
    writer.writerow(('id', 'correction'))
    writer.writerows((row['id'], text) for row, (text, _) in zip(rows, predictions, strict=True))
outcomes = args.output.with_name(f'{args.output.stem}_outcomes.csv')
with outcomes.open('w', encoding='utf-8', newline='') as stream:
    writer = csv.writer(stream)
    writer.writerow(('id', 'outcome'))
    writer.writerows((row['id'], outcome) for row, (_, outcome) in zip(rows, predictions, strict=True))
fallbacks = sum(outcome != 'generated' for _, outcome in predictions)
print(f'Saved {len(predictions)} corrections to {args.output} | Fallbacks {fallbacks}')
