import argparse
import csv
from pathlib import Path

from gec import find_data_folder, load_model, load_tokenizer, predict_batch, read_rows

parser = argparse.ArgumentParser(description='Correct the texts in a CSV file.')
parser.add_argument('--input', type=Path, help='CSV with id and source, default is test.csv')
parser.add_argument('--output', type=Path, default=Path('submission.csv'), help='CSV with id and correction')
parser.add_argument('--adapter', default='hayevska/hw2-ua-gec-lora_uagec_omnigec',
                    help='local folder or Hugging Face id, empty for the base model')
parser.add_argument('--test-run', action='store_true', help='quick check: 2 documents')
args = parser.parse_args()

input_file = args.input or find_data_folder() / 'test.csv'
rows = read_rows(input_file)
if not rows:
    raise ValueError(f'{input_file} has no rows.')
text_column = next((name for name in ('source', 'text', 'correction') if name in rows[0]), None)
if 'id' not in rows[0] or text_column is None:
    raise ValueError(f'{input_file} needs the columns id and source (or text), found: {", ".join(rows[0])}')
if len({row['id'] for row in rows}) != len(rows):
    raise ValueError(f'{input_file} has repeated ids.')
if args.test_run:
    rows = sorted(rows, key=lambda row: len(row[text_column]))[:2]

tokenizer = load_tokenizer()
model = load_model(args.adapter)
model.eval()
predictions = predict_batch(
    model, tokenizer, [row[text_column] for row in rows],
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
print(f'Saved {len(predictions)} corrections to {args.output}, fallbacks: {fallbacks}')
