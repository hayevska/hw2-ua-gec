import csv
import random
from pathlib import Path

from gec import SEED, find_data_folder, read_rows

DATA = Path('data')
VAL_UAGEC_SIZE = 142


def write_rows(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=('id', 'source', 'target'), extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    print(f'Saved {len(rows)} rows to {path}')


def split_uagec():
    rows = read_rows(find_data_folder() / 'train.csv')
    ids_file = DATA / 'val_uagec_ids.txt'
    if not ids_file.exists():
        sample = random.Random(SEED).sample([row['id'] for row in rows], VAL_UAGEC_SIZE)
        ids_file.write_text('\n'.join(sorted(sample)) + '\n', encoding='utf-8')
    val_ids = set(ids_file.read_text(encoding='utf-8').split())
    val = [row for row in rows if row['id'] in val_ids]
    train = [row for row in rows if row['id'] not in val_ids]
    if len(val) != VAL_UAGEC_SIZE:
        raise ValueError(f'Found {len(val)} validation rows, need {VAL_UAGEC_SIZE}.')
    return train, val


train_uagec, val_uagec = split_uagec()
write_rows(DATA / 'train_uagec.csv', train_uagec)
write_rows(DATA / 'val_uagec.csv', val_uagec)
