import csv
import hashlib
import random
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from gec import MAX_TOKENS, SEED, encode_example, find_data_folder, load_tokenizer, read_rows
from metric import TOKEN, normalize

DATA = Path('data')
VAL_UAGEC_SIZE = 142
VAL_OMNIGEC_SIZE = 100
TRAIN_OMNIGEC_SIZE = 1276
OMNIGEC = ('datasets/peterua/OmniGEC-ModelTraining@fb457e66f0bd1cf7befa537307452f4b4048d77f/'
           'omni_gec.parquet')
NGRAM_SIZE = 8


def write_rows(name, rows):
    path = DATA / f'{name}.csv'
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=('id', 'source', 'target', 'corpus'), extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    print(f'Saved {len(rows)} rows to {path}')


def ids_path(name):
    return DATA / f'{name}_ids.txt'


def write_ids(name, ids):
    ids_path(name).write_text('\n'.join(sorted(ids)) + '\n', encoding='utf-8')


def select_rows(name, rows):
    ids = set(ids_path(name).read_text(encoding='utf-8').split())
    selected = [row for row in rows if row['id'] in ids]
    if len(selected) != len(ids):
        raise ValueError(f'Found {len(selected)} rows for {name}, need {len(ids)}.')
    return selected


def load_omnigec():
    # the file also has the test split, so it is filtered while reading and not saved
    with HfFileSystem().open(OMNIGEC, 'rb') as stream:
        table = pq.read_table(stream, filters=[('language', '==', 'ukrainian'), ('split', 'in', ['train', 'val'])])
    rows = table.rename_columns({'text': 'source', 'correction': 'target', 'dataset': 'corpus'}).to_pylist()
    rows = [row for row in rows if row['target']]
    for row in rows:
        row['id'] = hashlib.sha256(f"{row['source']}\n{row['target']}".encode()).hexdigest()
    # repeated texts are kept once
    return list({row['source']: row for row in rows}.values())


def get_ngrams(*texts):
    ngrams = set()
    for text in texts:
        words = [token for token in TOKEN.findall(normalize(text).lower()) if token[0].isalnum()]
        ngrams.update(tuple(words[i:i + NGRAM_SIZE]) for i in range(len(words) - NGRAM_SIZE + 1))
    return ngrams


def drop_overlap(rows, name, texts):
    known = get_ngrams(*texts)
    kept = [row for row in rows if not get_ngrams(row['source'], row['target']) & known]
    print(f'Dropped {len(rows) - len(kept)} OmniGEC rows that share text with {name}, left {len(kept)}')
    return kept


def sample_rows(rows, size):
    reddit = [row for row in rows if row['corpus'] == 'reddit']
    wikipedia = [row for row in rows if row['corpus'] == 'wikiedits']
    reddit_size = round(size * len(reddit) / len(rows))
    generator = random.Random(SEED)
    return generator.sample(reddit, reddit_size) + generator.sample(wikipedia, size - reddit_size)


def choose_omnigec(rows, uagec):
    print(f'OmniGEC rows with a correction, without repeats: {len(rows)}')
    # shorter texts have no 8-grams, so their overlap cannot be checked
    rows = [row for row in rows if get_ngrams(row['source'], row['target'])]
    print(f'Left with {NGRAM_SIZE} words or more: {len(rows)}')
    rows = drop_overlap(rows, 'test', [row['source'] for row in read_rows(find_data_folder() / 'test.csv')])
    rows = drop_overlap(rows, 'UA-GEC', [row['source'] for row in uagec])
    tokenizer = load_tokenizer()
    rows = [row for row in rows if len(encode_example(tokenizer, row)['input_ids']) <= MAX_TOKENS]
    print(f'Left after the length limit: {len(rows)}')

    val = sample_rows([row for row in rows if row['split'] == 'val'], VAL_OMNIGEC_SIZE)
    train = drop_overlap([row for row in rows if row['split'] == 'train'], 'val_omnigec',
                         [text for row in val for text in (row['source'], row['target'])])
    write_ids('val_omnigec', [row['id'] for row in val])
    write_ids('train_omnigec', [row['id'] for row in sample_rows(train, TRAIN_OMNIGEC_SIZE)])


uagec = read_rows(find_data_folder() / 'train.csv')
if not ids_path('val_uagec').exists():
    write_ids('val_uagec', random.Random(SEED).sample([row['id'] for row in uagec], VAL_UAGEC_SIZE))
val_uagec = select_rows('val_uagec', uagec)
val_ids = {row['id'] for row in val_uagec}
write_rows('val_uagec', val_uagec)
write_rows('train_uagec', [row for row in uagec if row['id'] not in val_ids])

omnigec = load_omnigec()
if not ids_path('val_omnigec').exists() or not ids_path('train_omnigec').exists():
    choose_omnigec(omnigec, uagec)
for name in ('val_omnigec', 'train_omnigec'):
    write_rows(name, select_rows(name, omnigec))
