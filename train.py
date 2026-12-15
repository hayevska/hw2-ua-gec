import argparse
import csv
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed

from gec import (MAX_TOKENS, SEED, encode_example, find_data_folder, load_model, load_tokenizer, read_rows,
                 split_long_row)

parser = argparse.ArgumentParser(description='Train a LoRA adapter.')
parser.add_argument('--run', required=True, help='run name, the adapter is saved to adapters/<run>')
parser.add_argument('--train', type=Path, nargs='+', help='training CSV files, default is train.csv')
parser.add_argument('--val', type=Path, help='validation CSV file for the eval loss')
parser.add_argument('--test-run', action='store_true', help='quick check: 2 steps, 2 longest examples')
args = parser.parse_args()

output = Path('adapters') / args.run
train_files = args.train or [find_data_folder() / 'train.csv']

tokenizer = load_tokenizer()
tokenizer.padding_side = 'right'
rows = [row for path in train_files for row in read_rows(path)]
groups = [split_long_row(tokenizer, row) for row in rows]
examples = [encode_example(tokenizer, piece) for pieces in groups for piece in pieces]
split = [len(pieces) for pieces in groups if len(pieces) > 1]
print(f'Documents: {len(rows)}, split: {len(split)}, pieces: {sum(split)}, '
      f'skipped: {groups.count([])}, training examples: {len(examples)}')

val_rows = read_rows(args.val) if args.val else []
val_examples = [encode_example(tokenizer, row) for row in val_rows]
val_examples = [example for example in val_examples if len(example['input_ids']) <= MAX_TOKENS]
print(f'Eval loss documents: {len(val_examples)}, too long: {len(val_rows) - len(val_examples)}')

if args.test_run:
    examples, val_examples = (sorted(group, key=lambda example: len(example['input_ids']))[-2:]
                              for group in (examples, val_examples))

pad_batch = DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8)


def collate(features):
    """Skip the prompt logits to save GPU memory. The loss does not use them."""
    batch = pad_batch(features)
    first = (batch['labels'] != -100).any(dim=0).nonzero()[0].item()
    # the token before the correction predicts its first token
    batch['labels'] = batch['labels'][:, first - 1:]
    batch['logits_to_keep'] = batch['labels'].shape[1]
    return batch


set_seed(SEED)
model = load_model()
model.config.use_cache = False
bf16 = model.dtype == torch.bfloat16
model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, task_type='CAUSAL_LM',
    target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
))
trainer = Trainer(
    model=model,
    train_dataset=examples,
    eval_dataset=val_examples,
    data_collator=collate,
    args=TrainingArguments(
        output_dir=str(output), num_train_epochs=1, max_steps=2 if args.test_run else -1,
        per_device_train_batch_size=1, gradient_accumulation_steps=1 if args.test_run else 8,
        optim='adamw_torch', learning_rate=2e-4, lr_scheduler_type='cosine', warmup_steps=0.03,
        bf16=bf16, fp16=not bf16, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        eval_strategy='steps' if val_examples else 'no', eval_steps=1 if args.test_run else 20,
        per_device_eval_batch_size=1, prediction_loss_only=True,
        logging_steps=1 if args.test_run else 10, save_strategy='no', report_to='none', seed=SEED,
    ),
)
trainer.train()
if val_examples:
    trainer.evaluate()
trainer.save_model(str(output))
tokenizer.save_pretrained(str(output))
print(f'Saved adapter to {output}')

loss_file = Path('outputs') / args.run / 'loss.csv'
loss_file.parent.mkdir(parents=True, exist_ok=True)
with loss_file.open('w', encoding='utf-8', newline='') as stream:
    writer = csv.writer(stream)
    writer.writerow(('step', 'loss_type', 'loss'))
    for entry in trainer.state.log_history:
        writer.writerows((entry['step'], loss_type, entry[key])
                         for key, loss_type in (('loss', 'train'), ('eval_loss', 'val')) if key in entry)
print(f'Saved {loss_file}')
