import argparse
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed

from gec import MAX_TOKENS, SEED, encode_prompt, find_data_folder, load_model, load_tokenizer, read_rows

parser = argparse.ArgumentParser(description='Train a LoRA adapter and save it to adapters/<run>.')
parser.add_argument('--run', required=True, help='run name')
parser.add_argument('--train', type=Path, nargs='+', help='CSV files with source,target (default: the course train.csv)')
parser.add_argument('--test-run', action='store_true', help='2 training steps on the 2 shortest documents')
args = parser.parse_args()

output = Path('adapters') / args.run
train_files = args.train or [find_data_folder() / 'train.csv']

tokenizer = load_tokenizer()
tokenizer.padding_side = 'right'
rows = [row for path in train_files for row in read_rows(path)]
if args.test_run:
    rows = sorted(rows, key=lambda row: len(row['source']) + len(row['target']))[:2]

examples = []
for row in rows:
    prompt = encode_prompt(tokenizer, row['source'])
    correction = tokenizer.encode(row['target'], add_special_tokens=False) + [tokenizer.eos_token_id]
    if len(prompt) + len(correction) <= MAX_TOKENS:
        # -100 excludes the prompt from the loss, so the model learns only to write the correction.
        examples.append({'input_ids': prompt + correction, 'labels': [-100] * len(prompt) + correction})
print(f'Training examples {len(examples)} | Skipped {len(rows) - len(examples)} over {MAX_TOKENS} tokens')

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
    data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8),
    args=TrainingArguments(
        output_dir=str(output), num_train_epochs=1, max_steps=2 if args.test_run else -1,
        per_device_train_batch_size=1, gradient_accumulation_steps=1 if args.test_run else 8,
        optim='adamw_torch', learning_rate=2e-4, lr_scheduler_type='cosine', warmup_steps=0.03,
        bf16=bf16, fp16=not bf16, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        logging_steps=10, save_strategy='no', report_to='none', seed=SEED,
    ),
)
trainer.train()
trainer.save_model(str(output))
tokenizer.save_pretrained(str(output))
print(f'Saved LoRA adapter to {output}')
