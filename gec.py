import csv
import os
from pathlib import Path

# hiding the second gpu
os.environ['CUDA_VISIBLE_DEVICES'] = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = 'Qwen/Qwen3-4B-Instruct-2507'
REVISION = 'cdbee75f17c01a7cc42f958dc650907174af0554'
MAX_TOKENS = 3072
SEED = 42
SYSTEM = (
    'Ти коректор українських текстів. Виправ лише граматичні, орфографічні та '
    'пунктуаційні помилки. Збережи зміст, стиль і поділ на абзаци. '
    'Якщо помилок немає, поверни текст без змін. Виведи лише повний виправлений текст.'
)


def find_data_folder():
    if os.getenv('GEC_DATA'):
        return Path(os.environ['GEC_DATA'])
    candidates = [Path('train.csv'), Path('data/train.csv'), *Path('/kaggle/input').rglob('train.csv')]
    matches = [path for path in candidates if path.is_file()]
    if len(matches) != 1:
        raise ValueError(f'Need one train.csv, found {len(matches)}. Set GEC_DATA to the data folder.')
    return matches[0].parent


def read_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def encode_prompt(tokenizer, source):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": source}]
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)


def encode_example(tokenizer, row):
    prompt = encode_prompt(tokenizer, row['source'])
    correction = tokenizer.encode(row['target'], add_special_tokens=False) + [tokenizer.eos_token_id]
    # -100 hides the prompt from the loss
    return {'input_ids': prompt + correction, 'labels': [-100] * len(prompt) + correction}


def split_long_row(tokenizer, row):
    """Split a long row by paragraphs. Returns an empty list if it cannot be split."""
    def fits(piece):
        return len(encode_example(tokenizer, piece)['input_ids']) <= MAX_TOKENS

    def join(pairs):
        source, target = ('\n'.join(lines).strip() for lines in zip(*pairs))
        return {'source': source, 'target': target}

    if fits(row):
        return [row]
    sources, targets = row['source'].split('\n'), row['target'].split('\n')
    # paragraphs would not match
    if len(sources) != len(targets):
        return []
    pieces, current = [], []
    for pair in zip(sources, targets):
        if current and not fits(join([*current, pair])):
            pieces.append(join(current))
            current = []
        current.append(pair)
    pieces.append(join(current))
    return pieces if all(fits(piece) for piece in pieces) else []


def load_tokenizer():
    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION)


def load_model(adapter=None):
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA GPU is needed.')
    bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16 if bf16 else torch.float16,
        device_map={'': 0}, attn_implementation='sdpa',
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    return model


def predict_batch(model, tokenizer, sources, max_new_tokens=3072, context_limit=8192, batch_size=2):
    prompts = [encode_prompt(tokenizer, source) for source in sources]
    if any(len(prompt) >= context_limit for prompt in prompts):
        raise ValueError("An input exceeds the inference context budget.")
    budgets = [min(context_limit - len(prompt), max_new_tokens) for prompt in prompts]
    order = sorted(range(len(prompts)), key=lambda index: (budgets[index], len(prompts[index])))
    device = model.get_input_embeddings().weight.device
    eos = model.generation_config.eos_token_id
    stop_ids = {eos} if isinstance(eos, int) else set(eos or [tokenizer.eos_token_id])
    results = [None] * len(prompts)
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        width = max(len(prompts[index]) for index in indices)
        padding = [width - len(prompts[index]) for index in indices]
        input_ids = torch.tensor([[tokenizer.pad_token_id] * pad + prompts[index]
                                  for index, pad in zip(indices, padding)], device=device)
        attention = torch.tensor([[0] * pad + [1] * (width - pad) for pad in padding], device=device)
        with torch.inference_mode():
            outputs = model.generate(
                input_ids=input_ids, attention_mask=attention, do_sample=False,
                max_new_tokens=max(budgets[index] for index in indices), use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )[:, width:].tolist()
        for index, tokens in zip(indices, outputs):
            eos_index = next((i for i, token in enumerate(tokens[:budgets[index]]) if token in stop_ids), None)
            if eos_index is None:
                results[index] = (sources[index], "copy_on_generation_limit")
                continue
            text = tokenizer.decode(tokens[:eos_index], skip_special_tokens=True,
                                    clean_up_tokenization_spaces=False).strip()
            results[index] = (text, "generated") if text else (sources[index], "copy_on_empty_output")
    return results
