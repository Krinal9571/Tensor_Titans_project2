"""Exact inference script: one greedy completion per question, <=128 new tokens,
fixed prompt template, fixed answer parser. No calculators / Python arithmetic.

Usage:
  python inference.py --data validation.csv --output base_val.csv                 # frozen base model
  python inference.py --adapter runs/final/adapter --data test.csv --output submission.csv
"""
import argparse, csv, json, os
from pathlib import Path
from common import MODEL, MAX_NEW_TOKENS, INVALID, messages, parse_answer


def load_base():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if torch.cuda.is_available():
        bf16 = torch.cuda.get_device_capability()[0] >= 8   # A100/L4/H100 -> BF16, T4/V100 -> FP16
        dtype, device = (torch.bfloat16 if bf16 else torch.float16), 'cuda'
    elif os.environ.get('P2_ALLOW_CPU'):
        bf16, dtype, device = False, torch.float32, 'cpu'      # only for local smoke tests
    else:
        raise RuntimeError('Select a GPU runtime (Runtime > Change runtime type > GPU).')
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side='left')
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype, attn_implementation='sdpa').to(device)
    return model, tok, bf16


def load_model(adapter=None):
    """Returns (model, tokenizer, prompt_name). The prompt name is stored with the adapter."""
    from peft import PeftModel
    model, tok, _ = load_base()
    prompt = 'plain'
    if adapter:
        model = PeftModel.from_pretrained(model, str(adapter))
        cfg = Path(adapter) / 'run_config.json'
        if cfg.exists():
            prompt = json.loads(cfg.read_text()).get('prompt', prompt)
    model.eval(); model.config.use_cache = True
    return model, tok, prompt


def generate(model, tok, rows, prompt, batch=32, max_new_tokens=MAX_NEW_TOKENS, analysis_only=False):
    """analysis_only=True allows > 128 tokens, ONLY for diagnostics (never for submissions)."""
    import torch
    assert max_new_tokens <= MAX_NEW_TOKENS or analysis_only
    out = []
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        texts = [tok.apply_chat_template(messages(r['expression'], prompt), tokenize=False, add_generation_prompt=True)
                 for r in chunk]
        enc = tok(texts, padding=True, add_special_tokens=False, return_tensors='pt').to(model.device)
        with torch.inference_mode():
            ids = model.generate(input_ids=enc['input_ids'], attention_mask=enc['attention_mask'], max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id, use_cache=True)
        comps = tok.batch_decode(ids[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)
        for r, c in zip(chunk, comps):
            out.append({'id': r['id'], 'expression': r['expression'], 'difficulty': r.get('difficulty'),
                        'answer': r.get('answer'), 'completion': c, 'prediction': parse_answer(c)})
    return out


def accuracy(results):
    """Overall and per-difficulty exact-match accuracy (only for labelled data)."""
    acc = {}
    for level in ('all', 'easy', 'medium', 'hard'):
        rs = [r for r in results if level == 'all' or r['difficulty'] == level]
        if rs and rs[0]['answer'] not in (None, ''):
            acc[level] = sum(int(r['answer']) == r['prediction'] for r in rs) / len(rs)
    acc['invalid_rate'] = sum(r['prediction'] == INVALID for r in results) / max(len(results), 1)
    return acc


def invalid_reasons(results):
    """Why the parser rejected outputs: no FINAL (usually cut off at 128 tokens), text after the FINAL line,
    or a FINAL line in the wrong format (e.g. bold, a period, a decimal)."""
    from collections import Counter
    c = Counter()
    for r in results:
        if r['prediction'] != INVALID:
            continue
        t = r['completion']
        if 'FINAL' not in t.upper():
            c['no FINAL (cut off?)'] += 1
        elif 'FINAL' not in t.strip().splitlines()[-1].upper():
            c['text after FINAL line'] += 1
        else:
            c['FINAL line format'] += 1
    return dict(c)


def lenient_accuracy(results):
    """DIAGNOSTIC ONLY: how often the model reached the right number, whatever the format
    (uses common.lenient_answer; the strict parser is still what scores predictions)."""
    from common import lenient_answer
    acc = {}
    for level in ('all', 'easy', 'medium', 'hard'):
        rs = [r for r in results if level == 'all' or r['difficulty'] == level]
        if rs:
            acc[level] = sum(lenient_answer(r['completion']) == int(r['answer']) for r in rs) / len(rs)
    return acc


def write_outputs(results, output):
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['id', 'answer']); w.writeheader()
        w.writerows({'id': r['id'], 'answer': r['prediction']} for r in results)
    output.with_suffix('.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in results))


def read_rows(path, limit=0):
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    return rows[:limit] if limit else rows


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='validation.csv')
    p.add_argument('--adapter', default=None)
    p.add_argument('--prompt', default=None, help='override prompt template (default: the one stored with the adapter)')
    p.add_argument('--output', default='predictions.csv')
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--limit', type=int, default=0)
    a = p.parse_args()
    model, tok, prompt = load_model(a.adapter)
    prompt = a.prompt or prompt
    rows = read_rows(a.data, a.limit)
    res = generate(model, tok, rows, prompt, a.batch)
    write_outputs(res, a.output)
    acc = accuracy(res)
    for k, v in acc.items():
        print(f'{k}: {v:.2%}')
    print(f'Prompt: {prompt}. Saved {len(res)} predictions to {a.output}')
