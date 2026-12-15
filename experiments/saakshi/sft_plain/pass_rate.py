"""Data filtering for GRPO (the project lists "data filtering or reweighting" as allowed).

The current policy samples K completions per TRAIN question. Each one is scored exactly like the GRPO
reward does: parse FINAL and compare it with the provided training label. Questions solved K/K give
zero GRPO gradient (all rewards in the group are equal), so they are mostly dropped from the GRPO pool.
Nothing here is used as supervised training data.
"""
import json, random, re, time
from pathlib import Path
from common import MAX_NEW_TOKENS, messages, parse_answer


def estimate(rows, prompt, out_path, adapter=None, k=8, temperature=1.0, batch_prompts=16, seed=0, max_new_tokens=MAX_NEW_TOKENS):
    """One JSON line per question: {id, difficulty, expression, correct: [bool]*k, short: [bool]*k}.
    'short' = correct AND within 120 tokens (would also be correct under the 128-token inference limit). Resumable."""
    import torch
    from inference import load_model
    out_path = Path(out_path)
    done = set()
    if out_path.exists():
        done = {json.loads(l)['id'] for l in out_path.read_text().splitlines() if l.strip()}
    todo = [r for r in rows if r['id'] not in done]
    if not todo:
        out_path.touch(); print(f'{out_path} complete ({len(done)} questions)'); return out_path
    model, tok, _ = load_model(adapter)
    torch.manual_seed(seed); t0 = time.time()
    with out_path.open('a') as f:
        for i in range(0, len(todo), batch_prompts):
            chunk = todo[i:i + batch_prompts]
            texts = [tok.apply_chat_template(messages(r['expression'], prompt), tokenize=False,
                                             add_generation_prompt=True) for r in chunk]
            enc = tok(texts, padding=True, add_special_tokens=False, return_tensors='pt').to(model.device)
            with torch.inference_mode():
                ids = model.generate(input_ids=enc['input_ids'], attention_mask=enc['attention_mask'],
                                     do_sample=True, temperature=temperature, top_p=1.0, top_k=None,
                                     num_return_sequences=k, max_new_tokens=max_new_tokens,
                                     pad_token_id=tok.pad_token_id, use_cache=True)
            comps = tok.batch_decode(ids[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)
            for j, r in enumerate(chunk):
                cs = comps[j*k:(j+1)*k]
                ok = [parse_answer(c) == int(r['answer']) for c in cs]
                short = [o and len(tok(c, add_special_tokens=False)['input_ids']) <= 120 for o, c in zip(ok, cs)]
                f.write(json.dumps({'id': r['id'], 'difficulty': r['difficulty'], 'expression': r['expression'],
                                    'correct': ok, 'short': short}) + '\n')
            f.flush()
            if (i // batch_prompts) % 10 == 0:
                n = i + len(chunk); el = time.time() - t0
                print(f'  {n}/{len(todo)} questions ({el/60:.1f} min, ~{el/n*(len(todo)-n)/60:.1f} min left)')
    del model
    import gc; gc.collect(); torch.cuda.empty_cache()
    return out_path


def load(path):
    p = Path(path)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def pool(stats, keep_solved_frac=0.25, seed=0, key='correct'):
    """All questions not solved in every sample, plus a random fraction of the fully solved ones.
    key='short' counts a sample as solved only if it was correct within the token budget."""
    rng = random.Random(seed)
    unsolved = [s['id'] for s in stats if not all(s.get(key, s['correct']))]
    solved = [s['id'] for s in stats if all(s.get(key, s['correct']))]
    return unsolved + rng.sample(solved, int(keep_solved_frac * len(solved)))


def expr_form(expression):
    """'23 * 14 - 37' -> 'N * N - N' (N multi-digit, n one digit). Analysis only, no arithmetic."""
    return re.sub(r'\d+', lambda m: 'N' if len(m.group()) > 1 else 'n', expression)


def form_table(items):
    """Accuracy (prediction rows) or pass rate (estimate rows) by question shape."""
    import pandas as pd
    df = pd.DataFrame([{'difficulty': r['difficulty'], 'form': expr_form(r['expression']),
                        'acc': (sum(r['correct']) / len(r['correct'])) if isinstance(r.get('correct'), list)
                        else float(int(r['answer']) == r['prediction'])} for r in items])
    return df.groupby(['difficulty', 'form'])['acc'].agg(['mean', 'count']).round(3)
