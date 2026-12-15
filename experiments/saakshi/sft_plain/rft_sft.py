"""SFT warm start built only from the provided training questions and answers, followed by GRPO.

Stage A  sample(): the frozen base model samples K completions for every TRAIN question.
         A completion is kept only if its parsed FINAL answer equals the provided training label
         (the same check the GRPO reward does). No calculator or Python arithmetic produces
         any text; every trace was written by the model itself.
Stage B  sft(): supervised fine-tuning of a fresh LoRA adapter on those self-generated correct
         traces (completion tokens only). This is the "optional SFT warm start using the provided
         training questions and answers only" allowed by the project rules.
Filter   grpo_ids(): train questions that the model solved in all K samples give zero GRPO
         gradient (every reward in the group is equal), so they are dropped from GRPO.
"""
import json, math, random, time
from pathlib import Path
from common import CAP, MAX_NEW_TOKENS, INVALID, messages, parse_answer, lenient_answer, n_tokens


# ------------------------------------------------------------------ Stage A: sampling
def sample(rows, prompt, out_path, adapter=None, k=8, temperature=0.8, batch_prompts=16, seed=0,
           max_new_tokens=MAX_NEW_TOKENS):
    """Writes one JSON line per train question: {id, difficulty, expression, answer, completions, correct}.
    Resumable: questions already in out_path are skipped."""
    import torch
    from inference import load_model
    out_path = Path(out_path)
    done = set()
    if out_path.exists():
        done = {json.loads(l)['id'] for l in out_path.read_text().splitlines() if l.strip()}
    todo = [r for r in rows if r['id'] not in done]
    if not todo:
        out_path.touch(); print(f'{out_path} already complete ({len(done)} questions)'); return out_path
    model, tok, _ = load_model(adapter)
    torch.manual_seed(seed)
    t0 = time.time()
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
                cs = comps[j * k:(j + 1) * k]
                f.write(json.dumps({'id': r['id'], 'difficulty': r['difficulty'], 'expression': r['expression'],
                                    'answer': int(r['answer']), 'completions': cs,
                                    'correct': [parse_answer(c) == int(r['answer']) for c in cs],
                                    'lenient': [lenient_answer(c) == int(r['answer']) for c in cs]}) + '\n')
            f.flush()
            if (i // batch_prompts) % 10 == 0:
                n = i + len(chunk); el = time.time() - t0
                print(f'  sampled {n}/{len(todo)} questions  ({el/60:.1f} min, ~{el/n*(len(todo)-n)/60:.1f} min left)')
    del model
    import gc; gc.collect(); torch.cuda.empty_cache()
    return out_path


def load_samples(path):
    if not Path(path).exists():
        return []
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


# ------------------------------------------------------------------ select SFT data
def select_sft(samples, per_question=2, hard_repeat=2, seed=0):
    """Up to `per_question` distinct correct completions per question, shortest first.
    Medium/hard traces must show at least one written step ('=') so we do not teach lucky guesses.
    Hard questions are repeated `hard_repeat` times because they have the fewest correct traces."""
    out = []
    for s in samples:
        seen, picked = set(), []
        for c, ok in sorted(zip(s['completions'], s['correct']), key=lambda x: len(x[0])):
            c = c.strip()
            if not ok or c in seen:
                continue
            if s['difficulty'] != 'easy' and '=' not in c:
                continue
            seen.add(c); picked.append(c)
            if len(picked) == per_question:
                break
        reps = hard_repeat if s['difficulty'] == 'hard' else 1
        out += [{'id': s['id'], 'difficulty': s['difficulty'], 'expression': s['expression'], 'completion': c}
                for c in picked] * reps
    random.Random(seed).shuffle(out)
    return out


def grpo_ids(samples, drop_if_all_correct=True):
    """Ids of train questions kept for GRPO (questions solved K/K are dropped: zero gradient)."""
    return [s['id'] for s in samples if not (drop_if_all_correct and all(s['correct']))]


def sample_stats(samples):
    import pandas as pd
    df = pd.DataFrame([{'difficulty': s['difficulty'], 'pass_rate': sum(s['correct']) / len(s['correct']),
                        'solved_any': any(s['correct']), 'solved_all': all(s['correct'])} for s in samples])
    return df.groupby('difficulty')[['pass_rate', 'solved_any', 'solved_all']].mean().round(3)


# ------------------------------------------------------------------ Stage B: SFT
SFT_DEFAULT = dict(name='sft', prompt='stepwise', rank=7, alpha=14,
                   targets=['q_proj', 'k_proj', 'v_proj', 'o_proj'],
                   lr=1e-4, epochs=2, batch=8, grad_accum=2, warmup_ratio=0.05, seed=42, out_dir='runs')


def sft(examples, cfg):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import get_cosine_schedule_with_warmup, set_seed
    from inference import load_base
    cfg = {**SFT_DEFAULT, **cfg}
    out = Path(cfg['out_dir']) / cfg['name']; out.mkdir(parents=True, exist_ok=True)
    set_seed(cfg['seed'])
    model, tok, bf16 = load_base()
    dtype = next(model.parameters()).dtype
    model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=cfg['rank'], lora_alpha=cfg['alpha'],
                                             target_modules=cfg['targets'], lora_dropout=0.0, bias='none'))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable parameters: {n:,}  (cap {CAP:,})'); assert 0 < n <= CAP

    # Tokenise exactly as at inference: chat-template prompt, then completion + end-of-turn token.
    end = '<|im_end|>' if '<|im_end|>' in tok.get_vocab() else tok.eos_token
    data = []
    for e in examples:
        p_ids = tok(tok.apply_chat_template(messages(e['expression'], cfg['prompt']), tokenize=False,
                                            add_generation_prompt=True), add_special_tokens=False)['input_ids']
        c_ids = tok(e['completion'] + end, add_special_tokens=False)['input_ids']
        data.append((p_ids + c_ids, [-100] * len(p_ids) + c_ids))
    print(f'SFT examples: {len(data)}')

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg['lr'], weight_decay=0.0)
    steps_per_epoch = math.ceil(len(data) / (cfg['batch'] * cfg['grad_accum']))
    total = steps_per_epoch * cfg['epochs']
    sched = get_cosine_schedule_with_warmup(opt, int(cfg['warmup_ratio'] * total), total)
    cuda = torch.cuda.is_available()
    scaler = torch.amp.GradScaler('cuda', enabled=cuda and dtype == torch.float16)
    model.train(); history = []; step = 0; t0 = time.time()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    rng = random.Random(cfg['seed'])
    for ep in range(cfg['epochs']):
        rng.shuffle(data)
        batches = [data[i:i + cfg['batch']] for i in range(0, len(data), cfg['batch'])]
        running = []
        for bi, b in enumerate(batches):
            L = max(len(x) for x, _ in b)
            ids = torch.tensor([x + [tok.pad_token_id] * (L - len(x)) for x, _ in b], device=model.device)
            lab = torch.tensor([y + [-100] * (L - len(y)) for _, y in b], device=model.device)
            att = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x, _ in b], device=model.device)
            with torch.autocast('cuda', dtype=dtype, enabled=cuda):
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            scaler.scale(loss / cfg['grad_accum']).backward(); running.append(loss.item())
            if (bi + 1) % cfg['grad_accum'] == 0 or bi == len(batches) - 1:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); step += 1
                if step % 10 == 0 or step == total:
                    history.append({'step': step, 'epoch': ep, 'loss': sum(running) / len(running)}); running = []
                    print(f"  step {step}/{total}  loss {history[-1]['loss']:.4f}")
    secs = time.time() - t0
    model.save_pretrained(str(out / 'adapter')); tok.save_pretrained(str(out / 'adapter'))
    (out / 'adapter' / 'run_config.json').write_text(json.dumps(cfg, indent=2))
    (out / 'history.json').write_text(json.dumps(history, indent=2))
    stats = {'trainable_parameters': n, 'seconds': secs, 'examples': len(data), 'steps': total,
             'gpu': torch.cuda.get_device_name() if cuda else 'cpu',
             'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30 if cuda else None}
    (out / 'stats.json').write_text(json.dumps(stats, indent=2)); print(stats)
    del model, opt
    import gc; gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    return out


# ------------------------------------------------------------------ v3: expert iteration helpers
import re as _re


def expr_form(expression):
    """Shape of a question, e.g. '23 * 14 - 37' -> 'N * N - N' (N = multi-digit, n = one digit).
    Used only for analysis and data balancing (no arithmetic)."""
    return _re.sub(r'\d+', lambda m: 'N' if len(m.group()) > 1 else 'n', expression)


def merge_samples(*sample_lists):
    """Merge several sampling passes (e.g. base model + improved model) by question id."""
    merged = {}
    for lst in sample_lists:
        for s in lst:
            m = merged.setdefault(s['id'], {**s, 'completions': [], 'correct': []})
            m['completions'] += s['completions']; m['correct'] += s['correct']
    return list(merged.values())


def _clean_trace(c, expression):
    """Format-only checks (no arithmetic): enough written steps, no prompt echo, no repeated lines."""
    lines = [l.strip() for l in c.strip().splitlines() if l.strip()]
    if any(w in c for w in ('Example', 'Now calculate', 'calculate:')):
        return False
    if len(set(lines)) < len(lines):
        return False
    n_ops = len(_re.findall(r'(?<=\s)[-+*](?=\s)', expression))
    n_steps = sum('=' in l for l in lines[:-1])
    return n_steps >= n_ops if n_ops > 1 else True


def select_sft_v3(samples, seed=0, max_tokens_chars=400):
    """Correct, well-formatted traces. Harder questions for the model (low pass rate) get more distinct
    traces: 1 if pass>=0.9, 2 if pass>=0.5, else 3. Shortest clean traces first."""
    out = []
    for s in samples:
        pr = sum(s['correct']) / max(len(s['correct']), 1)
        want = 1 if pr >= 0.9 else 2 if pr >= 0.5 else 3
        seen, picked = set(), []
        for c, ok in sorted(zip(s['completions'], s['correct']), key=lambda x: len(x[0])):
            c = c.strip()
            if ok and c not in seen and len(c) <= max_tokens_chars and _clean_trace(c, s['expression']):
                seen.add(c); picked.append(c)
            if len(picked) == want:
                break
        out += [{'id': s['id'], 'difficulty': s['difficulty'], 'expression': s['expression'], 'completion': c}
                for c in picked]
    random.Random(seed).shuffle(out)
    return out


def grpo_pool(samples, keep_solved_frac=0.25, seed=0):
    """GRPO questions: every question the current model does NOT solve in all samples, plus a random
    fraction of the fully solved ones (so easy skills are not forgotten)."""
    rng = random.Random(seed)
    unsolved = [s['id'] for s in samples if not all(s['correct'])]
    solved = [s['id'] for s in samples if all(s['correct'])]
    return unsolved + rng.sample(solved, int(keep_solved_frac * len(solved)))


def form_table(results_or_samples, key='correct'):
    """Accuracy (or pass rate) by question shape."""
    import pandas as pd
    df = pd.DataFrame([{'difficulty': r['difficulty'], 'form': expr_form(r['expression']),
                        'acc': (sum(r['correct']) / len(r['correct'])) if isinstance(r.get('correct'), list)
                        else float(int(r['answer']) == r['prediction'])} for r in results_or_samples])
    return df.groupby(['difficulty', 'form'])['acc'].agg(['mean', 'count']).round(3)



# ------------------------------------------------------------------ compact traces (no arithmetic)
def compact_trace(text, label):
    """Turn a sampled completion whose answer matched the training label into a short training target:
    keep only the model's own equation lines (lines with '=' and a digit), rewrite LaTeX/Markdown symbols to
    plain text, drop the prose and any FINAL/boxed lines, then end with the strict line 'FINAL: <label>'.
    Pure text clean-up: nothing is computed, and every equation was written by the model.
    Returns None unless the last kept equation contains the label (so the steps lead to the answer)."""
    out = []
    for l in text.splitlines():
        l = (l.replace('\\times', '*').replace('\\cdot', '*').replace('×', '*').replace('÷', '/')
              .replace('\\div', '/'))
        l = _re.sub(r'\\boxed\{[^}]*\}', '', l)
        l = _re.sub(r'\\[\[\]()]|\*\*|\$|\\text\{[^}]*\}', '', l)
        l = _re.sub(r'^\s*(?:[-•]|\d+[.)])\s*', '', l).strip(' :')
        if '=' in l and _re.search(r'\d', l) and 'FINAL' not in l.upper() and len(l) <= 80:
            if not out or out[-1] != l:
                out.append(l)
    if not out or str(label) not in _re.findall(r'-?\d+', out[-1]):
        return None
    return '\n'.join(out) + f'\nFINAL: {label}'


def select_compact(samples, max_tokens=110, per_question=2, seed=0):
    """Up to `per_question` distinct compact traces per train question (shortest first), within the token budget.
    Only completions whose answer matched the training label are used."""
    out = []
    for s in samples:
        seen = []
        for c, ok in zip(s['completions'], s.get('lenient', s['correct'])):
            if not ok:
                continue
            t = compact_trace(c, s['answer'])
            if t and t not in seen and n_tokens(t) <= max_tokens:
                seen.append(t)
        seen.sort(key=len)
        out += [{'id': s['id'], 'difficulty': s['difficulty'], 'expression': s['expression'], 'completion': t}
                for t in seen[:per_question]]
    random.Random(seed).shuffle(out)
    return out


def answers_only_examples(rows):
    """Strictest reading of the SFT allowance (used as the controlled variation): target = 'FINAL: <answer>'."""
    return [{'id': r['id'], 'difficulty': r['difficulty'], 'expression': r['expression'],
             'completion': f"FINAL: {int(r['answer'])}"} for r in rows]
