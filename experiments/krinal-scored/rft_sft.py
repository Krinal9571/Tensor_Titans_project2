import json, math, random, time
from pathlib import Path
from common import (CAP, MAX_NEW_TOKENS, INVALID, messages, parse_answer, is_target_form,
                    needs_fine, is_fine_trace, fine_prefix, clean_completion)

def sample(rows, prompt, out_path, adapter=None, k=8, temperature=0.8, batch_prompts=16, seed=0, prefix_fn=None):
    import torch
    from inference import load_model
    out_path = Path(out_path)
    done = set()
    if out_path.exists():
        done = {json.loads(l)['id'] for l in out_path.read_text().splitlines() if l.strip()}
    todo = [r for r in rows if r['id'] not in done]
    if not todo:
        print(f'{out_path} already complete ({len(done)} questions)'); return out_path
    model, tok, _ = load_model(adapter)
    torch.manual_seed(seed)
    t0 = time.time()
    with out_path.open('a') as f:
        for i in range(0, len(todo), batch_prompts):
            chunk = todo[i:i + batch_prompts]
            prefixes = [(prefix_fn(r['expression']) if prefix_fn else None) or '' for r in chunk]
            texts = [tok.apply_chat_template(messages(r['expression'], prompt), tokenize=False,
                                             add_generation_prompt=True) + pf for r, pf in zip(chunk, prefixes)]
            enc = tok(texts, padding=True, add_special_tokens=False, return_tensors='pt').to(model.device)
            with torch.inference_mode():
                ids = model.generate(input_ids=enc['input_ids'], attention_mask=enc['attention_mask'],
                                     do_sample=True, temperature=temperature, top_p=1.0, top_k=None,
                                     num_return_sequences=k, max_new_tokens=MAX_NEW_TOKENS,
                                     pad_token_id=tok.pad_token_id, use_cache=True)
            comps = tok.batch_decode(ids[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)
            for j, r in enumerate(chunk):
                cs = [clean_completion(prefixes[j] + c) for c in comps[j * k:(j + 1) * k]]
                f.write(json.dumps({'id': r['id'], 'difficulty': r['difficulty'], 'expression': r['expression'],
                                    'answer': int(r['answer']), 'completions': cs,
                                    'correct': [parse_answer(c) == int(r['answer']) for c in cs]}) + '\n')
            f.flush()
            if (i // batch_prompts) % 10 == 0:
                n = i + len(chunk); el = time.time() - t0
                print(f'  sampled {n}/{len(todo)} questions  ({el/60:.1f} min, ~{el/n*(len(todo)-n)/60:.1f} min left)')
    del model
    import gc; gc.collect(); torch.cuda.empty_cache()
    return out_path

def load_samples(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]

def select_sft(samples, per_question=2, hard_repeat=2, target_repeat=2, seed=0):
    out = []
    for s in samples:
        target = is_target_form(s['expression'])
        must_split = needs_fine(s['expression'])
        seen, picked = set(), []
        for c, ok in sorted(zip(s['completions'], s['correct']), key=lambda x: len(x[0])):
            c = c.strip()
            if not ok or c in seen:
                continue
            if s['difficulty'] != 'easy' and '=' not in c:
                continue
            if must_split and not is_fine_trace(s['expression'], c):
                continue
            seen.add(c); picked.append(c)
            if len(picked) == per_question:
                break
        reps = target_repeat if target else hard_repeat if s['difficulty'] == 'hard' else 1
        out += [{'id': s['id'], 'difficulty': s['difficulty'], 'expression': s['expression'], 'completion': c}
                for c in picked] * reps
    random.Random(seed).shuffle(out)
    return out

def merge_samples(*groups):
    by_id = {}
    for g in groups:
        for s in g:
            if s['id'] in by_id:
                by_id[s['id']]['completions'] += s['completions']; by_id[s['id']]['correct'] += s['correct']
            else:
                by_id[s['id']] = {**s, 'completions': list(s['completions']), 'correct': list(s['correct'])}
    return list(by_id.values())

def target_stats(samples):
    t = [s for s in samples if needs_fine(s['expression'])]
    n = len(t) or 1
    any_ok = sum(any(s['correct']) for s in t)
    any_dec = sum(any(ok and is_fine_trace(s['expression'], c) for c, ok in zip(s['completions'], s['correct'])) for s in t)
    tot = sum(len(s['completions']) for s in t) or 1
    valid = sum(parse_answer(c) != INVALID for s in t for c in s['completions']) / tot
    dec_ok = sum(ok and is_fine_trace(s['expression'], c) for s in t for c, ok in zip(s['completions'], s['correct'])) / tot
    return {'questions': len(t), 'solved_any': round(any_ok / n, 3), 'solved_with_decomposition': round(any_dec / n, 3),
            'valid_rate': round(valid, 3), 'correct_and_decomposed_rate': round(dec_ok, 3)}

def grpo_ids(samples, drop_if_all_correct=True):
    return [s['id'] for s in samples
            if is_target_form(s['expression']) or not (drop_if_all_correct and all(s['correct']))]

def sample_stats(samples):
    import pandas as pd
    df = pd.DataFrame([{'difficulty': s['difficulty'], 'pass_rate': sum(s['correct']) / len(s['correct']),
                        'solved_any': any(s['correct']), 'solved_all': all(s['correct'])} for s in samples])
    return df.groupby('difficulty')[['pass_rate', 'solved_any', 'solved_all']].mean().round(3)

SFT_DEFAULT = dict(name='sft', prompt='stepwise', rank=7, alpha=14,
                   targets=['q_proj', 'k_proj', 'v_proj', 'o_proj'],
                   lr=1e-4, epochs=3, batch=8, grad_accum=2, warmup_ratio=0.05, seed=42, out_dir='runs')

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
                                             target_modules=cfg['targets'], rank_pattern=cfg.get('rank_pattern') or {},
                                             alpha_pattern=cfg.get('alpha_pattern') or {}, lora_dropout=0.0, bias='none'))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable parameters: {n:,}  (cap {CAP:,})'); assert 0 < n <= CAP

    end = '<|im_end|>' if '<|im_end|>' in tok.get_vocab() else tok.eos_token
    data = []
    for e in examples:
        p_ids = tok(tok.apply_chat_template(messages(e['expression'], cfg['prompt']), tokenize=False,
                                            add_generation_prompt=True), add_special_tokens=False)['input_ids']
        c_ids = tok(e['completion'] + end, add_special_tokens=False)['input_ids']
        if len(c_ids) > MAX_NEW_TOKENS - 4:
            continue
        data.append((p_ids + c_ids, [-100] * len(p_ids) + c_ids))
    print(f'SFT examples: {len(data)} (of {len(examples)}; longer than the 128-token budget are dropped)')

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
