"""LoRA + GRPO training (single GPU). Every run starts from the frozen base model.

Usage:  python train_grpo.py --config runs/final/config.json
or from the notebook: from train_grpo import train; train(cfg)
"""
import argparse, csv, json, random, time
from pathlib import Path
from common import CAP, REWARDS, messages

DEFAULT = dict(
    name='final',
    prompt='plain',          # key of common.PROMPTS
    reward='shaped',            # key of common.REWARDS
    rank=7, alpha=14,
    targets=['q_proj', 'k_proj', 'v_proj', 'o_proj'],
    lr=5e-5, scheduler='cosine', warmup_ratio=0.05,
    steps=300,
    num_generations=8,          # group size G
    per_device_batch=4,         # completions per forward/backward micro-batch
    grad_accum=4,               # -> per_device_batch*grad_accum/G = 2 prompts per optimizer step
    temperature=1.0,
    beta=0.02,                  # KL penalty against the frozen reference model
    max_prompt_length=320,
    max_completion_length=128,
    curriculum='hard_weighted', # 'uniform' | 'hard_weighted' | 'easy_to_hard'
    grad_ckpt=False,            # True saves memory but makes sampling much slower (no KV cache)
    init_adapter=None,          # path of an SFT adapter to continue from (None = fresh LoRA)
    train_ids=None,             # path of a JSON list of train ids to use (data filtering); None = all rows
    save_steps=0,               # >0: save an adapter checkpoint every N steps (for validation-based selection)
    seed=42,
    data='train.csv',
    out_dir='runs',
)


def lora_param_count(rank, targets, layers=24, hidden=896, inter=4864, kv=128):
    dims = {'q_proj': (hidden, hidden), 'k_proj': (hidden, kv), 'v_proj': (hidden, kv), 'o_proj': (hidden, hidden),
            'gate_proj': (hidden, inter), 'up_proj': (hidden, inter), 'down_proj': (inter, hidden)}
    return layers * sum(rank * (dims[t][0] + dims[t][1]) for t in targets)


def build_prompt_order(rows, n_prompts, curriculum, seed):
    """Return the ordered list of training rows that GRPO will consume (shuffle is disabled in the trainer).
    Only training rows are used; rows are drawn without replacement per difficulty until exhausted."""
    rng = random.Random(seed)
    pools = {d: [r for r in rows if r['difficulty'] == d] for d in ('easy', 'medium', 'hard')}
    for p in pools.values():
        rng.shuffle(p)
    ptr = {d: 0 for d in pools}

    def take(d):
        if ptr[d] == len(pools[d]):
            rng.shuffle(pools[d]); ptr[d] = 0
        ptr[d] += 1
        return pools[d][ptr[d] - 1]

    def mix(weights):
        weights = {d: w for d, w in weights.items() if pools[d]} or {d: 1 for d in pools if pools[d]}
        return take(rng.choices(list(weights), weights=list(weights.values()))[0])

    if curriculum == 'uniform':
        return [mix({'easy': 1, 'medium': 1, 'hard': 1}) for _ in range(n_prompts)]
    if curriculum == 'hard_weighted':
        return [mix({'easy': .2, 'medium': .3, 'hard': .5}) for _ in range(n_prompts)]
    if curriculum == 'easy_to_hard':
        out = []
        for i in range(n_prompts):
            frac = i / max(n_prompts, 1)
            w = ({'easy': .5, 'medium': .5, 'hard': 0} if frac < .3 else
                 {'easy': .1, 'medium': .5, 'hard': .4} if frac < .6 else
                 {'easy': .15, 'medium': .25, 'hard': .6})
            out.append(mix(w))
        return out
    raise ValueError(curriculum)


def train(cfg):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer
    from inference import load_base

    cfg = {**DEFAULT, **cfg}
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in cfg.items()}
    out = Path(cfg['out_dir']) / cfg['name']; out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(cfg, indent=2))
    set_seed(cfg['seed'])

    model, tok, bf16 = load_base()
    if cfg['init_adapter']:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(cfg['init_adapter']), is_trainable=True)
        if cfg['beta'] > 0:
            print('Note: with an initial adapter the KL reference is the frozen BASE model (TRL disables the adapter).')
    else:
        model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=cfg['rank'], lora_alpha=cfg['alpha'],
                                                 target_modules=cfg['targets'], lora_dropout=0.0, bias='none'))
    for p in model.parameters():          # FP32 adapters are needed for FP16 gradient scaling
        if p.requires_grad:
            p.data = p.data.float()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable parameters: {n:,}  (cap {CAP:,})')
    assert 0 < n <= CAP, 'LoRA config exceeds the 1M trainable-parameter cap'

    with open(cfg['data'], newline='') as f:
        rows = list(csv.DictReader(f))
    if cfg['train_ids']:
        keep = set(json.loads(Path(cfg['train_ids']).read_text()))
        rows = [r for r in rows if r['id'] in keep]
        print(f'Data filter: training on {len(rows)} of the train questions')
    gen_batch = cfg['per_device_batch'] * cfg['grad_accum']
    assert gen_batch % cfg['num_generations'] == 0
    prompts_per_step = gen_batch // cfg['num_generations']
    order = build_prompt_order(rows, cfg['steps'] * prompts_per_step, cfg['curriculum'], cfg['seed'])
    counts = {d: sum(r['difficulty'] == d for r in order) for d in ('easy', 'medium', 'hard')}
    print(f'{len(order)} prompts ({prompts_per_step}/step, G={cfg["num_generations"]}); by difficulty: {counts}')
    ds = Dataset.from_list([{'prompt': messages(r['expression'], cfg['prompt']), 'answer': int(r['answer']),
                             'expression': r['expression']}
                            for r in order])

    use_cuda = torch.cuda.is_available()
    gcfg = GRPOConfig(
        output_dir=str(out), max_steps=cfg['steps'],
        per_device_train_batch_size=cfg['per_device_batch'], gradient_accumulation_steps=cfg['grad_accum'],
        num_generations=cfg['num_generations'], shuffle_dataset=False,
        max_prompt_length=cfg['max_prompt_length'], max_completion_length=cfg['max_completion_length'],
        learning_rate=cfg['lr'], lr_scheduler_type=cfg['scheduler'], warmup_ratio=cfg['warmup_ratio'],
        temperature=cfg['temperature'], top_p=1.0, top_k=None, beta=cfg['beta'], loss_type='grpo',
        num_iterations=1, fp16=use_cuda and not bf16, bf16=use_cuda and bf16,
        gradient_checkpointing=cfg['grad_ckpt'],
        gradient_checkpointing_kwargs={'use_reentrant': False} if cfg['grad_ckpt'] else None,
        use_vllm=False, logging_steps=5, report_to='none',
        save_strategy='steps' if cfg['save_steps'] else 'no', save_steps=cfg['save_steps'] or 500,
        save_only_model=True,
        remove_unused_columns=False, seed=cfg['seed'], use_cpu=not use_cuda,
    )
    trainer = GRPOTrainer(model=model, args=gcfg, processing_class=tok,
                          reward_funcs=REWARDS[cfg['reward']], train_dataset=ds)
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    trainer.train()
    secs = time.monotonic() - start

    trainer.save_model(str(out / 'adapter')); tok.save_pretrained(str(out / 'adapter'))
    for d in [out / 'adapter', *out.glob('checkpoint-*')]:   # lets inference.py find the prompt template
        (d / 'run_config.json').write_text(json.dumps(cfg, indent=2))
    (out / 'history.json').write_text(json.dumps(trainer.state.log_history, indent=2))
    stats = {'trainable_parameters': n, 'seconds': secs, 'steps': cfg['steps'], 'seed': cfg['seed'],
             'gpu': torch.cuda.get_device_name() if use_cuda else 'cpu',
             'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30 if use_cuda else None}
    (out / 'stats.json').write_text(json.dumps(stats, indent=2)); print(stats)
    del trainer, model
    import gc; gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--config', default=None)
    a = ap.parse_args()
    train(json.loads(Path(a.config).read_text()) if a.config else {})
