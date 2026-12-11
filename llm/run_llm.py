"""CLI runner for zero-shot evaluation and 5-fold QLoRA fine-tuning of open-source LLMs."""
import argparse
import gc
import json
import math
import os
import re
import shutil
import time
import traceback

import numpy as np
import pandas as pd

MODELS = {
    'tinyllama': 'TinyLlama/TinyLlama-1.1B-Chat-v1.0',
    'qwen7b': 'Qwen/Qwen2.5-7B-Instruct',
    'qwen32b': 'Qwen/Qwen2.5-32B-Instruct',
}
MODEL_KEYS = ['tinyllama', 'qwen7b', 'qwen32b']
SPLITS = ['solvent', 'polymer']
FOLDS = [1, 2, 3, 4, 5]
EFFECTIVE_BS = 16
LORA_R, LORA_ALPHA = 16, 32
WELL_FORMED_GATE = 0.98
BASE_COLS = ['polymer_id', 'solvent', 'T_C', 'fold_polymer', 'fold_solvent', 'true_cls', 'true_chi']

SYSTEM = 'You are a chemist expert in predicting polymer-solvent compatibility (COSMO-RS chi parameter).'
FORMAT_HINT = (
    ' Answer in exactly this format: "compatible, chi = X.XXX" or '
    '"incompatible, chi = X.XXX".'
)
ANS_RE = re.compile(r'\b(incompatible|compatible)\b.{0,40}?chi\s*=\s*(-?\d+(?:\.\d+)?)', re.I | re.S)


def parse_answer(text):
    m = ANS_RE.search(text or '')
    return (m.group(1).lower(), float(m.group(2))) if m else ('invalid', np.nan)


def parsed_cols(outs):
    p = [parse_answer(o) for o in outs]
    return [a for a, _ in p], [b for _, b in p]


def save_csv_atomic(df, path):
    tmp = path + '.tmp'
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def load_rows(data_dir):
    def _read_jsonl(p):
        assert os.path.exists(p), f'Missing dataset file: {p}'
        with open(p) as f:
            return [json.loads(l) for l in f]

    smiles_recs = _read_jsonl(os.path.join(data_dir, 'main_smiles.jsonl'))
    names_recs = _read_jsonl(os.path.join(data_dir, 'main_names.jsonl'))
    assert len(smiles_recs) == len(names_recs) == 2100, (len(smiles_recs), len(names_recs))

    rows = []
    for s, n in zip(smiles_recs, names_recs):
        for key in ('polymer_id', 'T_C', 'fold_solvent', 'fold_polymer', 'answer'):
            assert s[key] == n[key], f'SMILES/name files are not row-aligned at key {key}'
        tc, tx = parse_answer(s['answer'])
        assert tc != 'invalid', f'Unparseable reference answer: {s["answer"]}'
        rows.append(
            dict(
                polymer_id=s['polymer_id'],
                solvent=s['solvent'],
                T_C=s['T_C'],
                fold_polymer=int(s['fold_polymer']),
                fold_solvent=int(s['fold_solvent']),
                user_smiles=s['prompt'],
                user_names=n['prompt'],
                answer=s['answer'].strip(),
                true_cls=tc,
                true_chi=tx,
            )
        )
    return rows


def metrics(df, pc, px):
    """pc/px = predicted class / chi columns. Invalid outputs count as wrong for class metrics."""
    from sklearn.metrics import f1_score, matthews_corrcoef, mean_absolute_error, r2_score, roc_auc_score

    ok = df[pc].isin(['compatible', 'incompatible'])
    flip = df['true_cls'].map({'compatible': 'incompatible', 'incompatible': 'compatible'})
    pred = df[pc].where(ok, flip)
    y = (df['true_cls'] == 'incompatible').astype(int)
    p = (pred == 'incompatible').astype(int)
    r = dict(
        n=len(df),
        well_formed=ok.mean(),
        acc=(y == p).mean(),
        f1=f1_score(y, p, zero_division=0),
        mcc=matthews_corrcoef(y, p) if y.nunique() > 1 else np.nan,
        auc=np.nan,
        mae=np.nan,
        r2=np.nan,
    )
    v = df[df[px].notna()]
    if len(v) > 2:
        r['mae'] = mean_absolute_error(v['true_chi'], v[px])
        r['r2'] = r2_score(v['true_chi'], v[px])
        yv = (v['true_cls'] == 'incompatible').astype(int)
        if yv.nunique() > 1:
            r['auc'] = roc_auc_score(yv, v[px])
    return r


def fmt(m):
    return ' | '.join(f'{k} {v:.3f}' for k, v in m.items() if k != 'n' and pd.notna(v))


def _hw_config():
    import torch

    assert torch.cuda.is_available(), 'CUDA GPU required (A100 80 GB recommended for Qwen2.5-32B).'
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    big = gpu_gb >= 70
    use_bf16 = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    gen_bs = 32 if big else 8
    return gpu_gb, big, use_bf16, compute_dtype, gen_bs


def _batch_cfg(mk, big):
    bs = (8 if big else 2) if mk == 'qwen32b' else (16 if big else 8)
    return bs, EFFECTIVE_BS // bs


def _cleanup():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _get_tokenizer(mk):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODELS[mk])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def _load_base(mk, compute_dtype):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=compute_dtype,
    )
    return AutoModelForCausalLM.from_pretrained(
        MODELS[mk], quantization_config=bnb, device_map='auto', torch_dtype=compute_dtype
    )


def _generate(model, tok, users, max_new_tokens, bs):
    """Batched greedy generation (longest prompts first to minimize padding)."""
    import torch

    with torch.no_grad():
        tok.padding_side = 'left'
        prompts = [
            tok.apply_chat_template(
                [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': u}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for u in users
        ]
        order = np.argsort([len(p) for p in prompts])[::-1]
        outs = [None] * len(prompts)
        for i in range(0, len(order), bs):
            idx = order[i : i + bs]
            batch = tok([prompts[j] for j in idx], return_tensors='pt', padding=True).to(model.device)
            out = model.generate(
                **batch,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.pad_token_id,
            )
            texts = tok.batch_decode(out[:, batch['input_ids'].shape[1] :], skip_special_tokens=True)
            for j, t in zip(idx, texts):
                outs[j] = t.strip()
        return outs


def run_zeroshot(mk, rows, run_dir, max_new_tokens, gen_bs, compute_dtype):
    mdir = os.path.join(run_dir, mk)
    os.makedirs(mdir, exist_ok=True)
    todo = [pt for pt in ('smiles', 'names') if not os.path.exists(os.path.join(mdir, f'zeroshot_{pt}.csv'))]
    if not todo:
        print(f'[{mk}] zero-shot already done')
        return
    tok = _get_tokenizer(mk)
    model = _load_base(mk, compute_dtype)
    for pt in todo:
        t0 = time.time()
        outs = _generate(model, tok, [r[f'user_{pt}'] + FORMAT_HINT for r in rows], max_new_tokens, gen_bs)
        df = pd.DataFrame([{c: r[c] for c in BASE_COLS} for r in rows])
        df['raw'] = outs
        df['pred_cls'], df['pred_chi'] = parsed_cols(outs)
        save_csv_atomic(df, os.path.join(mdir, f'zeroshot_{pt}.csv'))
        print(f'[{mk}] zero-shot {pt}: {fmt(metrics(df, "pred_cls", "pred_chi"))}  ({(time.time()-t0)/60:.1f} min)')
    del model
    _cleanup()


def run_fold(
    mk,
    seed,
    split,
    k,
    rows,
    out_dir,
    ckpt_root,
    epochs,
    lr,
    save_steps,
    save_adapter,
    max_new_tokens,
    big,
    use_bf16,
    compute_dtype,
    gen_bs,
):
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import set_seed
    from transformers.trainer_utils import get_last_checkpoint
    from trl import SFTConfig, SFTTrainer

    pred_path = os.path.join(out_dir, f'pred_fold{k}.csv')
    if os.path.exists(pred_path):
        print(f'[{mk} s{seed} {split} f{k}] done, skipping')
        return
    os.makedirs(out_dir, exist_ok=True)
    fold_key = f'fold_{split}'
    train = [r for r in rows if r[fold_key] != k]
    test = [r for r in rows if r[fold_key] == k]
    assert len(train) == 1680 and len(test) == 420

    adapter_dir = os.path.join(out_dir, f'adapter_fold{k}')
    ckpt_dir = os.path.join(ckpt_root, f'{mk}_s{seed}_{split}_f{k}')
    have_adapter = save_adapter and os.path.exists(os.path.join(adapter_dir, 'adapter_config.json'))

    t0 = time.time()
    set_seed(seed)
    tok = _get_tokenizer(mk)
    tok.padding_side = 'right'
    model = _load_base(mk, compute_dtype)
    trainer = None

    if have_adapter:
        print(f'[{mk} s{seed} {split} f{k}] adapter found -> skipping training, generating only')
        gen_model = PeftModel.from_pretrained(model, adapter_dir)
        losses = []
    else:
        bs, ga = _batch_cfg(mk, big)
        total = math.ceil(len(train) / (bs * ga)) * epochs
        save_strategy = 'steps' if save_steps > 0 else 'no'
        sft_kwargs = dict(
            output_dir=ckpt_dir,
            per_device_train_batch_size=bs,
            gradient_accumulation_steps=ga,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={'use_reentrant': False},
            learning_rate=lr,
            warmup_steps=max(1, round(0.1 * total)),
            num_train_epochs=epochs,
            logging_steps=50,
            save_strategy=save_strategy,
            optim='paged_adamw_8bit',
            bf16=use_bf16,
            fp16=not use_bf16,
            max_length=512,
            completion_only_loss=True,
            report_to='none',
            seed=seed,
            disable_tqdm=True,
        )
        if save_steps > 0:
            sft_kwargs['save_steps'] = save_steps
            sft_kwargs['save_total_limit'] = 1
        args = SFTConfig(**sft_kwargs)
        peft_config = LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            target_modules='all-linear',
            lora_dropout=0.05,
            bias='none',
            task_type='CAUSAL_LM',
        )
        train_ds = Dataset.from_list(
            [
                {
                    'prompt': [
                        {'role': 'system', 'content': SYSTEM},
                        {'role': 'user', 'content': r['user_smiles']},
                    ],
                    'completion': [{'role': 'assistant', 'content': r['answer']}],
                }
                for r in train
            ]
        )
        trainer = SFTTrainer(model=model, args=args, train_dataset=train_ds, processing_class=tok, peft_config=peft_config)
        last = get_last_checkpoint(ckpt_dir) if save_steps > 0 and os.path.isdir(ckpt_dir) else None
        print(
            f'[{mk} s{seed} {split} f{k}] '
            + (f'RESUMING from {os.path.basename(last)}' if last else 'training from scratch')
        )
        trainer.train(resume_from_checkpoint=last)
        with open(os.path.join(out_dir, f'trainlog_fold{k}.json'), 'w') as fh:
            json.dump(trainer.state.log_history, fh, indent=1)
        losses = [round(h['loss'], 3) for h in trainer.state.log_history if 'loss' in h]
        if save_adapter:
            tmp = adapter_dir + '_tmp'
            shutil.rmtree(tmp, ignore_errors=True)
            trainer.model.save_pretrained(tmp)
            os.rename(tmp, adapter_dir)
        gen_model = trainer.model

    t_train = (time.time() - t0) / 60
    res = pd.DataFrame([{c: r[c] for c in BASE_COLS} for r in test])
    for pt in ('smiles', 'names'):
        outs = _generate(gen_model, tok, [r[f'user_{pt}'] for r in test], max_new_tokens, gen_bs)
        res[f'{pt}_raw'] = outs
        res[f'{pt}_cls'], res[f'{pt}_chi'] = parsed_cols(outs)
    save_csv_atomic(res, pred_path)
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    loss_str = f'loss {losses[0]}->{losses[-1]} | ' if losses else ''
    print(f'[{mk} s{seed} {split} f{k}] {loss_str}train {t_train:.1f} min | total {(time.time()-t0)/60:.1f} min')
    print('   SMILES:', fmt(metrics(res, 'smiles_cls', 'smiles_chi')))
    print('   NAMES :', fmt(metrics(res, 'names_cls', 'names_chi')))
    del trainer, model, gen_model
    _cleanup()


def write_summaries(run_dir, rows, model_keys, splits, folds, seed):
    from sklearn.metrics import matthews_corrcoef

    sum_dir = os.path.join(run_dir, 'summary')
    os.makedirs(sum_dir, exist_ok=True)
    pt_list = ('smiles', 'names')

    res_map, zs_map = {}, {}
    for mk in model_keys:
        for pt in pt_list:
            p = os.path.join(run_dir, mk, f'zeroshot_{pt}.csv')
            if mk == 'qwen32b' and pt == 'smiles' and os.path.exists(os.path.join(run_dir, mk, 'zeroshot_smiles_v2.csv')):
                p = os.path.join(run_dir, mk, 'zeroshot_smiles_v2.csv')
            if os.path.exists(p):
                zs_map[(mk, pt)] = pd.read_csv(p)
        for split in splits:
            d = os.path.join(run_dir, mk, f'seed{seed}', split)
            parts = [
                pd.read_csv(os.path.join(d, f'pred_fold{k}.csv')).assign(fold=k)
                for k in folds
                if os.path.exists(os.path.join(d, f'pred_fold{k}.csv'))
            ]
            if parts:
                res_map[(mk, seed, split)] = pd.concat(parts, ignore_index=True)

    # 1) pooled OOF
    pooled = []
    for (mk, sd, split), df in res_map.items():
        for pt in pt_list:
            pooled.append(
                dict(model=mk, seed=sd, split=split, prompt=pt, kind='QLoRA',
                     folds=df['fold'].nunique(), **metrics(df, f'{pt}_cls', f'{pt}_chi'))
            )
    for (mk, pt), df in zs_map.items():
        pooled.append(
            dict(model=mk, seed='-', split='all', prompt=pt, kind='zero-shot', folds='-',
                 **metrics(df, 'pred_cls', 'pred_chi'))
        )
    maj = max(
        np.mean([r['true_cls'] == 'incompatible' for r in rows]),
        1 - np.mean([r['true_cls'] == 'incompatible' for r in rows]),
    )
    pooled.append(dict(model='majority-class', seed='-', split='all', prompt='-', kind='reference', folds='-', n=2100, acc=maj))
    pd.DataFrame(pooled).to_csv(os.path.join(sum_dir, 'table_pooled.csv'), index=False)

    # 2) fold-level mean +- SD
    fold_rows = []
    for (mk, sd, split), df in res_map.items():
        for pt in pt_list:
            fm = pd.DataFrame([metrics(g, f'{pt}_cls', f'{pt}_chi') for _, g in df.groupby('fold')])
            r = dict(model=mk, seed=sd, split=split, prompt=pt)
            for c in ('acc', 'f1', 'mcc', 'mae', 'r2'):
                r[f'{c}_mean'] = fm[c].mean()
                r[f'{c}_sd'] = fm[c].std()
            fold_rows.append(r)
    pd.DataFrame(fold_rows).to_csv(os.path.join(sum_dir, 'table_foldlevel.csv'), index=False)

    # 3) name vs SMILES
    name_rows = []
    for (mk, sd, split), df in res_map.items():
        ms, mn = metrics(df, 'smiles_cls', 'smiles_chi'), metrics(df, 'names_cls', 'names_chi')
        name_rows.append(
            dict(
                model=mk, seed=sd, split=split,
                acc_smiles=ms['acc'], acc_names=mn['acc'], d_acc=mn['acc'] - ms['acc'],
                mcc_smiles=ms['mcc'], mcc_names=mn['mcc'], d_mcc=mn['mcc'] - ms['mcc'],
                mae_smiles=ms['mae'], mae_names=mn['mae'], d_mae=mn['mae'] - ms['mae'],
                wf_names=mn['well_formed'], class_agreement=(df['smiles_cls'] == df['names_cls']).mean(),
            )
        )
    pd.DataFrame(name_rows).to_csv(os.path.join(sum_dir, 'table_name_drop.csv'), index=False)

    # 4) cutoff sensitivity
    cut_rows = []
    for (mk, sd, split), df in res_map.items():
        for pt in pt_list:
            v = df[df[f'{pt}_chi'].notna()]
            for cut in (0.4, 0.5, 0.6):
                y = (v['true_chi'] >= cut).astype(int)
                p = (v[f'{pt}_chi'] >= cut).astype(int)
                cut_rows.append(
                    dict(model=mk, seed=sd, split=split, prompt=pt, cut=cut, acc=(y == p).mean(),
                         mcc=matthews_corrcoef(y, p) if y.nunique() > 1 else np.nan,
                         majority_acc=max(y.mean(), 1 - y.mean()))
                )
    pd.DataFrame(cut_rows).to_csv(os.path.join(sum_dir, 'table_cutoff.csv'), index=False)

    # 5) per-group
    grp_rows = []
    for (mk, sd, split), df in res_map.items():
        gkey = 'polymer_id' if split == 'polymer' else 'solvent'
        for pt in pt_list:
            d = df.assign(correct=(df[f'{pt}_cls'] == df['true_cls']), abserr=(df[f'{pt}_chi'] - df['true_chi']).abs())
            g = d.groupby(gkey).agg(acc=('correct', 'mean'), mae=('abserr', 'mean'), n=('correct', 'size')).reset_index()
            g.insert(0, 'prompt', pt); g.insert(0, 'split', split); g.insert(0, 'seed', sd); g.insert(0, 'model', mk)
            grp_rows.append(g.rename(columns={gkey: 'group'}))
    if grp_rows:
        pd.concat(grp_rows, ignore_index=True).to_csv(os.path.join(sum_dir, 'table_per_group.csv'), index=False)
    print('Saved summaries to', sum_dir)


def main():
    ap = argparse.ArgumentParser(
        description='Zero-shot evaluation and 5-fold QLoRA fine-tuning for polysaccharide-solvent compatibility.'
    )
    ap.add_argument('--data_dir', default='data', help='Directory with main_smiles.jsonl and main_names.jsonl')
    ap.add_argument('--out_dir', default='results/llm', help='Output directory for predictions and summaries')
    ap.add_argument('--model', choices=['tinyllama', 'qwen7b', 'qwen32b', 'all'], default='all')
    ap.add_argument('--split', choices=['solvent', 'polymer', 'both'], default='both')
    ap.add_argument('--fold', type=int, choices=FOLDS, default=None, help='Single fold 1..5 (default: all 5)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--zeroshot_only', action='store_true', help='Run zero-shot inference only')
    ap.add_argument('--skip_zeroshot', action='store_true', help='Skip zero-shot inference')
    ap.add_argument('--max_new_tokens', type=int, default=None, help='Defaults to 256 for zero-shot and 32 for QLoRA')
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--save_steps', type=int, default=35, help='Checkpoint cadence (0 disables mid-fold saving)')
    ap.add_argument('--save_adapter', action='store_true', help='Persist final LoRA adapter_fold* weights')
    ap.add_argument('--ckpt_dir', default=None, help='Checkpoint scratch directory (default: <out_dir>/.ckpt)')
    args = ap.parse_args()

    model_keys = MODEL_KEYS if args.model == 'all' else [args.model]
    splits = SPLITS if args.split == 'both' else [args.split]
    folds = [args.fold] if args.fold is not None else FOLDS
    ckpt_root = args.ckpt_dir or os.path.join(args.out_dir, '.ckpt')

    import datasets
    import transformers
    import warnings

    datasets.disable_progress_bars()
    transformers.utils.logging.disable_progress_bar()
    transformers.utils.logging.set_verbosity_error()
    warnings.filterwarnings('ignore')

    gpu_gb, big, use_bf16, compute_dtype, gen_bs = _hw_config()
    rows = load_rows(args.data_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    print(f'GPU {gpu_gb:.0f} GB | bf16={use_bf16} | rows={len(rows)} | out={args.out_dir}')

    failed = []
    for mk in model_keys:
        if not args.skip_zeroshot:
            try:
                zs_tokens = args.max_new_tokens if args.max_new_tokens is not None else 256
                run_zeroshot(mk, rows, args.out_dir, zs_tokens, gen_bs, compute_dtype)
            except Exception:
                traceback.print_exc()
                failed.append((mk, 'zeroshot'))
        if args.zeroshot_only:
            continue
        ft_tokens = args.max_new_tokens if args.max_new_tokens is not None else 32
        for split in splits:
            out_dir = os.path.join(args.out_dir, mk, f'seed{args.seed}', split)
            for k in folds:
                try:
                    run_fold(
                        mk, args.seed, split, k, rows, out_dir, ckpt_root,
                        args.epochs, args.lr, args.save_steps, args.save_adapter,
                        ft_tokens, big, use_bf16, compute_dtype, gen_bs,
                    )
                except Exception:
                    traceback.print_exc()
                    failed.append((mk, args.seed, split, k))
                    break

    write_summaries(args.out_dir, rows, model_keys, splits, FOLDS, args.seed)
    if failed:
        raise SystemExit(f'Completed with failures: {failed}')


if __name__ == '__main__':
    main()
