"""RuBERT-base, two variants on two GPUs, five folds."""
import os, sys, time, json, gzip
from pathlib import Path
os.environ.update(TOKENIZERS_PARALLELISM='false', USE_TF='0', USE_FLAX='0', HF_HUB_DISABLE_XET='1', OMP_NUM_THREADS='2', HF_HUB_DOWNLOAD_TIMEOUT='90')
import numpy as np
W = Path(os.environ.get('AVITO_OUTPUT', 'runs'))
T = W / 'temp003'
T.mkdir(exist_ok=True, parents=True)
OUT = W / 'avito_gpu003.zip'
EPOCHS = 3
tiny = 'cointegrated/rubert-tiny2'
models = [tiny, 'ai-forever/ruBert-base']

def read():
    root = Path(os.environ.get('AVITO_INPUT', 'runs'))
    src = next((p for n in ('offers.json', 'offers.json.gz') for p in root.rglob(n) if p.is_file()), None)
    if src is None:
        raise FileNotFoundError('Run python -m training.train_cpu --prepare-only first')
    with (gzip.open if src.suffix == '.gz' else open)(src, 'rt', encoding='utf8') as f:
        meta, records = json.load(f)
    assert len(records) == 39592 and len(meta) == 26829
    return (meta, records)

def prepare(repo, folder, meta, records):
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer, BertWordPieceTokenizer
    from transformers import AutoModel
    rev = 'e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae' if repo == tiny else '05f37a2ca9e333fd18f30cd0c96c68d274793c69'
    path = Path(snapshot_download(repo, revision=rev, allow_patterns=['config.json', 'model.safetensors', 'vocab.txt', 'tokenizer.json'] + (['pytorch_model.bin'] if repo == models[1] else [])))
    model = AutoModel.from_pretrained(str(path), local_files_only=True, weights_only=True)
    model.save_pretrained(folder, safe_serialization=True)
    size = model.get_input_embeddings().num_embeddings
    del model
    tok = Tokenizer.from_file(str(path / 'tokenizer.json')) if (path / 'tokenizer.json').exists() else BertWordPieceTokenizer(str(path / 'vocab.txt'), lowercase=False)
    tok.no_truncation()
    tok.no_padding()
    cls, sep, mask, pad = [tok.token_to_id(t) for t in ['[CLS]', '[SEP]', '[MASK]', '[PAD]']]
    assert None not in [cls, sep, mask, pad]
    roles = {'Services': 'услуги', 'Realty': 'недвижимость', 'Transport': 'транспорт', 'Goods': 'товары'}
    owners = np.array([r[0] for r in records])
    f = np.array([meta[i][0] for i in owners])
    y = np.array([r[3] for r in records])
    assert np.all(y[f < 0] == -1) and np.all(np.isin(y[f >= 0], [0, 1]))
    for variant in range(2):
        x = np.full((len(records), 96), pad, np.int32)
        pos = []
        for i, (owner, text, price, _) in enumerate(records):
            left, right = text.split('[MASK]')
            tag = meta[owner][1]
            prefix = roles[tag] + ' . ' if variant else tag + ' '
            if variant and repo == tiny:
                right = right.lstrip()
                if right.startswith(price):
                    right = right[len(price):]
            seq = tok.encode(prefix + left, add_special_tokens=False).ids
            m = len(seq)
            seq += [mask] + tok.encode(right, add_special_tokens=False).ids
            lo = max(0, min(m - 46, len(seq) - 94))
            ids = [cls] + seq[lo:lo + 94] + [sep]
            x[i, :len(ids)] = ids
            pos.append(m - lo + 1)
        assert x.max() < size and np.all(x[np.arange(len(x)), pos] == mask)
        np.savez(folder / f'data{variant}.npz', x=x, pos=pos, y=y, f=f, owners=owners, pad=pad)
    return path.name

def batches(tr, owner, limit, rng):
    groups = np.split(tr, np.flatnonzero(np.diff(owner[tr])) + 1)
    rng.shuffle(groups)
    batch = []
    n = 0
    for g in groups:
        if n and n + len(g) > limit:
            yield (np.concatenate(batch), True)
            batch = []
            n = 0
        if len(g) > limit:
            for j in range(0, len(g), limit):
                yield (g[j:j + limit], False)
        else:
            batch.append(g)
            n += len(g)
    if n:
        yield (np.concatenate(batch), True)

def objective(z, y, groups, mix):
    import torch
    z = z.float()
    bce = torch.nn.functional.binary_cross_entropy_with_logits(z, y)
    if not mix:
        return bce
    g = torch.as_tensor(groups, device=z.device, dtype=torch.long)
    zero = z.new_zeros(int(groups[-1]) + 1)
    mass = z.clamp(-30, 30).exp()
    denom = 1 + zero.scatter_add(0, g, mass)
    positive = zero.scatter_add(0, g, mass * y)
    correct = positive + (zero.scatter_add(0, g, y) == 0).float()
    return 0.4 * bce + 0.6 * (denom.log() - correct.log()).mean()

def run(folder, variant, k, limit):
    import torch
    from transformers import AutoModel, get_linear_schedule_with_warmup
    from torch import nn
    seed = 42 + variant * 73 + k
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    a = np.load(folder / f'data{variant}.npz')
    f = a['f']
    owner = a['owners']
    pad = int(a['pad'])
    tr = np.flatnonzero((f >= 0) & (f != k))
    ev = np.flatnonzero((f == k) | (f < 0))
    x = torch.tensor(a['x'], dtype=torch.long, device='cuda')
    y = torch.tensor(a['y'], dtype=torch.float32, device='cuda')
    at = torch.tensor(a['pos'], dtype=torch.long, device='cuda')
    enc = AutoModel.from_pretrained(str(folder), local_files_only=True).cuda()
    head = nn.Sequential(nn.Dropout(0.2), nn.Linear(2 * enc.config.hidden_size, 1)).cuda()
    lr = 4e-05 if folder.name == 'tiny' else 2e-05
    opt = torch.optim.AdamW([{'params': enc.parameters(), 'lr': lr}, {'params': head.parameters(), 'lr': 0.0003}], weight_decay=0.01)
    plan = [list(batches(tr, owner, limit, rng)) for _ in range(EPOCHS)]
    steps = sum(map(len, plan))
    sched = get_linear_schedule_with_warmup(opt, int(0.08 * steps), steps)
    scaler = torch.amp.GradScaler('cuda', init_scale=4096)

    def logits(b):
        xx = x[b]
        h = enc(input_ids=xx, attention_mask=xx.ne(pad).long()).last_hidden_state
        return head(torch.cat([h[:, 0], h[torch.arange(len(b), device='cuda'), at[b]]], dim=1)).flatten()
    started = time.perf_counter()
    skips = 0
    for epoch, items in enumerate(plan, 1):
        enc.train()
        head.train()
        losses = []
        for b, complete in items:
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16):
                z = logits(b)
            g = np.r_[0, np.cumsum(np.diff(owner[b]) != 0)]
            loss = objective(z, y[b], g, variant and complete)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(head.parameters()), 1.0)
            scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale:
                sched.step()
            else:
                skips += 1
            losses.append(loss.detach())
        enc.eval()
        head.eval()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            p = torch.cat([logits(ev[i:i + 2 * limit]).float().sigmoid() for i in range(0, len(ev), 2 * limit)]).cpu().numpy()
        assert np.isfinite(p).all() and p.std() > 0.0001
        file = folder / f'v{variant}_f{k}_e{epoch}.npz'
        seconds = time.perf_counter() - started
        np.savez_compressed(file, idx=ev, p=p, seconds=seconds, skips=skips, loss=torch.stack(losses).mean().item(), batch=limit, seed=seed)
        print(folder.name, variant, k, epoch, round(seconds), skips, flush=True)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        run(Path(sys.argv[1]), *map(int, sys.argv[2:]))
    else:
        from training.gpu_runner import launch
        launch(Path(__file__), OUT, T / "base", read, prepare, models[1], 32)
