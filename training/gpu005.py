"""RuBERT-base, two variants on two GPUs, five folds."""
import os, sys, time, json, gzip, subprocess, traceback, zipfile, hashlib
from pathlib import Path
os.environ.update(TOKENIZERS_PARALLELISM='false', USE_TF='0', USE_FLAX='0', HF_HUB_DISABLE_XET='1', OMP_NUM_THREADS='2', HF_HUB_DOWNLOAD_TIMEOUT='90')
import numpy as np
W = Path(os.environ.get('AVITO_OUTPUT', 'runs'))
T = W / 'temp005'
T.mkdir(exist_ok=True, parents=True)
OUT = W / 'avito_gpu005.zip'
EPOCHS = 3
tiny = 'cointegrated/rubert-tiny2'
models = [tiny, 'ai-forever/ruBert-base', 'google-bert/bert-base-multilingual-cased']

def read():
    root = Path(os.environ.get('AVITO_INPUT', 'runs'))
    src = next((p for n in ('avito004.json', 'avito004.json.gz') for p in root.rglob(n) if p.is_file()), None)
    if src is None:
        raise FileNotFoundError('Add Input: avito004.json.gz (private)')
    with (gzip.open if src.suffix == '.gz' else open)(src, 'rt', encoding='utf8') as f:
        meta, records = json.load(f)
    assert len(records) == 39592 and len(meta) == 26829
    return (meta, records)

def prepare(repo, folder, meta, records):
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer, BertWordPieceTokenizer
    from transformers import AutoModel
    rev = 'e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae' if repo == tiny else '05f37a2ca9e333fd18f30cd0c96c68d274793c69' if repo == models[1] else '05f37a2ca9e333fd18f30cd0c96c68d274793c69'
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
    y = np.array([r[5] for r in records])
    assert np.all(y[f < 0] == -1) and np.all(np.isin(y[f >= 0], [0, 1]))
    feat = np.asarray([r[4] for r in records], dtype=np.float32)
    assert feat.shape == (len(records), 59) and np.isfinite(feat).all()
    maxlen = 160
    ends = []
    x = np.full((len(records), maxlen), pad, np.int32)
    pos = []
    lengths = []
    encode = lambda text: tok.encode(text, add_special_tokens=False).ids
    for i, (owner, left, price, right, _, _) in enumerate(records):
        prefix = [cls] + encode(roles[meta[owner][1]] + ' .') + [sep]
        before = encode(left)
        middle = [mask] + encode(price)[:20] + [sep]
        after = encode(right)
        room = maxlen - len(prefix) - len(middle) - 1
        n = min(len(before), max(room - len(after), room // 2))
        seq = prefix + before[len(before) - n:]
        pos.append(len(seq))
        ends.append(len(seq) + len(middle) - 1)
        ids = seq + middle + after[:room - n] + [sep]
        x[i, :len(ids)] = ids
        lengths.append(len(ids))
    assert x.max() < size and np.all(x[np.arange(len(x)), pos] == mask)
    np.savez(folder / 'data.npz', x=x, pos=pos, y=y, f=f, owners=owners, pad=pad, feat=feat, lengths=lengths, ends=ends, service=[meta[i][1] == 'Services' for i in owners])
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

def objective(z, y, groups, mix, w=None):
    import torch
    z = z.float()
    if w is None:
        w = torch.ones_like(y)
    bce = (torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction='none') * w).sum() / w.sum()
    if not mix:
        return bce
    g = torch.as_tensor(groups, device=z.device, dtype=torch.long)
    zero = z.new_zeros(int(groups[-1]) + 1)
    mass = z.clamp(-30, 30).exp()
    denom = 1 + zero.scatter_add(0, g, mass)
    positive = zero.scatter_add(0, g, mass * y)
    correct = positive + (zero.scatter_add(0, g, y) == 0).float()
    gw = w[np.r_[0, np.flatnonzero(np.diff(groups)) + 1]]
    return 0.4 * bce + 0.6 * ((denom.log() - correct.log()) * gw).sum() / gw.sum()

def run(folder, variant, k, limit):
    import torch
    from transformers import AutoModel, get_linear_schedule_with_warmup
    from torch import nn
    seed = 911 + k
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    a = np.load(folder / 'data.npz')
    f = a['f']
    owner = a['owners']
    pad = int(a['pad'])
    tr = np.flatnonzero((f >= 0) & (f != k))
    ev = np.flatnonzero((f == k) | (f < 0))
    x = torch.tensor(a['x'], dtype=torch.long, device='cuda')
    y = torch.tensor(a['y'], dtype=torch.float32, device='cuda')
    at = torch.tensor(a['pos'], dtype=torch.long, device='cuda')
    enc = AutoModel.from_pretrained(str(folder), local_files_only=True).cuda()
    lengths = a['lengths']
    u = a['feat']
    u = (u - u[tr].mean(0)) / u[tr].std(0).clip(min=0.001)
    ends = torch.tensor(a['ends'], dtype=torch.long, device='cuda')
    weights = torch.tensor(1 + variant * 1.5 * a['service'], dtype=torch.float32, device='cuda')
    feat = torch.tensor(u.clip(-4, 4), dtype=torch.float32, device='cuda')
    head = nn.Sequential(nn.Dropout(0.15), nn.Linear(3 * enc.config.hidden_size + feat.shape[1], 192), nn.GELU(), nn.Dropout(0.12), nn.Linear(192, 1)).cuda()
    lr = 4e-05 if folder.name == 'tiny' else 2e-05
    opt = torch.optim.AdamW([{'params': enc.parameters(), 'lr': lr}, {'params': head.parameters(), 'lr': 0.0003}], weight_decay=0.01)
    plan = [list(batches(tr, owner, limit, rng)) for _ in range(EPOCHS)]
    steps = sum(map(len, plan))
    sched = get_linear_schedule_with_warmup(opt, int(0.08 * steps), steps)
    scaler = torch.amp.GradScaler('cuda', init_scale=4096)

    def logits(b, short=False):
        width = int((lengths[b].max() + 7) // 8 * 8)
        xx = x[b, :width]
        tokens = torch.arange(width, device='cuda')[None, :]
        visible = xx.ne(pad)
        if short:
            visible = visible & ((tokens < 6) | (tokens >= at[b, None] - 32) & (tokens <= ends[b, None] + 32))
        h = enc(input_ids=xx, attention_mask=visible.long()).last_hidden_state
        span = ((tokens > at[b, None]) & (tokens < ends[b, None])).float()
        pooled = (h * span.unsqueeze(-1)).sum(1) / span.sum(1, keepdim=True).clamp(min=1)
        return head(torch.cat([h[:, 0], h[torch.arange(len(b), device='cuda'), at[b]], pooled, feat[b]], dim=1)).flatten()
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
            loss = objective(z, y[b], g, complete, weights[b])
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
            shortp = np.empty(0, np.float32)
            if epoch >= 2:
                shortp = torch.cat([logits(ev[i:i + 2 * limit], True).float().sigmoid() for i in range(0, len(ev), 2 * limit)]).cpu().numpy()
                assert np.isfinite(shortp).all()
            bench = {}
            if epoch == 2 and k == 0 and (variant == 0) and torch.cuda.is_available():
                test_ids = np.flatnonzero(f == -2)
                for width0 in [96, 160]:
                    ids = x[test_ids, :width0].contiguous()

                    def bench_run():
                        for a0 in range(0, len(ids), 2 * limit):
                            bb = ids[a0:a0 + 2 * limit]
                            enc(input_ids=bb, attention_mask=bb.ne(pad).long()).last_hidden_state
                    enc(input_ids=ids[:2 * limit], attention_mask=ids[:2 * limit].ne(pad).long())
                    torch.cuda.synchronize()
                    tick = time.perf_counter()
                    bench_run()
                    torch.cuda.synchronize()
                    bench[str(width0)] = [len(ids), time.perf_counter() - tick, 2 * limit]
                print('Test forward benchmark', bench, flush=True)
        assert np.isfinite(p).all() and p.std() > 0.0001
        file = folder / f'v{variant}_f{k}_e{epoch}.npz'
        seconds = time.perf_counter() - started
        np.savez_compressed(file, idx=ev, p=p, shortp=shortp, bench=json.dumps(bench), seconds=seconds, skips=skips, loss=torch.stack(losses).mean().item(), batch=limit, seed=seed)
        print(folder.name, variant, k, epoch, round(seconds), skips, flush=True)

def main():
    import torch
    meta, records = read()
    assert torch.cuda.device_count() >= 2, 'Select T4 x2'
    started = time.time()
    fingerprint = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    log = {'script': fingerprint, 'torch': str(torch.__version__), 'models': {}, 'failed': [], 'done': []}
    files = {}
    if OUT.exists():
        with zipfile.ZipFile(OUT) as z:
            prev = json.loads(z.read('manifest.json'))
            if prev['script'] != fingerprint:
                raise ValueError('Back up the previous ZIP before changing code')
            files = {n: z.read(n) for n in z.namelist() if n.endswith('.npz')}
            log['done'] = prev['done']
            log['models'] = prev['models']

    def checkpoint():
        log['elapsed'] = round(time.time() - started)
        tmp = OUT.with_suffix('.tmp')
        with zipfile.ZipFile(tmp, 'w') as z:
            z.writestr('manifest.json', json.dumps(log, indent=2))
            for n, b in files.items():
                z.writestr(n, b)
        tmp.replace(OUT)
        print('Saved', len(files), 'predictions in', OUT, log['elapsed'], 's', flush=True)
    for name, repos, limit in [('base', models[1:2], 24)]:
        folder = T / name
        folder.mkdir(exist_ok=True)
        if all((f'{name}_{v}_{k}' in log['done'] for v in range(2) for k in range(5))):
            continue
        ready = False
        for repo in repos:
            if name in log['models'] and log['models'][name]['repo'] != repo:
                continue
            try:
                print('Preparing', repo, flush=True)
                rev = prepare(repo, folder, meta, records)
                info = dict(repo=repo, revision=rev)
                assert name not in log['models'] or log['models'][name] == info
                log['models'][name] = info
                ready = True
                break
            except Exception as e:
                traceback.print_exc()
                log['failed'].append([repo, type(e).__name__])
        if not ready:
            checkpoint()
            continue

        def launch(v, k, bs):
            print('Starting', name, v, k, bs, flush=True)
            return subprocess.Popen([sys.executable, __file__, str(folder), str(v), str(k), str(bs)], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(v)))
        for k in range(5):
            jobs = {v: launch(v, k, limit) for v in (0, 1) if f'{name}_{v}_{k}' not in log['done']}
            for v, job in jobs.items():
                key = f'{name}_{v}_{k}'
                if job.wait() != 0 and launch(v, k, limit // 2).wait() != 0:
                    log['failed'].append([key, 'worker'])
                    checkpoint()
                    continue
                for e in range(1, 4):
                    fn = f'v{v}_f{k}_e{e}.npz'
                    files[name + '/' + fn] = (folder / fn).read_bytes()
                log['done'].append(key)
                checkpoint()
            if len(log['failed']) >= 2 and all(([f'{name}_{v}_{k}', 'worker'] in log['failed'] for v in (0, 1))):
                break
    print('Completed', len(log['done']), '/ 10; errors:', log['failed'], flush=True)
    if not files:
        raise RuntimeError('No predictions, check the training log')
if __name__ == '__main__':
    if len(sys.argv) > 1:
        run(Path(sys.argv[1]), *map(int, sys.argv[2:]))
    else:
        main()
