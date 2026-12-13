"""Optional CPU training and GPU input generation. Run with python -m training.train_cpu."""
from src.preprocessing import prepare, price_forms, context, VERTICALS
from src.extractor import rich, mill, thou, marker
import os, random, re, json, time, math, hashlib, gzip
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
from math import exp, sqrt
SEED = 42
random.seed(SEED)
FULL_SEARCH = False
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
ALL, folds0, sub0, vert0, truth0, raw_spans, owners, labels = prepare('data')
N = int(sum(folds0 >= 0))
clean = ALL[:N]
val = ALL[N:N + sum(folds0 == -1)]
test = ALL[len(clean) + len(val):]
V = list(VERTICALS)
F = folds0[:N].tolist()
OUT = Path('runs/price_v3')
OUT.mkdir(exist_ok=True, parents=True)

def buyer_key(r):
    return tuple((' '.join(t.casefold().split()) for t in r['b']))
digits = re.compile('\\d+')
number = '(?:\\d{1,3}(?:[ \\xa0\\u202f.,]\\d{3})+|\\d+)(?:[.,]\\d+)?'
unit = '(?:миллион(?:а|ов)?|млн|мил|мл|лям(?:а|ов)?|тыс(?:яч(?:и|у|а)?)?|т|[кk])'
rub = '(?:руб(?:лей|ля|ль)?|р|₽)'
money = re.compile(number + f'(?:[ \\xa0\\u202f]*(?:{unit}(?:\\.?[ \\xa0\\u202f]*{rub})?|{rub})(?!\\w))?', re.I)

def spans(r, rx=money):
    return [(i, m.start(), m.end(), m.group()) for i, x in enumerate(r['m']) if not x['side'] for m in rx.finditer(x['text'])]

def strings(r, rx=money):
    return [z[3] for z in spans(r, rx)]
marker = re.compile('<[A-Z_]+(?:-#\\d+)?>')

def valid_spans(r, rx=money):
    result = []
    for i, x in enumerate(r['m']):
        if x['side']:
            continue
        masks = [m.span() for m in marker.finditer(x['text'])]
        for m in rx.finditer(x['text']):
            if not any((a < m.end() and b > m.start() for a, b in masks)):
                result.append((i, m.start(), m.end(), m.group()))
    return result
from math import exp, sqrt

def features(r, extract=spans):
    candidates = extract(r)
    for j, (i, a, b, s) in enumerate(candidates):
        text = r['m'][i]['text']
        n = ''.join(re.findall('\\d', s))
        shape = re.sub('\\d+', 'N', s.casefold())
        f = ['bias', r['vertical'], 'len' + str(min(len(n), 8)), 'shape' + shape, 'zero' + str(min(len(n) - len(n.rstrip('0')), 4)), 'first' + str(j == 0), 'last' + str(j == len(candidates) - 1), 'solo' + str(len(candidates) == 1), 'start' + str(not text[:a].strip()), 'end' + str(not text[b:].strip(' .?!')), 'left' + text[max(0, a - 1):a], 'right' + text[b:b + 1], 'turn' + str(min(i, 5))]
        for d, context in [('L', text[:a]), ('R', text[b:]), ('prev', r['m'][i - 1]['text'] if i else ''), ('next', r['m'][i + 1]['text'] if i + 1 < len(r['m']) else '')]:
            w = re.findall('[а-яёa-z]+|#|[?!%₽]', re.sub('\\d+', '#', context.casefold()))
            if d in ('L', 'prev'):
                w.reverse()
            if w:
                f.append(d + '1=' + w[0])
            f.extend((d + '=' + x[:6] for x in w[:8]))
            if d in ('L', 'R'):
                f.extend(('near=' + x[:5] for x in w[:6]))
        yield (s, tuple(dict.fromkeys(f)))

def splits():
    for k in range(5):
        yield ([j for j, f in enumerate(F) if f != k], [j for j, f in enumerate(F) if f == k])
    yield (list(range(N)), list(range(N, len(ALL))))

def cache_name(name):
    return OUT / (name + '.json')

def choose(s):
    if not s:
        return (0.0, 'NONE')
    return max(s, key=lambda p: p[0])

def save_top(name, top, started):
    assert len(top) == len(ALL) and all((t is not None for t in top))
    obj = dict(seconds=round(time.perf_counter() - started, 2), top=top)
    cache_name(name).write_text(json.dumps(obj, ensure_ascii=False), encoding='utf8')
    print(name, obj['seconds'], 'с', flush=True)

def norm(t):
    t = re.sub('-#\\d+>', '>', t.casefold()).replace('ё', 'е')
    return ' '.join(t.split())

def magnitude(s):
    t = norm(s)
    match = re.match('[\\d., :]+', t)
    if not match:
        return (0.0, 0)
    v = match[0].strip().replace(' ', '').replace(':', '').replace(',', '.')
    rest = t[match.end():]
    scale = 6 if re.match(mill, rest) else 3 if re.match(thou, rest) else 0
    if v.count('.') > 1 or (not scale and re.search('\\.\\d{3}$', v)):
        v = v.replace('.', '')
    try:
        value = float(v) * 10 ** scale
    except ValueError:
        return (0.0, scale)
    tail = re.search('\\d+', rest)
    if scale == 6 and tail:
        value += float(tail[0]) * 1000
    return (value, scale)

def rows_for(r):
    cand = rich(r)
    if not cand:
        return
    turns = r['m']
    base = list(features(r, lambda _: cand))
    nums = [magnitude(c[-1]) for c in cand]
    values = [v for v, _ in nums]
    buyer = [i for i, x in enumerate(turns) if not x['side']]
    for j, (i, a, b, s) in enumerate(cand):
        txt = turns[i]['text']
        L, R = (norm(txt[:a]), norm(txt[b:]))
        prev = norm(turns[i - 1]['text']) if i else ''
        nxt = norm(turns[i + 1]['text']) if i + 1 < len(turns) else ''
        before = L[-58:]
        after = R[:58]
        value, scale = nums[j]
        digits_only = re.sub('\\D', '', s)
        short = before[-28:] + ' @ ' + after[:28]
        d = dict(vertical=r['vertical'], digits=min(10, len(digits_only)), logval=math.log10(value + 1), zeros=len(digits_only) - len(digits_only.rstrip('0')), scale=scale, currency=int(bool(re.search('₽|р\\b|руб|\\$|€', s, re.I))), fmt=re.sub('\\d+', 'N', norm(s)) if digits_only else 'word', highest=int(value == max(values)), lowest=int(value == min(values)), last=int(j + 1 == len(cand)), first=int(j == 0), n_cand=len(cand), fraction=j / max(1, len(cand) - 1), relmax=value / max(1, max(values)), up=int(j > 0 and value > values[j - 1]), repeated=sum((s == c[-1] for c in cand)), turn=i, n_msg=len(turns), n_buyer=len(buyer), lastbuyer=int(i == buyer[-1]), n_same=sum((c[0] == i for c in cand)), seller_before=int(i > 0 and turns[i - 1]['side']), seller_after=int(i + 1 < len(turns) and turns[i + 1]['side']), short_msg=int(len(L) + len(R) < 5), msglen=len(txt), leftlen=len(L), rightlen=len(R), starts=int(not L), ends=int(not R.strip(' .!?')), question=int('?' in R), standalone=int(not L and (not R.strip(' .?!'))), before=L[-1:], after=R[:1], near_l=' '.join(L.split()[-1:])[:6], near_r=' '.join(R.split()[:1])[:6], hasmedia=int(any((re.search('<(?:IMAGE|VIDEO|VOICE)>', x['text']) for x in turns))))
        flags = {'offer': (short, 'заб[еи]|возьм|куп[ил]|предлож|предлаг|готов|отда|отдад|уступите|рассмотр|взял|забрал|бюджет|соглас|устроит|можете|можно'), 'cap': (short, 'макс|край|потолок|больше нет|только|располага|на руках|могу|дороже|дорого'), 'za': (before, '(?:^|\\s)(за|до|по|в|на)\\s*$'), 'unit': (after, '^\\s*([%:/]|км|мм|см|кг|шт|дн|час|лет|год|метр|м2|мин|этаж|кв|раз|руб за)'), 'negative': (short, 'достав|скид|доплат|обмен|сбро[сш]|торг на|рассроч|залог|аванс|комисс|скин|предопл'), 'price': (short, 'цен|торг|стоим|стоит|сколько|почем|руб|тыс|налич|миллион'), 'range': (before, '(\\d\\s*[-–—]|до)$'), 'decline': (nxt, 'нет|мало|низк|дешев|уступ|не готов|не интерес|отдам|миним|торг|цен'), 'seller_asks': (prev, 'предлаг|за сколько|сколько|бюджет|ваша цен|торг|цену'), 'time': (short, 'завтра|сегодня|вечер|утра|приед|числа|минут|час|врем'), 'neighbor_digit': (prev, '\\d'), 'next_digit': (nxt, '\\d')}
        d.update({k: int(bool(re.search(rx, ctx))) for k, (ctx, rx) in flags.items()})
        context = re.sub('\\d+', ' NUM ', before + ' ЦЕНАХ ' + after)
        prev_role = 'продавец' if d['seller_before'] else 'покупатель'
        next_role = 'продавец' if d['seller_after'] else 'покупатель'
        dialog = f'{prev_role} {prev[-60:]} покупатель {before} [MASK] {after} {next_role} {nxt[:60]}'
        yield (s, base[j][1], d, context, dialog)

def objects():
    candidates = []
    owner = []
    word_text = []
    bert_text = []
    extra = []
    baseline = []
    for i, r in enumerate(ALL):
        for s, f, d, context, dialog in rows_for(r):
            candidates.append(s)
            owner.append(i)
            word_text.append(context)
            bert_text.append(dialog)
            extra.append(d)
            baseline.append(f)
    return (candidates, owner, word_text, bert_text, extra, baseline)
candidates, owner, word_text, bert_text, extra, baseline = objects()
print(len(candidates), 'кандидатов')
import numpy as np
from threadpoolctl import threadpool_limits
from scipy import sparse
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.linear_model import LogisticRegression
from catboost import CatBoostClassifier
import pandas as pd
owner = np.asarray(owner, dtype=int)
target = np.asarray([int(ALL[i].get('target') == s) for i, s in zip(owner, candidates)], np.int32)

def matrices():
    for k, (train_i, eval_i) in enumerate(splits()):
        a = np.flatnonzero(np.isin(owner, train_i))
        b = np.flatnonzero(np.isin(owner, eval_i))
        assert not np.intersect1d(owner[a], owner[b]).size and owner[a].max() < N
        yield (k, a, b)

def store_scores(name, prob, started):
    assert np.isfinite(prob).all() and (prob >= 0).all() and (prob <= 1).all()
    top = [None] * len(ALL)
    for i, p, s in zip(owner, prob, candidates):
        if top[i] is None or top[i][0] < p:
            top[i] = (float(p), s)
    np.save(OUT / (name + '.npy'), prob)
    save_top(name, [t or (0.0, 'NONE') for t in top], started)

def blank():
    return np.full(len(owner), np.nan)

def verify_context():
    checks = []
    for r in ALL:
        spans0 = rich(r)
        if not spans0:
            continue
        mentions = []
        for i, x in enumerate(r['m']):
            if x['side']:
                for m in money.finditer(marker.sub('', x['text'])):
                    v = magnitude(m[0])[0]
                    if v > 0:
                        mentions.append((i, v))
        amounts = [magnitude(c[3])[0] for c in spans0]

        def close(a, b):
            return min((abs(math.log(a / b, 10) - e) for e in (-6, -3, 0, 3, 6)), default=1.0) if a * b > 0 else 1.0
        for j, (i, a, b, s) in enumerate(spans0):
            t = r['m'][i]['text'].casefold()
            x = amounts[j]
            past = [v for h, v in mentions if h < i]
            same = any((close(x, v) < 1e-06 for v in past))
            prev = bool(past) and close(x, past[-1]) < 1e-06
            future = any((close(x, v) < 1e-06 for h, v in mentions if h > i))
            eq = any((close(x, v) < 1e-06 and u != j for u, v in enumerate(amounts)))
            older = any((close(x, v) < 1e-06 for v in amounts[:j]))
            left = t[:a][-55:]
            right = t[b:][:45]
            question = '?' in right
            at_end = len(right.strip(' .!?')) == 0
            near = left + ' @ ' + right
            rejected = bool(re.search('дорого|не за|не куп|не отдам|не потян|не буду|не готов|не могу|не подходит|уже куп|обошл|наш[её]л|видел|бра[лв]|предлагают|покупал|в магазине|стои[тл]|продают', near))
            confirm = bool(re.search('это|понял|верно|правильн|сколько|так и|цена|за все|за всё|входит|действительно', near))
            willing = bool(re.search('бюджет|заб[еи]|согла|готов|куплю|беру|возьм|максимум|потолок|на руках|рассмотр|предлож|отда[дт]|уступ|если за|хватит|потяну|отдам|вариант|край|выкуп|запла|могу|приеду|за налич', near))
            decline = bool(re.search('не интерес|мало|отка[зж]|не готов|очень низ|смешно|не отдам|не продам|не устраив|добав|дешево|дёшево|миним|низк|никак|предложение|спасибо за|нет|торг', r['m'][i + 1]['text'].casefold())) if i + 1 < len(r['m']) and r['m'][i + 1]['side'] else False
            checks.append([same, prev, future, eq, older, same and question, prev and question and (not willing), prev and confirm, rejected, confirm, willing, decline, at_end, question, len(t) < 10, any((x < v < x * 1.35 for v in amounts)), any((x * 0.7 < v < x for v in amounts))])
    return np.array(checks, np.float32)

def make_gpu_data():
    checks = verify_context()
    keys = [key for key in extra[0] if all((isinstance(d[key], (float, int, bool, np.number)) for d in extra))]
    meta = [[int(k), r['vertical']] for k, r in zip(folds0, ALL)]
    forms = price_forms(ALL, raw_spans, folds0, truth0)
    short = []
    long = []
    for j, (i, left, s, right) in enumerate(context(ALL, raw_spans)):
        y = int(target[j]) if i < N else -1
        assert owners[j] == i and candidates[j] == s
        text = bert_text[j].replace('[MASK]', '[MASK] ' + s)
        short.append([i, text, str(forms[j]), y])
        features = [round(float(extra[j][k]), 5) for k in keys] + checks[j].astype(int).tolist()
        long.append([i, left, s, right, features, y])
    for name, records in [('offers', short), ('avito004', long)]:
        with gzip.open('runs/' + name + '.json.gz', 'wt', encoding='utf8') as fp:
            json.dump([meta, records], fp, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    print('GPU inputs saved in runs/')
make_gpu_data()
import sys
if '--prepare-only' in sys.argv:
    sys.exit(0)

def vectorize(idx):
    training = [word_text[i] for i in idx]
    mats = []
    for args in [dict(analyzer='word', ngram_range=(1, 3), token_pattern='(?u)\\b\\w+\\b|[?!%₽]'), dict(analyzer='char_wb', ngram_range=(3, 5))]:
        tf = TfidfVectorizer(**args, sublinear_tf=True, min_df=4, max_features=45000, dtype=np.float32)
        tf.fit(training)
        mats.append(tf.transform(word_text))
    counts = Counter((t for j in idx for t in baseline[j]))
    dv = DictVectorizer(dtype=np.float32)

    def base_features(j):
        return {t: 1 for t in baseline[j] if counts[t] >= 4}
    dv.fit((base_features(j) for j in idx))
    mats.append(dv.transform((base_features(j) for j in range(len(owner)))) * 0.32)
    X = sparse.hstack(mats, format='csr')
    vect = DictVectorizer(dtype=np.float32)
    vect.fit((extra[i] for i in idx))
    Z = vect.transform(extra)
    scaler = StandardScaler(with_mean=False).fit(Z[idx])
    Z = scaler.transform(Z)
    np.clip(Z.data, 0, 4, out=Z.data)
    return (X, sparse.hstack([X, Z * 0.12], format='csr'))

def linear_fit(X, a, b):
    lr = LogisticRegression(C=4.0, solver='liblinear', max_iter=150, random_state=SEED, tol=0.0001)
    lr.fit(X[a], target[a])
    return lr.predict_proba(X[b])[:, 1]

def listwise(X, a, b):
    ids = owner[a]
    y = target[a].astype(float)
    y /= np.maximum(1, np.bincount(ids, weights=y)[ids])
    A = X[a].astype(np.float64)

    def loss(w):
        logits = A @ w
        z = np.exp(np.clip(logits, -80, 80))
        denom = 1 + np.bincount(ids, weights=z)
        prob = z / denom[ids]
        cost = np.log(denom).sum() - logits @ y + 0.125 * (w @ w)
        return (cost, A.T @ (prob - y) + 0.25 * w)
    opt = minimize(loss, np.zeros(X.shape[1]), method='L-BFGS-B', jac=True, options={'maxiter': 500, 'ftol': 1e-07, 'maxcor': 6})
    print('L-BFGS', opt.nit, opt.success, opt.message, flush=True)
    ids = owner[b]
    z = np.exp(np.clip(X[b] @ opt.x, -80, 80))
    return z / (1 + np.bincount(ids, weights=z)[ids])

def text_cv():
    start = time.perf_counter()
    res = {k: blank() for k in ('EXP-006', 'EXP-007', 'EXP-010')}
    with threadpool_limits(limits=1):
        for k, a, b in matrices():
            X, H = vectorize(a)
            print(k, X.shape, H.shape, 'готовы', round(time.perf_counter() - start), flush=True)
            res['EXP-006'][b] = linear_fit(X, a, b)
            res['EXP-007'][b] = linear_fit(H, a, b)
            res['EXP-010'][b] = listwise(H, a, b)
            print('Обработан фолд', k, round(time.perf_counter() - start), flush=True)
            del X, H
    for name, p in res.items():
        store_scores(name, p, start)
text_cv()

def boosted():
    started = time.perf_counter()
    df = pd.DataFrame(extra)
    cats = list(df.select_dtypes(exclude=['number']).columns)
    scores = blank()
    for k, a, b in matrices():
        model = CatBoostClassifier(iterations=370, depth=6, learning_rate=0.095, l2_leaf_reg=3.0, loss_function='Logloss', random_seed=SEED, verbose=False, allow_writing_files=False, thread_count=4)
        model.fit(df.iloc[a], target[a], cat_features=cats)
        scores[b] = model.predict_proba(df.iloc[b], thread_count=4)[:, 1]
        print('CatBoost', k, flush=True)
    store_scores('EXP-009', scores, started)
boosted()
import numpy as np
MODEL_ID = 'cointegrated/rubert-tiny2'
REV = 'e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae'

def encode(texts):
    import torch
    from transformers import AutoTokenizer, AutoModel
    torch.manual_seed(SEED)
    torch.set_num_threads(5)
    local = Path('runs/rubert-tiny2')
    source = str(local) if (local / 'revision.txt').exists() and (local / 'revision.txt').read_text().strip() == REV else MODEL_ID
    tok = AutoTokenizer.from_pretrained(source, revision=REV)
    net = AutoModel.from_pretrained(source, revision=REV, use_safetensors=True).eval()
    device = 'cpu'
    net.to(device)
    ids = tok(texts, add_special_tokens=False, return_attention_mask=False, return_token_type_ids=False, verbose=False)['input_ids']
    pieces = []
    for seq in ids:
        at = seq.index(tok.mask_token_id)
        part = seq[max(0, at - 31):at + 31]
        pieces.append([tok.cls_token_id] + part + [tok.sep_token_id])
    order = sorted(range(len(pieces)), key=lambda i: len(pieces[i]))
    vec = np.empty((len(texts), net.config.hidden_size * 2), np.float32)
    print(device, len(texts), 'окон', flush=True)
    with torch.inference_mode():
        for start in range(0, len(order), 96):
            idx = order[start:start + 96]
            batch = tok.pad({'input_ids': [pieces[i] for i in idx]}, padding=True, return_tensors='pt').to(device)
            states = net(**batch).last_hidden_state
            mask = (batch.input_ids == tok.mask_token_id).long().argmax(1)
            spot = states[torch.arange(len(idx), device=device), mask]
            vec[idx] = torch.cat([spot, states[:, 0]], 1).cpu().numpy()
            if start % 4800 == 0:
                print(start, '/', len(order), flush=True)
    assert np.isfinite(vec).all()
    return vec
started_enc = time.perf_counter()
embeddings = encode(bert_text)
np.save(OUT / 'vectors.npy', embeddings)
print('Время кодирования', time.perf_counter() - started_enc)

def readout(embeddings):
    import torch
    from torch import nn
    torch.set_num_threads(3)
    probs = blank()
    for k, a, b in matrices():
        torch.manual_seed(SEED)
        numeric = np.asarray([[float(d[key]) for key in d if not isinstance(d[key], str)] + [float(d['vertical'] == v) for v in V] for d in extra], dtype=np.float32)
        X = np.hstack([embeddings, numeric])
        X = StandardScaler().fit(X[a]).transform(X).clip(-5, 5)
        X[:, -numeric.shape[1]:] *= 2.5
        X = torch.from_numpy(X)
        y = torch.as_tensor(target, dtype=torch.float32)
        net = nn.Sequential(nn.Linear(X.shape[1], 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
        criterion = nn.BCEWithLogitsLoss()
        averages = []
        at = torch.as_tensor(a)
        bt = torch.as_tensor(b)
        for epoch in range(12):
            net.train()
            for idx in at[torch.randperm(len(a))].split(256):
                opt.zero_grad()
                loss = criterion(net(X[idx]).flatten(), y[idx])
                loss.backward()
                opt.step()
            if epoch >= 8:
                net.eval()
                with torch.no_grad():
                    averages.append(net(X[bt]).flatten().sigmoid().numpy())
        probs[b] = np.mean(averages, axis=0)
        print('RuBERT + MLP', k, flush=True)
    store_scores('EXP-011', probs, started_enc)
readout(embeddings)

def blend():
    start = time.perf_counter()
    ids = ['EXP-007', 'EXP-009', 'EXP-010', 'EXP-011']
    parts = [np.load(OUT / (key + '.npy')) for key in ids]
    store_scores('EXP-012', np.mean(parts, axis=0), start)
blend()
import numpy as np, time, json
from pathlib import Path
from scipy.special import expit, logit
from sklearn.metrics import log_loss
R = Path('runs/cpu2')
R.mkdir(parents=True, exist_ok=True)
pt = np.asarray(candidates)
seg = np.asarray(owner)
starts = np.r_[0, np.flatnonzero(seg[1:] != seg[:-1]) + 1]
has = seg[starts]
end = N + len(val)
verticals = np.array([V.index(r['vertical']) for r in ALL])
folds = np.array(F + [-1] * (len(ALL) - N))
truth = np.array([r.get('target', '') for r in ALL])
yn = truth != 'NONE'
cf = folds[seg]
old = np.column_stack([np.load(OUT / f'EXP-{k:03}.npy') for k in [7, 9, 10, 11]])
ref = old.mean(axis=1)
assert np.allclose(ref, np.load(OUT / 'EXP-012.npy'))

def bestids(p):
    mx = np.maximum.reduceat(p, starts)
    ids = np.minimum.reduceat(np.where(p == mx[np.searchsorted(has, seg)], np.arange(len(seg)), len(seg)), starts)
    return ids

def decide(p):
    idx = bestids(p)
    raw = np.full(len(ALL), -1000000000.0)
    text = np.full(len(ALL), 'NONE', dtype=pt.dtype)
    raw[has] = p[idx]
    text[has] = pt[idx]
    return (raw, text)

def counts(rows, pred):
    v = verticals[rows]
    P = np.bincount(v, weights=pred[rows] != 'NONE', minlength=4)
    T = np.bincount(v, weights=yn[rows], minlength=4)
    C = np.bincount(v, weights=(pred[rows] == truth[rows]) & yn[rows], minlength=4)
    return np.array([P, T, C], int)

def fscore(cnt):
    p, t, c = cnt
    return 2 * c / np.maximum(1, p + t)

def metric(rows, pred):
    return float(fscore(counts(rows, pred)).mean())
dev = np.arange(N)
hold = np.arange(N, end)
grid2 = np.arange(15, 76, 2) / 100

def tune(p, ix=dev, grid=grid2, per=False):
    raw, text = decide(p)
    vv = verticals[ix]
    hits = (text[ix] == truth[ix]) & yn[ix]
    scores = []
    for v in range(4):
        m = vv == v
        sel = raw[ix][m, None] >= grid
        scores.append(2 * (hits[m, None] & sel).sum(0) / np.maximum(1, sel.sum(0) + yn[ix][m].sum()))
    scores = np.array(scores)
    t = grid[scores.argmax(1)] if per else np.repeat(grid[scores.mean(0).argmax()], 4)
    y = np.where(raw >= t[verticals], text, 'NONE')
    return (metric(ix, y), t, y)

def show(name, p, per=False, save=True):
    score, thr, y = tune(p, per=per)
    print(name, round(score, 6), thr, round(metric(hold, y), 6), fscore(counts(hold, y)).round(4), flush=True)
    if save:
        np.save(R / (name + '.npy'), p)
    return score
show('baseline', ref)

def loadp(name):
    return np.load(R / (name + '.npy'))
import hashlib, re
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_approximation import Nystroem
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from catboost import CatBoostClassifier
from threadpoolctl import threadpool_limits

def verify_context():
    checks = []
    for r in ALL:
        spans0 = rich(r)
        if not spans0:
            continue
        mentions = []
        for i, x in enumerate(r['m']):
            if x['side']:
                for m in money.finditer(marker.sub('', x['text'])):
                    v = magnitude(m[0])[0]
                    if v > 0:
                        mentions.append((i, v))
        amounts = [magnitude(c[3])[0] for c in spans0]

        def close(a, b):
            return min((abs(math.log(a / b, 10) - e) for e in (-6, -3, 0, 3, 6)), default=1.0) if a * b > 0 else 1.0
        for j, (i, a, b, s) in enumerate(spans0):
            t = r['m'][i]['text'].casefold()
            x = amounts[j]
            past = [v for h, v in mentions if h < i]
            same = any((close(x, v) < 1e-06 for v in past))
            prev = bool(past) and close(x, past[-1]) < 1e-06
            future = any((close(x, v) < 1e-06 for h, v in mentions if h > i))
            eq = any((close(x, v) < 1e-06 and u != j for u, v in enumerate(amounts)))
            older = any((close(x, v) < 1e-06 for v in amounts[:j]))
            left = t[:a][-55:]
            right = t[b:][:45]
            question = '?' in right
            at_end = len(right.strip(' .!?')) == 0
            near = left + ' @ ' + right
            rejected = bool(re.search('дорого|не за|не куп|не отдам|не потян|не буду|не готов|не могу|не подходит|уже куп|обошл|наш[её]л|видел|бра[лв]|предлагают|покупал|в магазине|стои[тл]|продают', near))
            confirm = bool(re.search('это|понял|верно|правильн|сколько|так и|цена|за все|за всё|входит|действительно', near))
            willing = bool(re.search('бюджет|заб[еи]|согла|готов|куплю|беру|возьм|максимум|потолок|на руках|рассмотр|предлож|отда[дт]|уступ|если за|хватит|потяну|отдам|вариант|край|выкуп|запла|могу|приеду|за налич', near))
            decline = bool(re.search('не интерес|мало|отка[зж]|не готов|очень низ|смешно|не отдам|не продам|не устраив|добав|дешево|дёшево|миним|низк|никак|предложение|спасибо за|нет|торг', r['m'][i + 1]['text'].casefold())) if i + 1 < len(r['m']) and r['m'][i + 1]['side'] else False
            checks.append([same, prev, future, eq, older, same and question, prev and question and (not willing), prev and confirm, rejected, confirm, willing, decline, at_end, question, len(t) < 10, any((x < v < x * 1.35 for v in amounts)), any((x * 0.7 < v < x for v in amounts))])
    return np.array(checks, np.float32)

def validation_pairs():
    sub = np.array([int(hashlib.sha256(json.dumps(buyer_key(r), ensure_ascii=False).encode()).hexdigest(), 16) % 3 for r in ALL])[seg]
    for k in range(5):
        for j in range(3):
            yield (np.flatnonzero((cf == k) & (sub != j)), np.flatnonzero((cf == k) & (sub == j)))
    yield (np.flatnonzero(cf >= 0), np.flatnonzero(cf < 0))

def evidence(P, checks):

    def group_max(x):
        return np.maximum.reduceat(x, starts)[np.searchsorted(has, seg)]
    m = P.mean(1)
    top = group_max(m)
    other = group_max(np.where(m == top, 0, m))
    diff = m - np.where(top == m, other, top)
    votes = np.column_stack([p == group_max(p) for p in P.T]).mean(1)
    cols = np.column_stack([P, logit(P.clip(0.005, 0.995)), m, P.std(1), diff, votes, np.log1p(np.bincount(seg)[seg]), np.eye(4)[verticals[seg]], checks])
    return np.column_stack([cols, checks * logit(m.clip(0.01, 0.99))[:, None] * 0.3])

def verify_scores(P, checks, modes):
    X = evidence(P, checks)
    probs = {k: np.zeros(len(seg)) for k in modes}
    with threadpool_limits(limits=1):
        for a, b in validation_pairs():
            scaler = StandardScaler().fit(X[a])
            A = scaler.transform(X[a]).clip(-4, 4)
            B = scaler.transform(X[b]).clip(-4, 4)
            for name in modes:
                if name.startswith('lr'):
                    clf = LogisticRegression(C=float(name[2:]), solver='lbfgs', max_iter=200)
                elif name == 'rbf':
                    clf = make_pipeline(Nystroem(kernel='rbf', n_components=300, gamma=0.008, random_state=42), LinearSVC(C=1.0, max_iter=1200, random_state=42))
                else:
                    clf = CatBoostClassifier(iterations=100, depth=4, learning_rate=0.087, l2_leaf_reg=6, random_seed=42, verbose=False, allow_writing_files=False, thread_count=3)
                clf.fit(A, target[a])
                probs[name][b] = expit(clf.decision_function(B) * 3.5) if name == 'rbf' else clf.predict_proba(B)[:, 1]
    return probs
checks = verify_context()
assert len(checks) == len(seg)
np.save(R / 'checks.npy', checks)
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from scipy import sparse
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from collections import Counter
import re

def sparse_views():
    a, b = ([], [])
    for w, t in zip(word_text, bert_text):
        left, right = w.split('ЦЕНАХ', 1)
        ctx = re.sub('\\d+', ' N ', t)
        a.append(left[-36:].strip() + '@' + right[:36].strip())
        b.append(ctx)
    return (a, b)

def textmat(a, views):
    mats = []
    for texts, params, scale in [(views[0], dict(analyzer='char', ngram_range=(2, 5), max_features=38000), 1.25), (views[1], dict(analyzer='word', ngram_range=(1, 2), token_pattern='(?u)\\b\\w+\\b|[?!%₽]', max_features=30000), 1.0), (views[1], dict(analyzer='char_wb', ngram_range=(3, 4), max_features=24000), 1.2)]:
        vec = TfidfVectorizer(**params, sublinear_tf=True, min_df=5, dtype=np.float32)
        vec.fit([texts[i] for i in a])
        mats.append(vec.transform(texts) * scale)
    counts = Counter((t for j in a for t in baseline[j]))
    dv = DictVectorizer(dtype=np.float32)

    def ind(j):
        return {t: 1 for t in baseline[j] if counts[t] >= 4}
    dv.fit((ind(j) for j in a))
    mats.append(dv.transform((ind(j) for j in range(len(seg)))) * 0.32)
    vect = DictVectorizer(dtype=np.float32)
    vect.fit((extra[i] for i in a))
    Z = vect.transform(extra)
    Z = StandardScaler(with_mean=False).fit(Z[a]).transform(Z)
    np.clip(Z.data, 0, 4, out=Z.data)
    return sparse.hstack(mats + [Z * 0.12], format='csr')

def sparse_run():
    t0 = time.perf_counter()
    views = sparse_views()
    pred = {s: np.zeros(len(seg)) for s in ['svm01', 'svm05', 'svm2', 'lr_ctx', 'rank_ctx']}
    with threadpool_limits(limits=1):
        for k in range(6):
            a = np.flatnonzero((cf >= 0) & (cf != k))
            b = np.flatnonzero(cf == (k if k < 5 else -1))
            H = textmat(a, views)
            print('matrix', k, H.shape, round(time.perf_counter() - t0), flush=True)
            for name, c in zip(['svm01', 'svm05', 'svm2'], [0.1, 0.5, 2.0]):
                clf = LinearSVC(C=c, tol=0.001, dual=True, max_iter=400, random_state=SEED)
                clf.fit(H[a], target[a])
                pred[name][b] = expit(clf.decision_function(H[b]) * 3.5)
            lr = LogisticRegression(C=2, solver='liblinear', tol=0.0005, random_state=42, max_iter=180)
            lr.fit(H[a], target[a])
            pred['lr_ctx'][b] = lr.predict_proba(H[b])[:, 1]
            pred['rank_ctx'][b] = listwise(H, a, b)
            print('fold', k, round(time.perf_counter() - t0), flush=True)
            del H
    for name, p in pred.items():
        show(name, p)
sparse_run()
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
torch.set_num_threads(2)

def train_heads():
    fixed = np.load(OUT / 'vectors.npy')
    num = np.array([[float(x) for x in d.values() if not isinstance(x, str)] + [float(d['vertical'] == v) for v in V] for d in extra], np.float32)
    xx = np.hstack([fixed, num])
    lens = np.diff(np.r_[starts, len(seg)])
    loc = np.repeat(starts, lens)
    positions = seg * 0 + np.arange(len(seg)) - loc
    Z = np.zeros((len(has), max(lens)), np.int64) - 1
    Z[np.searchsorted(has, seg), positions] = np.arange(len(seg))
    cfgs = [('bce_cos', 160, 128, 0.002, 0.25, 'xavier', 'bce', 'cos'), ('group_cos', 192, 192, 0.003, 0.35, 'kaiming', 'group', 'cos'), ('group_cycle', 128, 128, 0.003, 0.25, 'xavier', 'mixed', 'cycle'), ('group_step', 192, 256, 0.002, 0.4, 'kaiming', 'mixed', 'step')]
    if not FULL_SEARCH:
        cfgs = cfgs[-1:]
    t0 = time.perf_counter()
    for name, h, bs, lr, drop, init, loss, sched in cfgs:
        store = np.zeros((4, len(seg)))
        for k in range(6):
            torch.manual_seed(SEED)
            a = (cf >= 0) & (cf != k)
            b = np.where(cf == (k if k < 5 else -1))[0]
            x = StandardScaler().fit(xx[a]).transform(xx).clip(-5, 5)
            x[:, -num.shape[1]:] *= 2.5
            X = torch.as_tensor(x)
            labels = torch.as_tensor(target, dtype=torch.float32)
            net = nn.Sequential(nn.Linear(X.shape[1], h), nn.ReLU(), nn.Dropout(drop), nn.Linear(h, 1))
            (nn.init.xavier_uniform_ if init == 'xavier' else nn.init.kaiming_uniform_)(net[0].weight)
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.015)
            groups = torch.as_tensor(Z[a[starts]])
            if sched == 'cycle':
                schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=15, steps_per_epoch=math.ceil(len(groups) / bs), pct_start=0.15)
            elif sched == 'step':
                schedule = torch.optim.lr_scheduler.StepLR(opt, step_size=6, gamma=0.45)
            else:
                schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: min(1.0, (e + 1) / 2) * (0.12 + 0.88 * 0.5 * (1 + math.cos(math.pi * max(0, e - 1) / 14))))
            for epoch in range(15):
                net.train()
                for g in groups[torch.randperm(len(groups))].split(bs):
                    mask = g >= 0
                    ids = g[mask]
                    opt.zero_grad(set_to_none=True)
                    logit = net(X[ids]).flatten()
                    gold = labels[ids]
                    binary = nn.functional.binary_cross_entropy_with_logits(logit, gold)
                    full = torch.zeros(g.shape)
                    full[mask] = torch.exp(logit.clamp(-30, 30))
                    weights = torch.zeros(g.shape)
                    weights[mask] = gold
                    weights /= weights.sum(1, keepdim=True).clamp(min=1)
                    ranking = (torch.log1p(full.sum(1)).sum() - (weights[mask] * logit).sum()) / len(g)
                    cost = {'bce': binary, 'group': ranking, 'mixed': ranking + 0.65 * binary}[loss]
                    cost.backward()
                    opt.step()
                    if sched == 'cycle':
                        schedule.step()
                if sched != 'cycle':
                    schedule.step()
                if epoch in [4, 7, 10, 14]:
                    net.eval()
                    with torch.no_grad():
                        s = net(X[b]).flatten().numpy()
                    z = np.exp(np.clip(s, -30, 30))
                    store[[4, 7, 10, 14].index(epoch), b] = expit(s) if loss == 'bce' else z / (1 + np.bincount(seg[b], weights=z)[seg[b]])
        for i, ep in enumerate([5, 8, 11, 15]):
            show(name + str(ep), store[i])
        print(name, round(time.perf_counter() - t0), flush=True)
train_heads()

def logistic_sweep():
    for key in ['svm05']:
        for variant in ['rel']:
            E = np.column_stack([old, loadp('group_step15'), loadp('rank_ctx'), loadp(key)])
            signals = checks
            if variant == 'rel':
                avg = E.mean(1)
                more = np.zeros((len(seg), 9))
                for start, end0 in zip(starts, np.r_[starts[1:], len(seg)]):
                    if end0 == start + 1:
                        continue
                    ii = np.arange(start, end0)
                    value = np.array([extra[j]['logval'] for j in ii])
                    for j, v in zip(ii, value):
                        before = ii < j
                        after = ii > j
                        delta = value - v
                        delta -= 3 * np.round(delta / 3)
                        near = (abs(delta) < 0.16) & (abs(delta) > 0.001)
                        larger = (delta > 0) & near
                        later_repeat = (ii > j) & (abs(delta) < 0.001)
                        similar = (abs(delta) < 0.001) & (ii != j)
                        if v == 0:
                            continue
                        for z, condition in enumerate([later_repeat, similar, before & near, after & near, larger & after, larger & before, after & ~larger & near, before & ~larger & near, (ii != j) & (pt[ii] == pt[j])]):
                            more[j, z] = avg[ii[condition]].max(initial=0.0)
                signals = np.column_stack([checks, more])
            for name, q in verify_scores(E, signals, ['lr0.1']).items():
                show(f'{variant}_{key}_{name}', q)
logistic_sweep()
