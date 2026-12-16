"""Candidate extraction and C3 context from experiment 12."""

import bisect
import hashlib
import json
import math
import re
from collections import defaultdict

import numpy as np
import torch
from gliner.data_processing.collator import DataCollator

NONE = "NONE"
VERTICALS = ("Goods", "Transport", "Realty", "Services")
LABEL = "maximum buyer offer"
OVERLAP_WORDS = 48
TOP_PER_WINDOW = 10
INFER_BATCH = 8

NUM_RE=re.compile(r'^\s*(\d+(?:[ \u00a0\u202f]\d{3})*(?:[.,]\d+)?)\s*(.*?)\s*$',re.I)

UNIT_RE=re.compile(r'^(тыс(?:яч[аи]?)?\.?|[кk]|[тt]\.?|млн\.?|миллион(?:а|ов)?|лям(?:а|ов)?|млрд\.?|миллиард(?:а|ов)?)',re.I)

RUB_RE=re.compile(r'^(?:руб(?:л(?:ей|я|ь))?\.?|[рp]\.?|₽|р\s*\.)$',re.I)



def render(row):
    text = 'Категория: ' + row.vertical + '\n'
    spans = []
    for msg in json.loads(row.payload):
        buyer = msg['side'] is False
        text += 'Покупатель: ' if buyer else 'Продавец: '
        start = len(text)
        text += msg['text']
        end = len(text)
        if buyer and end > start:
            spans.append((start, end))
        text += '\n'
    return (text, spans)


def model_fingerprint(model):
    h = hashlib.sha256()
    for (name, p) in model.state_dict().items():
        h.update(name.encode())
        h.update(str(p.dtype).encode())
        h.update(str(tuple(p.shape)).encode())
        h.update(p.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()[:16]


def owner(info, q):
    ms = info['msgs']
    j = bisect.bisect_right(info['msg_starts'], q['start']) - 1
    assert j >= 0 and (not ms[j]['side']) and (ms[j]['body'] <= q['start'] < q['end'] <= ms[j]['end'])
    assert info['text'][q['start']:q['end']] == q['text']
    return j


def amount(text):
    m = NUM_RE.fullmatch(text)
    if not m:
        return (0.0, False, 0)
    try:
        value = float(re.sub('\\s+', '', m[1]).replace(',', '.'))
    except ValueError:
        return (0.0, False, 0)
    if not math.isfinite(value) or value < 0:
        return (0.0, False, 0)
    tail = m[2].lower()
    unit = UNIT_RE.match(tail)
    scale = 1
    kind = 0
    if unit:
        u = unit[0].lower()
        rest = tail[unit.end():].strip(' .')
        if rest and (not RUB_RE.fullmatch(rest)):
            return (0.0, False, 0)
        scale = 10 ** 9 if u.startswith(('млрд', 'миллиард')) else 10 ** 6 if u.startswith(('млн', 'миллион', 'лям')) else 1000
        kind = 1
    elif tail:
        if not RUB_RE.fullmatch(tail):
            return (0.0, False, 0)
        kind = 1
    val = value * scale
    return (val, True, kind) if math.isfinite(val) else (0.0, False, 0)


def make_features(row, info, qs, stat):
    n = len(qs)
    scores = [q['score'] for q in qs]
    top = sorted(scores, reverse=True) + [0.0, 0.0]
    vals = [amount(q['text']) for q in qs]
    counts = {t: sum((q['text'] == t for q in qs)) for t in {q['text'] for q in qs}}
    glob = [math.log1p(n), math.log1p(len(counts)), math.log1p(len(info['msgs'])), math.log1p(stat.windows), math.log1p(stat.tokens), float(stat.long), top[0], top[1], top[0] - top[1], sum((s >= 0.5 for s in scores)) / max(1, n)] + [float(row.vertical == v) for v in VERTICALS]
    features = []
    for (i, (q, (num, ok, kind))) in enumerate(zip(qs, vals)):
        peers = [v for (v, k, t) in vals if k and t == kind] if ok else []
        mx = max(peers, default=0.0)
        j = owner(info, q)
        m = info['msgs'][j]
        features.append([0.0, q['score'], q['score_sum'] / q['window_count'], sum((s <= q['score'] for s in scores)) / max(1, n), top[0] - q['score'], math.log1p(q['window_count']), math.log1p(counts[q['text']]), math.log1p(len(q['text'])), float(any((c.isdigit() for c in q['text']))), math.log1p(num), float(ok), float(kind), sum((v <= num for v in peers)) / max(1, len(peers)), num / mx if mx > 0 else 0.0, float(bool(peers) and num == mx), i / max(1, n - 1), j / max(1, len(info['msgs']) - 1), math.log1p(j), q['start'] / max(1, len(info['text'])), (q['start'] - m['body']) / max(1, m['end'] - m['body'])] + glob)
    features.append([1.0] + [0.0] * 19 + glob)
    a = np.asarray(features, dtype=np.float32)
    assert a.shape == (n + 1, 34) and np.isfinite(a).all()
    return torch.from_numpy(a)


def grouped_prediction(texts, logits):
    z = torch.as_tensor(logits, dtype=torch.float64)
    assert torch.isfinite(z).all()
    p = torch.softmax(z, 0).numpy()
    totals = defaultdict(float)
    for (text, prob) in zip(texts, p):
        totals[text] += float(prob)
    candidates = {k: v for (k, v) in totals.items() if k != NONE}
    if not candidates:
        return (NONE, -np.inf, NONE)
    best = max(candidates, key=candidates.get)
    raw = max(totals, key=totals.get)
    return (best, float(candidates[best]), raw)


class CandidateBuilder:
    def __init__(self, model, cross_tokenizer, device):
        self.model = model
        self.device = device
        self.processor = model.data_processor
        self.tokenizer = self.processor.transformer_tokenizer
        self.word_limit = int(model.config.max_len)
        self.width = int(model.config.max_width)
        config = getattr(model.config, "encoder_config", None)
        limit = (config.get("max_position_embeddings") if isinstance(config, dict)
                 else getattr(config, "max_position_embeddings", None))
        self.token_limit = min([512] + [
            int(v) for v in (self.tokenizer.model_max_length, limit)
            if v is not None and 0 < int(v) < 1000000
        ])
        self.collator = DataCollator(
            model.config, data_processor=self.processor, prepare_labels=False
        )
        self.cross_tokenizer = cross_tokenizer
        self.marker_ids = cross_tokenizer.convert_tokens_to_ids(["[CAND]", "[/CAND]"])
        self.cross_limit = min(512, int(cross_tokenizer.model_max_length))

    def split_words(self, text):
        return list(self.processor.words_splitter(text))

    def encoded_len(self, words):
        (inputs, _) = self.processor.prepare_inputs([words], [{LABEL: 1}])
        if self.processor.preprocess_text:
            inputs = self.processor.prepare_texts(inputs)
        return len(self.tokenizer(inputs[0], is_split_into_words=True, truncation=False, verbose=False)['input_ids'])

    def make_windows(self, row):
        (text, spans) = render(row)
        all_words = self.split_words(text)
        full_words = [x[0] for x in all_words]
        full_n = self.encoded_len(full_words)
        long = len(all_words) > self.word_limit or full_n > self.token_limit
        result = []
        start = 0
        while start < len(all_words):
            hi = min(len(all_words), start + self.word_limit)
            if self.encoded_len(full_words[start:hi]) > self.token_limit:
                lo = start + 1
                if self.encoded_len(full_words[start:lo]) > self.token_limit:
                    raise ValueError(f'One word exceeds encoder limit: chat {row.chat_id}')
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if self.encoded_len(full_words[start:mid]) <= self.token_limit:
                        lo = mid
                    else:
                        hi = mid - 1
                end = lo
            else:
                end = hi
            if end < len(all_words) and end - start > OVERLAP_WORDS + 24:
                nearby = [j for j in range(end - 24, end + 1) if '\n' in text[all_words[j - 1][2]:all_words[j][1]]]
                if nearby:
                    end = nearby[-1]
            (a, b) = (all_words[start][1], all_words[end - 1][2])
            sub = text[a:b]
            local = self.split_words(sub)
            assert [x[0] for x in local] == full_words[start:end], (row.chat_id, start, end)
            ranges = [(max(x, a) - a, min(y, b) - a) for (x, y) in spans if max(x, a) < min(y, b)]
            if ranges:
                n = self.encoded_len([x[0] for x in local])
                assert n <= self.token_limit and len(local) <= self.word_limit
                result.append(dict(id=row.chat_id, vertical=row.vertical, text=sub, ranges=ranges, base=a, words=local, n_tokens=n, long=long))
            if end == len(all_words):
                break
            next_start = max(start + 1, end - OVERLAP_WORDS)
            for j in range(next_start, max(start + 1, next_start - 16) - 1, -1):
                if j > start and '\n' in text[all_words[j - 1][2]:all_words[j][1]]:
                    next_start = j
                    break
            start = next_start
        return (result, dict(chat_id=row.chat_id, vertical=row.vertical, words=len(all_words), tokens=full_n, long=long, windows=len(result)))

    @torch.inference_mode()
    def extract_pool(self, ws):
        pools = defaultdict(dict)
        self.model.eval()
        for start in range(0, len(ws), INFER_BATCH):
            group = ws[start:start + INFER_BATCH]
            examples = [
                dict(tokenized_text=[word[0] for word in window["words"]], ner=[], label=[LABEL])
                for window in group
            ]
            batch = {
                key: value.to(self.device) if torch.is_tensor(value) else value
                for key, value in self.collator(examples).items()
            }
            assert int(batch['attention_mask'].sum(1).max()) <= self.token_limit
            out = self.model(**batch)
            scores = out.logits.float().sigmoid().cpu().numpy()
            for (i, w) in enumerate(group):
                words = w['words']
                n = len(words)
                d = pools[w['id']]
                owners = [next((j for (j, (a, b)) in enumerate(w['ranges']) if a <= x < y <= b), -1) for (_, x, y) in words]
                valid = []
                for (a, (_, left, _)) in enumerate(words):
                    if owners[a] < 0:
                        continue
                    for b in range(a, min(a + self.width, n)):
                        if owners[b] != owners[a]:
                            break
                        right = words[b][2]
                        st = w['text'][left:right]
                        if st and st != NONE:
                            valid.append((float(scores[i, a, b - a, 0]), a, b, left, right, st))
                selected = sorted(valid, key=lambda q: (-q[0], q[3], q[4]))[:TOP_PER_WINDOW]
                for (score, a, b, left, right, st) in selected:
                    pos = (w['base'] + left, w['base'] + right)
                    q = d.get(pos)
                    if q is None:
                        q = dict(text=st, start=pos[0], end=pos[1], score=-1.0, window_count=0, score_sum=0.0)
                        d[pos] = q
                    q['window_count'] += 1
                    q['score_sum'] += score
                    if score > q['score']:
                        q.update(score=score, wstart=w['base'], wend=w['base'] + len(w['text']))
        return {cid: sorted(d.values(), key=lambda q: (q['start'], q['end'])) for (cid, d) in pools.items()}

    def dialogue_info(self, row):
        (text, ranges) = render(row)
        cursor = len('Категория: ' + row.vertical + '\n')
        msgs = []
        for msg in json.loads(row.payload):
            start = cursor
            prefix = 'Продавец: ' if msg['side'] else 'Покупатель: '
            body = start + len(prefix)
            end = body + len(msg['text'])
            msgs.append(dict(start=start, body=body, end=end, side=msg['side']))
            cursor = end + 1
        assert cursor == len(text)
        words = self.split_words(text)
        return dict(text=text, msgs=msgs, msg_starts=[m['start'] for m in msgs], words=words, starts=[w[1] for w in words], ends=[w[2] for w in words], start_idx={w[1]: i for (i, w) in enumerate(words)}, end_idx={w[2]: i for (i, w) in enumerate(words)})

    def prefix_role(self, info, l, mode):
        if mode == 'C0':
            return ''
        start = info['words'][l][1]
        j = bisect.bisect_right(info['msg_starts'], start) - 1
        if j < 0:
            return ''
        msg = info['msgs'][j]
        if msg['start'] < start < msg['end']:
            return 'Продавец: ' if msg['side'] else 'Покупатель: '
        return ''

    def context_words(self, info, l, r, mode):
        prefix = self.prefix_role(info, l, mode)
        lead = [x[0] for x in self.split_words(prefix)] if prefix else []
        return (lead + [x[0] for x in info['words'][l:r]], len(lead))

    def context_bounds(self, info, q, mode):
        w = info['words']
        a = info['start_idx'][q['start']]
        b = info['end_idx'][q['end']] + 1
        j = owner(info, q)
        ms = info['msgs']
        if mode == 'C0':
            l = info['start_idx'][q['wstart']]
            r = info['end_idx'][q['wend']] + 1
            return (l, r, a - l, b - l - 1)
        if mode == 'C4':
            (lo, hi) = (0, len(w))
        else:
            n = {'C1': 0, 'C2': 1, 'C3': 3}[mode]
            left = ms[max(0, j - n)]['start']
            right = ms[min(len(ms) - 1, j + n)]['end']
            lo = bisect.bisect_left(info['starts'], left)
            hi = bisect.bisect_right(info['ends'], right)
        assert lo <= a < b <= hi

        def fits(l, r):
            (seq, _) = self.context_words(info, l, r, mode)
            return len(seq) <= self.word_limit and self.encoded_len(seq) <= self.token_limit
        if fits(lo, hi):
            (l, r) = (lo, hi)
        else:

            def bounds(k):
                l = max(lo, a - k)
                r = min(hi, b + k)
                if a - l < k:
                    r = min(hi, b + 2 * k - (a - l))
                if r - b < k:
                    l = max(lo, a - 2 * k + (r - b))
                return (l, r)
            (low, high) = (0, min(self.word_limit, max(a - lo, hi - b)))
            assert fits(a, b)
            while low < high:
                mid = (low + high + 1) // 2
                if fits(*bounds(mid)):
                    low = mid
                else:
                    high = mid - 1
            (l, r) = bounds(low)
        assert l <= a < b <= r and b - a <= self.width and fits(l, r)
        (_, prefix_len) = self.context_words(info, l, r, mode)
        return (l, r, a - l + prefix_len, b - l - 1 + prefix_len)

    def encode_cross(self, info, q, bounds, mode):
        (l, r, _, _) = bounds
        words = info['words']
        start = words[l][1]
        end = words[r - 1][2]
        text = info['text']
        (a, b) = (q['start'], q['end'])
        assert start <= a < b <= end
        left = self.prefix_role(info, l, mode) + text[start:a]
        right = text[b:end]
        price = text[a:b]

        def ids(s):
            return self.cross_tokenizer(s, add_special_tokens=False, truncation=False, verbose=False)['input_ids']
        (before, span, after) = (ids(left), ids(price), ids(right))
        if not span:
            span = [self.cross_tokenizer.unk_token_id]
        budget = self.cross_limit - self.cross_tokenizer.num_special_tokens_to_add(pair=False) - len(span) - 2
        if budget < 0:
            raise ValueError('Candidate itself exceeds cross-encoder token budget')
        take_left = min(len(before), budget // 2)
        take_right = min(len(after), budget - take_left)
        take_left = min(len(before), budget - take_right)
        core = (before[-take_left:] if take_left else []) + [self.marker_ids[0]] + span + [self.marker_ids[1]] + after[:take_right]
        seq = self.cross_tokenizer.build_inputs_with_special_tokens(core)
        assert seq[0] == self.cross_tokenizer.cls_token_id and seq[-1] == self.cross_tokenizer.sep_token_id and (seq[1:-1] == core)
        first = 1 + take_left + 1
        last = first + len(span)
        assert len(seq) <= self.cross_limit and seq[first - 1] == self.marker_ids[0] and (seq[last] == self.marker_ids[1])
        return ((seq, first, last), len(before) + len(after) > budget)
