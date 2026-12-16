from collections import Counter, defaultdict
from math import log1p
from time import perf_counter

import numpy as np

from .text import WORD, best_window, query_terms


MODEL_ID = 'BAAI/bge-reranker-v2-m3'
MODEL_REVISION = '953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e'


def collect_passages(path, queries, qids, docs):
    _, terms, forms = query_terms(queries)
    query_df = Counter(term for query in terms for term in query)
    weights = {term: log1p((len(queries) - count + .5) / (count + .5))
               for term, count in query_df.items()}
    sets = [set(query) for query in terms]
    totals = [sum(weights[term] for term in query) for query in terms]
    pending = defaultdict(list)
    for i, doc in enumerate(docs):
        pending[doc].append(i)
    result = [''] * len(docs)
    with path.open('rb') as file:
        for line in file:
            doc, _, payload = line.partition(b'\t')
            rows = pending.pop(doc, None)
            if rows is None:
                continue
            fields = payload.rstrip(b'\r\n').decode('utf-8', 'replace').split('\t', 2)
            fields += [''] * (3 - len(fields))
            _, title, body = fields
            tokens = list(WORD.finditer(body))
            hits = [(i, term) for i, token in enumerate(tokens)
                    for term in forms.get(token.group().lower().replace('ё', 'е'), ())]
            for i in rows:
                qid = qids[i]
                _, start = best_window(hits, sets[qid], weights, totals[qid])
                lo = max(0, start - 8)
                passage = body[tokens[lo].start():tokens[min(start + 63, len(tokens) - 1)].end()] if tokens else ''
                lead = body[:tokens[min(19, len(tokens) - 1)].end()] if lo and tokens else ''
                result[i] = f'{title[:250]}\n{passage}\n{lead}'
    if pending:
        raise ValueError(f'{len(pending)} documents missing from the corpus')
    return result


def gpu_logits(model, tokenizer, query_texts, passages):
    import torch

    scores = []
    for i in range(0, len(passages), 64):
        encoded = tokenizer(query_texts[i:i+64], passages[i:i+64], padding=True,
                            truncation=True, max_length=144, return_tensors='pt').to('cuda')
        with torch.inference_mode():
            score = model(**encoded).logits.flatten().float().cpu().numpy()
        scores.append(score)
        if i and i % 8192 == 0:
            print(f'BGE {i}/{len(passages)}', flush=True)
    return np.concatenate(scores)


def predict(path, queries, qids, docs):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('Для запуска BGE требуется CUDA GPU')
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    start = perf_counter()
    passages = collect_passages(path, queries, qids, docs)
    print(f'Фрагменты BGE: {perf_counter() - start:.1f} с', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, dtype=torch.float16,
    ).cuda().eval()
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    return gpu_logits(model, tokenizer, [queries[qid] for qid in qids], passages)
