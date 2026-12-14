#!/usr/bin/env python

import argparse
import csv
from collections import Counter, defaultdict
from math import log1p
from pathlib import Path
from time import perf_counter
from urllib.parse import unquote

import numpy as np

from ranking.text import best_window, query_terms, words


FEATURES = (
    'bm25f', 'title_bm25', 'body_bm25', 'title_match', 'body_match', 'url_match',
    'title_phrase', 'title_length', 'body_length', 'all_words', 'window_match',
)
ITERATIONS = 128


def read_queries(path):
    with path.open(encoding='utf-8') as file:
        return dict(line.rstrip('\r\n').split('\t', 1) for line in file)


def read_data(directory):
    train = read_queries(directory / 'vkmarco-doctrain-queries.tsv')
    test = read_queries(directory / 'vkmarco-doceval-queries.tsv')
    queries = list(train.values()) + list(test.values())
    train_ids = {qid: i for i, qid in enumerate(train)}
    test_ids = {qid: i for i, qid in enumerate(test, len(train))}
    with (directory / 'vkmarco-doctrain-qrels.tsv').open(encoding='utf-8') as file:
        judgments = [(train_ids[qid], doc.encode(), int(label))
                     for qid, _, doc, label in map(str.split, file)]
    judgments.sort(key=lambda row: (row[0], row[1]))
    with (directory / 'objects.csv').open(encoding='utf-8', newline='') as file:
        objects = [(test_ids[row['QueryId']], row['DocumentId'].encode(), int(row['ObjectId']))
                   for row in csv.DictReader(file)]
    qids = np.array([qid for qid, _, _ in judgments + objects], dtype=np.int32)
    docs = [doc for _, doc, _ in judgments + objects]
    labels = np.array([label for _, _, label in judgments], dtype=np.int8)
    object_ids = np.array([obj for _, _, obj in objects])
    return queries, qids, docs, labels, object_ids


def extract_features(path, queries, qids, docs, save_passage=None, snippet_groups=()):
    tokens, terms, forms = query_terms(queries)
    width = max(1, max(map(len, terms)))
    term_ids = np.full((len(docs), width), -1, dtype=np.int32)
    title_tf = np.zeros(term_ids.shape, dtype=np.float32)
    body_tf = np.zeros_like(title_tf)
    lengths = np.zeros((len(docs), 2), dtype=np.float32)
    extra = np.zeros((len(docs), 8), dtype=np.float32)
    df = Counter()
    document_lengths = np.zeros(2, dtype=np.float64)
    rows_by_doc = defaultdict(list)
    for row, doc in enumerate(docs):
        rows_by_doc[doc].append(row)
    term_sets = [set(query) for query in terms]
    query_df = Counter(term for query in terms for term in query)
    weights = {term: log1p((len(queries) - count + 0.5) / (count + 0.5))
               for term, count in query_df.items()}
    totals = [sum(weights[term] for term in query) for query in terms]
    phrases = [' '.join(query) for query in tokens]
    snippet_groups = set(snippet_groups)
    seen = 0
    with path.open('rb') as corpus:
        for line in corpus:
            doc, _, fields = line.partition(b'\t')
            rows = rows_by_doc.pop(doc, None)
            if rows is None:
                continue
            parts = fields.rstrip(b'\r\n').decode('utf-8', errors='replace').split('\t', 2)
            parts += [''] * (3 - len(parts))
            url, title, body = parts
            title_words, body_words = words(title), words(body)
            title_counts = Counter(term for word in title_words for term in forms.get(word, ()))
            body_hits = [(i, term) for i, word in enumerate(body_words) for term in forms.get(word, ())]
            body_counts = Counter(term for _, term in body_hits)
            url_terms = {term for word in words(unquote(url)) for term in forms.get(word, ())}
            title_text = f" {' '.join(title_words)} "
            df.update(title_counts.keys() | body_counts.keys())
            document_lengths += (len(title_words), len(body_words))
            for row in rows:
                qid = qids[row]
                query = terms[qid]
                length = len(query)
                term_ids[row, :length] = query
                title_tf[row, :length] = [title_counts[term] for term in query]
                body_tf[row, :length] = [body_counts[term] for term in query]
                lengths[row] = len(title_words), len(body_words)
                title_found = {term for term in query if title_counts[term]}
                body_found = {term for term in query if body_counts[term]}
                window, start = best_window(body_hits, term_sets[qid], weights, totals[qid])
                extra[row] = (
                    len(title_found) / max(length, 1), len(body_found) / max(length, 1),
                    len(term_sets[qid] & url_terms) / max(length, 1),
                    bool(phrases[qid]) and f' {phrases[qid]} ' in title_text,
                    log1p(len(title_words)), log1p(len(body_words)),
                    bool(length) and len(title_found | body_found) == length,
                    window / (totals[qid] or 1),
                )
                if save_passage and qid in snippet_groups:
                    passage = ' '.join(title_words[:16] + body_words[max(0, start - 8):start + 40])
                    save_passage(row, passage)
            seen += 1
            if seen % 50000 == 0:
                print(f'Обработано документов: {seen}', flush=True)
    if rows_by_doc:
        raise ValueError(f'В корпусе отсутствует документов: {len(rows_by_doc)}')
    counts = np.array([df[i] for i in range(term_ids.max() + 1)])
    idf_lookup = np.r_[np.log1p((seen - counts + 0.5) / (counts + 0.5)), 0].astype(np.float32)
    idf = idf_lookup[term_ids]
    lengths /= np.maximum(document_lengths / seen, 1e-6)
    title_norm = title_tf / (0.5 + 0.5 * lengths[:, :1])
    body_norm = body_tf / (0.25 + 0.75 * lengths[:, 1:])
    combined = 8 * title_norm + body_norm
    scores = [(idf * tf * 3 / (tf + 2)).sum(axis=1) for tf in (combined, title_norm, body_norm)]
    return np.column_stack((*scores, extra))


def ndcg(scores, labels, groups):
    values = []
    for rows in groups:
        gains = np.exp2(labels[rows].astype(np.float64)) - 1
        order = np.argsort(-scores[rows], kind='stable')[:10]
        discount = 1 / np.log2(np.arange(len(order)) + 2)
        ideal = np.sort(gains)[::-1][:10] @ discount
        values.append(gains[order] @ discount / ideal if ideal else 0)
    return np.array(values)


def group_rows(qids):
    order = np.argsort(qids, kind='stable')
    sorted_ids = qids[order]
    return np.split(order, np.flatnonzero(sorted_ids[1:] != sorted_ids[:-1]) + 1)


def column_indices(names):
    return [FEATURES.index(name) for name in names]


def ranker(iterations):
    from catboost import CatBoostRanker

    return CatBoostRanker(
        loss_function='YetiRank', eval_metric='NDCG:top=10;type=Exp',
        iterations=iterations, depth=6, learning_rate=0.08, thread_count=4,
        random_seed=42, allow_writing_files=False, verbose=False,
    )


def fit_predict(features, qids, labels, iterations, names):
    from catboost import Pool

    columns = column_indices(names)
    n = len(labels)
    model = ranker(iterations)
    model.fit(Pool(features[:n, columns], label=labels, group_id=qids[:n]))
    return model.predict(features[n:, columns], thread_count=4)


def write_submission(path, object_ids, scores):
    scores = np.asarray(scores)
    if scores.shape != (len(object_ids),) or not np.isfinite(scores).all():
        raise ValueError('Ожидается один конечный Score на каждый ObjectId')
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(('ObjectId', 'Score'))
        writer.writerows(zip(object_ids, scores))


def main():
    parser = argparse.ArgumentParser(description='Переранжирование кандидатов VK MARCO')
    parser.add_argument('data_dir', type=Path, help='каталог с распакованными файлами Kaggle')
    parser.add_argument('--submission_file', type=Path, required=True)
    model = parser.add_mutually_exclusive_group()
    model.add_argument('--bge', dest='use_bge', action='store_true', default=True,
                       help='итоговый BGE на CUDA (по умолчанию)')
    model.add_argument('--catboost', dest='use_bge', action='store_false',
                       help='лексический CatBoost на CPU')
    model.add_argument('--e5-dir', type=Path, help='CatBoost + E5 на CPU, каталог весов E5')
    args = parser.parse_args()
    start = perf_counter()
    queries, qids, docs, labels, objects = read_data(args.data_dir)
    n = len(labels)
    test_ids = qids[n:]
    if args.use_bge and args.e5_dir is None:
        from ranking.bge import predict

        scores = predict(args.data_dir / 'vkmarco-docs.tsv', queries, test_ids, docs[n:])
    else:
        passages = {}
        features = extract_features(
            args.data_dir / 'vkmarco-docs.tsv', queries, qids, docs,
            passages.__setitem__ if args.e5_dir else None, np.unique(test_ids) if args.e5_dir else (),
        )
        print(f'Признаки: {perf_counter() - start:.1f} с', flush=True)
        scores = fit_predict(features, qids, labels, ITERATIONS, FEATURES)
        if args.e5_dir:
            from ranking.e5 import rerank, top_candidates

            groups = group_rows(test_ids)
            top = top_candidates(scores, groups)
            query_texts = [queries[test_ids[rows[0]]] for rows in groups]
            snippets = [passages[n + i] for i in range(len(scores))]
            scores = rerank(args.e5_dir, query_texts, scores, top, snippets)
    write_submission(args.submission_file, objects, scores)
    print(f'Всего: {perf_counter() - start:.1f} с', flush=True)


if __name__ == '__main__':
    main()
