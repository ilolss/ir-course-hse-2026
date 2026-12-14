import argparse
import json
from pathlib import Path
from time import perf_counter

from catboost import Pool
import numpy as np

from solution import FEATURES, column_indices, extract_features, group_rows, ndcg, ranker, read_data


VARIANTS = {
    'CatBoost': FEATURES[:-2],
    'CatBoost + И': FEATURES[:-1],
    'CatBoost + И + окно': FEATURES,
}


def split_queries(qids, n):
    groups = np.random.default_rng(42).permutation(np.unique(qids[:n]))
    if len(groups) < 2:
        raise ValueError('Для валидации нужно хотя бы два размеченных запроса')
    valid = np.sort(groups[:max(1, len(groups) // 5)])
    neural = np.sort(np.random.default_rng(7).choice(valid, min(600, len(valid)), replace=False))
    return valid, neural


def neural_experiment(model_dir, queries, group_ids, groups, labels, scores, snippets):
    from ranking.e5 import rerank, top_candidates

    start = perf_counter()
    top = top_candidates(scores, groups)
    mixed = rerank(model_dir, [queries[qid] for qid in group_ids], scores, top, snippets)
    base, reranked = (ndcg(s, labels, groups) for s in (scores, mixed))
    difference = reranked - base
    examples = []
    for group in (int(difference.argmax()), int(difference.argmin())):
        candidates = groups[group]
        example = {'query': queries[group_ids[group]], 'before': float(base[group]),
                   'after': float(reranked[group])}
        for name, result in (('labels_before', scores), ('labels_after', mixed)):
            order = np.argsort(-result[candidates], kind='stable')[:5]
            example[name] = labels[candidates[order]].tolist()
        examples.append(example)
    return {
        'queries': len(groups), 'passages': sum(map(len, top)), 'before': float(base.mean()),
        'after': float(reranked.mean()), 'seconds': perf_counter() - start,
        'improved': int((difference > 1e-12).sum()), 'worse': int((difference < -1e-12).sum()),
        'examples': examples,
    }


def evaluate(features, qids, labels, valid_queries):
    valid = np.isin(qids[:len(labels)], valid_queries)
    groups = group_rows(qids[:len(labels)][valid])
    eval_labels = labels[valid]
    baseline = ndcg(features[:len(labels)][valid, 0], eval_labels, groups)
    results = {'BM25F': {'ndcg': float(baseline.mean())}}
    print(f'BM25F: {baseline.mean():.6f}', flush=True)
    predictions = {}
    for name, names in VARIANTS.items():
        start = perf_counter()
        data = features[:len(labels), column_indices(names)]
        train = Pool(data[~valid], label=labels[~valid], group_id=qids[:len(labels)][~valid])
        holdout = Pool(data[valid], label=eval_labels, group_id=qids[:len(labels)][valid])
        model = ranker(300)
        model.fit(train, eval_set=holdout, early_stopping_rounds=40, use_best_model=True)
        predictions[name] = model.predict(holdout, thread_count=4)
        score = ndcg(predictions[name], eval_labels, groups)
        results[name] = {'ndcg': float(score.mean()), 'trees': model.tree_count_,
                         'seconds': perf_counter() - start}
        print(f'{name}: {results[name]}', flush=True)
    return results, predictions, valid


def main():
    parser = argparse.ArgumentParser(description='Валидация моделей VK MARCO по запросам')
    parser.add_argument('data_dir', type=Path)
    parser.add_argument('--metrics', type=Path, help='записать результаты в JSON')
    model = parser.add_mutually_exclusive_group()
    model.add_argument('--e5-dir', type=Path)
    model.add_argument('--bge', action='store_true')
    args = parser.parse_args()
    data = args.data_dir
    queries, qids, docs, labels, objects = read_data(data)
    valid_queries, neural_queries = split_queries(qids, len(labels))
    neural_rows = np.flatnonzero(np.isin(qids[:len(labels)], neural_queries))
    neural_groups = group_rows(qids[neural_rows])
    neural_labels = labels[neural_rows]
    if args.bge:
        from ranking.bge import predict

        scores = predict(data / 'vkmarco-docs.tsv', queries, qids[neural_rows],
                         [docs[row] for row in neural_rows])
        values = ndcg(scores, neural_labels, neural_groups)
        print(f'BGE: {values.mean():.6f} nDCG@10 на {len(values)} запросах')
        metrics = {'BGE': {'ndcg': float(values.mean()), 'queries': len(values)}}
    else:
        snippets = {}
        start = perf_counter()
        features = extract_features(
            data / 'vkmarco-docs.tsv', queries, qids, docs,
            snippets.__setitem__ if args.e5_dir else None, neural_queries,
        )
        feature_seconds = perf_counter() - start
        results, predictions, valid = evaluate(features, qids, labels, valid_queries)
        best = max(predictions, key=lambda name: results[name]['ndcg'])
        baseline = ndcg(features[neural_rows, 0], neural_labels, neural_groups).mean()
        metrics = {
            'validation_queries': len(valid_queries),
            'train_queries': len(np.unique(qids[:len(labels)])) - len(valid_queries),
            'train_pairs': len(labels),
            'test_pairs': len(objects),
            'feature_seconds': feature_seconds,
            'lexical': results,
            'best': best,
            'neural_sample_bm25f': float(baseline),
        }
        if args.e5_dir:
            subset = np.isin(qids[:len(labels)][valid], neural_queries)
            metrics['neural'] = neural_experiment(
                args.e5_dir, queries, neural_queries, neural_groups, neural_labels,
                predictions[best][subset], [snippets[row] for row in neural_rows],
            )
            print(f"E5: {metrics['neural']['after']:.6f}", flush=True)
    if args.metrics:
        args.metrics.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
