from time import perf_counter

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


def top_candidates(scores, groups):
    return [rows[np.argsort(-scores[rows], kind='stable')[:15]] for rows in groups]


def embeddings(session, tokenizer, texts):
    result = []
    input_names = {value.name for value in session.get_inputs()}
    for start in range(0, len(texts), 32):
        encodings = tokenizer.encode_batch(texts[start:start + 32])
        inputs = {
            'input_ids': np.array([item.ids for item in encodings], dtype=np.int64),
            'attention_mask': np.array([item.attention_mask for item in encodings], dtype=np.int64),
        }
        if 'token_type_ids' in input_names:
            inputs['token_type_ids'] = np.zeros_like(inputs['input_ids'])
        hidden = session.run(None, inputs)[0]
        mask = inputs['attention_mask'][..., None].astype(np.float32)
        pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1)
        result.append(pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12))
    return np.concatenate(result)


def rerank(model_dir, queries, scores, top, passages):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(model_dir / 'model_int8.onnx'), options,
                                   providers=['CPUExecutionProvider'])
    tokenizer = Tokenizer.from_file(str(model_dir / 'tokenizer.json'))
    tokenizer.enable_truncation(max_length=80)
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id('<pad>'), pad_token='<pad>')
    query_vectors = embeddings(session, tokenizer, ['query: ' + query for query in queries])
    rows = np.concatenate(top)
    texts = ['passage: ' + passages[row] for row in rows]
    pilot = perf_counter()
    first = embeddings(session, tokenizer, texts[:256])
    print(f'E5: первые {len(first)} текстов за {perf_counter() - pilot:.1f} с', flush=True)
    if len(texts) > 256:
        passage_vectors = np.concatenate((first, embeddings(session, tokenizer, texts[256:])))
    else:
        passage_vectors = first
    nn_scores = np.sum(passage_vectors * np.repeat(query_vectors, list(map(len, top)), axis=0), axis=1)
    mixed = scores.copy()
    start = 0
    for top_rows in top:
        end = start + len(top_rows)
        order = np.argsort(-nn_scores[start:end], kind='stable')
        positions = np.argsort(order, kind='stable')
        order = np.argsort(0.7 * np.arange(len(top_rows)) + 0.3 * positions, kind='stable')
        mixed[top_rows[order]] = scores[top_rows]
        start = end
    return mixed
