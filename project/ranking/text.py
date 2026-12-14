from collections import Counter, defaultdict
import re

import pymorphy3


WORD = re.compile(r'[^\W_]+')
RUSSIAN = re.compile(r'[а-я]+')


def words(text):
    return WORD.findall(text.lower().replace('ё', 'е').replace('\u0301', '').replace('\u0300', ''))


def query_terms(queries):
    morph = pymorphy3.MorphAnalyzer()
    tokens = [words(query) for query in queries]
    vocab, word_ids, forms = {}, {}, defaultdict(set)
    for word in sorted({word for query in tokens for word in query}):
        if RUSSIAN.fullmatch(word):
            parses = morph.parse(word)
            parsed = next((form for form in parses if form.is_known), None)
        else:
            parsed = None
        term = parsed.normal_form.replace('ё', 'е') if parsed else word
        term_id = vocab.setdefault(term, len(vocab))
        forms[word].add(term_id)
        if parsed:
            for form in parsed.lexeme:
                forms[form.word.replace('ё', 'е')].add(term_id)
        word_ids[word] = term_id
    terms = [tuple(dict.fromkeys(word_ids[word] for word in query)) for query in tokens]
    return tokens, terms, {word: tuple(sorted(ids)) for word, ids in forms.items()}


def best_window(hits, terms, weights, total):
    counts = Counter()
    relevant = [(position, term) for position, term in hits if term in terms]
    left = start = 0
    score = best = 0.0
    for position, term in relevant:
        if counts[term] == 0:
            score += weights[term]
        counts[term] += 1
        while position - relevant[left][0] >= 32:
            old = relevant[left][1]
            counts[old] -= 1
            if counts[old] == 0:
                del counts[old]
                score -= weights[old]
            left += 1
        if score > best + 1e-10:
            best, start = score, relevant[left][0]
            if best >= total - 1e-10:
                break
    return best, start
