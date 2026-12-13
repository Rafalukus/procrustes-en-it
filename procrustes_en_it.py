"""
English -> Italian word translation by orthogonal Procrustes (SVD).
Needs: numpy only.  Run:  python procrustes_en_it.py
First run downloads the first MAX_WORDS lines of the fastText vectors (not the whole 6 GB file)
and the MUSE en-it dictionaries into ./data/.
"""
import os
import urllib.request
from collections import Counter

import numpy as np

MAX_WORDS = 100_000
DATA = "data"
VEC_URL = "https://dl.fbaipublicfiles.com/fasttext/vectors-wiki/wiki.{}.vec"
DICT_URL = "https://dl.fbaipublicfiles.com/arrival/dictionaries/en-it.{}.txt"

# Your own ENGLISH words for the essay examples (section 4). Edit freely.
EXAMPLES = ["dog", "house", "bank", "book", "romania", "pizza"]


def fetch(url, path):
    if not os.path.exists(path):
        os.makedirs(DATA, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


def load_vectors(lang, max_words=MAX_WORDS):
    """Read the first max_words lines of a .vec file (streamed, then cached)."""
    cache = os.path.join(DATA, f"wiki.{lang}.{max_words}.vec")
    if not os.path.exists(cache):
        os.makedirs(DATA, exist_ok=True)
        with urllib.request.urlopen(VEC_URL.format(lang)) as r, open(cache, "w", encoding="utf-8") as out:
            for i, line in enumerate(r):
                out.write(line.decode("utf-8"))
                if i >= max_words:  # +1 header line
                    break
    words, vecs = [], []
    with open(cache, encoding="utf-8") as f:
        _, dim = map(int, f.readline().split())
        for line in f:
            parts = line.rstrip().split(" ")
            if len(parts) != dim + 1:
                continue
            words.append(parts[0].lower())
            vecs.append(np.asarray(parts[1:], dtype=np.float32))
    E = np.vstack(vecs)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9  # unit length -> dot product = cosine
    index = {}
    for i, w in enumerate(words):
        index.setdefault(w, i)
    return words, E, index


def load_dict(name):
    path = fetch(DICT_URL.format(name), os.path.join(DATA, f"en-it.{name}.txt"))
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) == 2:
                pairs.append((p[0].lower(), p[1].lower()))
    return pairs


def procrustes(X, Y):
    """Rows of X, Y are paired vectors. Returns orthogonal W minimizing ||X W^T - Y||_F."""
    M = Y.T @ X                      # d x d  (this is Y X^T in column notation)
    U, S, Vt = np.linalg.svd(M)
    return U @ Vt                    # W = U V^T


def translate(W, E_src, E_tgt, src_rows, k=5):
    """For each source row, top-k target indices by cosine similarity."""
    mapped = E_src[src_rows] @ W.T
    sims = mapped @ E_tgt.T
    return np.argsort(-sims, axis=1)[:, :k]


def main():
    en_w, en_E, en_i = load_vectors("en")
    it_w, it_E, it_i = load_vectors("it")

    train = [(s, t) for s, t in load_dict("0-5000") if s in en_i and t in it_i]
    X = en_E[[en_i[s] for s, _ in train]]
    Y = it_E[[it_i[t] for _, t in train]]
    W = procrustes(X, Y)
    print(f"training pairs used: {len(train)}")
    print(f"max |W^T W - I| = {np.abs(W.T @ W - np.eye(W.shape[0])).max():.2e}")
    print(f"det(W) = {np.linalg.det(W):+.0f}   (-1 means the map includes a reflection)")

    # evaluation on held-out pairs (source words not seen in training)
    gold = {}
    for s, t in load_dict("5000-6500"):
        if s in en_i and t in it_i:
            gold.setdefault(s, set()).add(t)
    srcs = list(gold)
    top = translate(W, en_E, it_E, [en_i[s] for s in srcs], k=5)
    p1 = np.mean([it_w[top[j, 0]] in gold[s] for j, s in enumerate(srcs)])
    p5 = np.mean([any(it_w[i] in gold[s] for i in top[j]) for j, s in enumerate(srcs)])
    print(f"test words: {len(srcs)}   precision@1 = {p1:.1%}   precision@5 = {p5:.1%}")

    # hubness: target words that are the first guess for many different source words
    hubs = Counter(it_w[top[j, 0]] for j in range(len(srcs)))
    print("most frequent first guesses (hubs):", hubs.most_common(8))

    # some wrong predictions to discuss in the essay
    print("\nSample errors (english -> guess | gold):")
    shown = 0
    for j, s in enumerate(srcs):
        if it_w[top[j, 0]] not in gold[s]:
            print(f"  {s:15s} -> {it_w[top[j, 0]]:15s} | {sorted(gold[s])[:3]}")
            shown += 1
            if shown >= 25:
                break

    # your own examples
    print("\nYour examples (top 5 italian neighbours):")
    for w in EXAMPLES:
        if w not in en_i:
            print(f"  {w}: not in vocabulary")
            continue
        idx = translate(W, en_E, it_E, [en_i[w]], k=5)[0]
        print(f"  {w:12s} -> {[it_w[i] for i in idx]}")


if __name__ == "__main__":
    main()