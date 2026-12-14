# procrustes-en-it

# Short introduction

In machine learning, each word is represented by a vector, a list of numbers. Words used in similar contexts in large amounts of text get similar vectors, so closeness between vectors (measured by the angle between them) reflects closeness in meaning.

For example, running my code gives this vector for the English word "algebra" (the first 10 of its 300 numbers):

```text
[-0.051 -0.023 -0.056  0.034 -0.028  0.034  0.041 -0.068  0.004  0.02 ]
```

The individual numbers mean nothing on their own; only the relations between vectors do. The vectors I use (fastText) give each word one fixed vector, whatever sentence it appears in, so a word with several meanings gets a vector dominated by its most common one.

An English space and an Italian space are trained separately, so their coordinates don't match. This project finds the rotation that aligns them, and uses it to translate words.
## What the code does

1. Loads the first 100,000 fastText word vectors (Wikipedia, 300 dimensions) for English and Italian.
2. Reads the MUSE English–Italian training dictionary (`0-5000`) and keeps the pairs whose words are both in the vocabularies.
3. Stacks the paired vectors into matrices `X` (English) and `Y` (Italian) and computes the orthogonal matrix `W` that best maps `X` onto `Y` (see below).
4. Translates held-out English words (MUSE `5000-6500`) by rotating their vectors with `W` and returning the Italian word with the highest cosine similarity.
5. Reports precision@1 and precision@5, a hubness check, sample errors, and the top-5 Italian neighbours of a few English words of your choice.

## How to run

Requirements: Python 3 and NumPy. Nothing else.

```bash
pip install numpy
python procrustes_en_it.py
```

On the first run the script downloads, into `./data/`:

- the first 100,000 lines of `wiki.en.vec` and `wiki.it.vec` from fastText (only these lines are streamed, not the full ~6 GB files), cached as `wiki.<lang>.100000.vec`;
- the MUSE dictionaries `en-it.0-5000.txt` and `en-it.5000-6500.txt`.

Later runs reuse the cached files. The evaluation builds a full similarity matrix over the 100,000 Italian words, so allow a couple of GB of free RAM.

To try your own words, edit the `EXAMPLES` list near the top of `procrustes_en_it.py` (English words, lowercase).

## The method in short

Given `n` dictionary pairs, let the rows of `X` and `Y` be the English and Italian vectors. The goal is the orthogonal `W` (`WᵀW = I`) that minimizes `‖XWᵀ − Y‖_F`. The solution is closed-form:

```
M = Yᵀ X
M = U Σ Vᵀ        (singular value decomposition)
W = U Vᵀ
```

Because `W` is orthogonal it preserves lengths and angles, so the English space is rotated rigidly and never deformed. One SVD of a 300 × 300 matrix solves the problem regardless of how many pairs are used. The full derivation is in Section 2 of the essay.

All vectors are normalized to unit length when loaded, so the dot product used for ranking is the cosine similarity.

## Where things are in the code

| Function | Purpose | Essay section |
|---|---|---|
| `load_vectors(lang)` | Streams, caches and reads the fastText vectors; lowercases words; normalizes to unit length | 3 |
| `load_dict(name)` | Reads a MUSE dictionary into (English, Italian) pairs | 3 |
| `procrustes(X, Y)` | Computes `W = UVᵀ` with one SVD | 2 |
| `translate(W, E_src, E_tgt, rows, k)` | Rotates source vectors and returns the top-k Italian neighbours by cosine | 3 |
| `main()` | Training, evaluation, hubness check, error samples, examples | 3, 4 |

Notation note: the essay writes vectors as columns (`WX ≈ Y`), while the code stores one word per row, so the code uses `Y.T @ X` and `E @ W.T`. It is the same mathematics, transposed.

## What it prints

- the number of training pairs used;
- `max |WᵀW − I|`, which checks that `W` is orthogonal up to rounding;
- `det(W)`, where +1 means a proper rotation and −1 means the map includes a reflection;
- the number of test words, precision@1 and precision@5;
- the most frequent first guesses (hubs);
- 25 sample errors in the form `english -> guess | reference translations`;
- the top-5 Italian neighbours of each word in `EXAMPLES`.

## Results reported in the essay

| Quantity | Value |
|---|---|
| Training pairs used | 9,575 |
| Test words | 1,496 |
| `max |WᵀW − I|` | 7.15 × 10⁻⁷ |
| `det(W)` | +1 |
| Precision@1 | 72.7% |
| Precision@5 | 87.0% |
| Most frequent first guess (*fuorviante*) | 3 of 1,496 words |

Precision is computed against the MUSE reference list, which is incomplete. In the essay's reading of the first 25 errors, 10 were valid Italian translations missing from the list, so precision@1 understates the quality of the map. Exact figures can differ slightly if the fastText or MUSE files are updated.

## Terms used

- **precision@k**: the share of test words for which a correct translation is among the top k guesses.
- **hubness**: when a few target words are the nearest neighbour of many source words. Not corrected here; the essay discusses the known fixes (inverted softmax, CSLS) but does not test them.
- **MUSE**: Facebook's bilingual dictionaries. A single English word may have several accepted Italian translations, so the reference answers are stored as sets.

## Data sources

- Vectors: Bojanowski et al. (2017), fastText Wikipedia vectors.
- Dictionaries: Conneau et al. (2018), MUSE.

Full references are in the essay.

## Author

Rafael Braescu
