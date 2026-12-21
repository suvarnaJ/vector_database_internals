# Vector Database Internals: NumPy vs Qdrant

## Objective

This project demonstrates the mathematics behind vector search, implements
brute-force top-k search in NumPy, verifies the ranking with Qdrant, and
compares query timings at 1,000 and 10,000 vectors.

## Setup

```bash
py -m venv .venv
.venv\Scripts\activate
py -m pip install --upgrade pip
py -m pip install numpy qdrant-client
py vector_internals.py
```

On macOS/Linux, activate with `source .venv/bin/activate`.

## Data

The script first checks for:

- `gemini_vectors.npy`: a 2D NumPy array with shape `(N, 3072)`.
- `gemini_query.npy`: one query vector with shape `(3072,)`.

These can be exported from the Gemini Embedding 2 Task 4 pipeline. If these
files are not present, the script generates 10,000 deterministic random
3,072-dimensional vectors. This satisfies the assignment's alternative of
using 1,000 or more new vectors, but synthetic vectors are not semantic
Gemini embeddings.

## What the code does

1. Computes Euclidean distance and cosine similarity for the three 2D class
   points and prints each ranking.
2. Implements exact brute-force top-k in NumPy using `np.linalg.norm`,
   matrix multiplication, and `np.argsort`.
3. Creates Qdrant collections with Euclidean and Cosine distance and compares
   the returned point IDs with NumPy.
4. L2-normalises every vector and the query. For unit vectors,
   `cosine_similarity(x, q) = x dot q`; therefore their rankings are equal.
5. Measures NumPy and Qdrant exact query latency for 1,000 and 10,000 vectors.
   Collection creation and point upload are excluded from query timing.

## What HNSW changes

Brute-force search compares the query with every stored vector. Its query work
grows roughly linearly with the number of vectors (`O(N * D)` for dimension
`D`). It is exact, but becomes more expensive as the collection grows.

HNSW (Hierarchical Navigable Small World) builds a multi-layer graph whose
nodes are vectors and whose edges connect nearby vectors. At query time it
traverses the graph toward promising neighbours instead of comparing the query
with every vector. This usually reduces search latency for large collections,
at the cost of index memory/build time and the possibility of approximate
results. Recall and latency depend on index/search parameters such as
`m`, `ef_construct`, and `hnsw_ef`.

The benchmark uses `exact=True` deliberately to verify that Qdrant's results
match NumPy. To measure approximate HNSW performance, remove
`search_params=models.SearchParams(exact=True)` from the Qdrant query call.
Then compare result overlap/recall as well as latency; do not expect every
approximate result to match brute force.

## Interpretation

- Euclidean ranking: lowest distance first.
- Cosine ranking: highest similarity first.
- Qdrant's Euclidean `score` is a transformed score, so compare the ordered
  point IDs rather than expecting its score to equal NumPy's raw distance.
- Timings vary with CPU, memory, Qdrant version, and system load. Report the
  timings printed on your own machine; do not copy timings from another run.

## Suggested evidence for submission

Include the terminal output showing:
- the three-point hand calculation and both rankings;
- NumPy and Qdrant top-k IDs matching for both metrics;
- timings for 1,000 and 10,000 vectors;
- normalised cosine and dot-product rankings being identical.

Mention whether the run used Gemini vectors or generated synthetic vectors.
