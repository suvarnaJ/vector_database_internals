"""
Vector Database Internals - NumPy vs Qdrant
Run:
    pip install numpy qdrant-client
    python vector_internals.py

Optional Gemini Embedding 2 input:
    Place gemini_vectors.npy (shape: N x 3072) and gemini_query.npy
    (shape: 3072,) in this folder. The script uses them when present.
    Otherwise it generates deterministic 3,072-dimensional demo vectors.
"""
from pathlib import Path
import time
import numpy as np
from qdrant_client import QdrantClient, models

HERE = Path(__file__).resolve().parent
DIM = 3072
TOP_K = 5
SEED = 42


def cosine_scores(matrix: np.ndarray, query: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query)
    return (matrix @ query) / np.maximum(denom, 1e-12)


def brute_force(matrix: np.ndarray, query: np.ndarray, metric: str, k: int):
    """Return top-k row indexes and metric values."""
    if metric == "euclid":
        values = np.linalg.norm(matrix - query, axis=1)
        order = np.argsort(values)[:k]          # smaller is better
    elif metric == "cosine":
        values = cosine_scores(matrix, query)
        order = np.argsort(-values)[:k]         # larger is better
    elif metric == "dot":
        values = matrix @ query
        order = np.argsort(-values)[:k]
    else:
        raise ValueError("metric must be euclid, cosine, or dot")
    return order, values[order]


def hand_calculation():
    points = np.array([[2., 3.], [1., 2.], [0., 4.]])
    query = np.array([2., 4.])
    names = np.array(["A (2,3)", "B (1,2)", "C (0,4)"])

    distances = np.linalg.norm(points - query, axis=1)
    cosines = cosine_scores(points, query)

    print("\n=== 1. HAND CALCULATION ===")
    for i, name in enumerate(names):
        print(f"{name:10s} Euclidean={distances[i]:.4f}  Cosine={cosines[i]:.4f}")
    print("Euclidean ranking:", " -> ".join(names[np.argsort(distances)]))
    print("Cosine ranking:   ", " -> ".join(names[np.argsort(-cosines)]))

    # Normalise each vector to unit length. For a fixed query, dot product
    # and cosine similarity then have identical rankings.
    unit_points = points / np.linalg.norm(points, axis=1, keepdims=True)
    unit_query = query / np.linalg.norm(query)
    dot_scores = unit_points @ unit_query
    print("Normalised dot ranking:", " -> ".join(names[np.argsort(-dot_scores)]))
    print("Normalised cosine ranking:", " -> ".join(names[np.argsort(-cosines)]))


def load_or_generate():
    vectors_path = HERE / "gemini_vectors.npy"
    query_path = HERE / "gemini_query.npy"
    if vectors_path.exists() and query_path.exists():
        vectors = np.load(vectors_path).astype(np.float32)
        query = np.load(query_path).astype(np.float32).reshape(-1)
        if vectors.ndim != 2 or vectors.shape[1] != query.size:
            raise ValueError("Gemini vector and query dimensions do not match.")
        print(f"\nUsing Gemini vectors: {vectors.shape}, query: {query.shape}")
        return vectors, query

    print("\nNo Gemini .npy files found; generating deterministic 3,072-D demo vectors.")
    rng = np.random.default_rng(SEED)
    vectors = rng.normal(size=(10_000, DIM)).astype(np.float32)
    query = rng.normal(size=DIM).astype(np.float32)
    return vectors, query


def qdrant_top_k(client, collection, query, metric, k):
    # exact=True makes this a fair correctness comparison against NumPy.
    result = client.query_points(
        collection_name=collection,
        query=query.tolist(),
        limit=k,
        search_params=models.SearchParams(exact=True),
        with_payload=False,
    ).points
    return [int(point.id) for point in result], [float(point.score) for point in result]


def benchmark():
    vectors, query = load_or_generate()
    client = QdrantClient(":memory:")

    print("\n=== 2–3. NUMPY VS QDRANT TOP-K AND TIMING ===")
    print("Qdrant exact search is used here so the result IDs can be checked")
    print("against brute force. Collection build time is excluded from query time.\n")

    for n in (1_000, 10_000):
        matrix = vectors[:n].copy()
        q = query.copy()
        dim = matrix.shape[1]

        # Create separate collections because each collection has one metric.
        names = {
            "euclid": f"internals_euclid_{n}",
            "cosine": f"internals_cosine_{n}",
        }
        for metric, collection in names.items():
            if client.collection_exists(collection):
                client.delete_collection(collection)
            distance = models.Distance.EUCLID if metric == "euclid" else models.Distance.COSINE
            client.create_collection(
                collection_name=collection,
                vectors_config=models.VectorParams(size=dim, distance=distance),
            )
            client.upload_points(
                collection_name=collection,
                points=[
                    models.PointStruct(id=i, vector=row.tolist())
                    for i, row in enumerate(matrix)
                ],
                batch_size=256,
                parallel=1,
                max_retries=3,
            )

        for metric in ("euclid", "cosine"):
            start = time.perf_counter()
            np_ids, np_values = brute_force(matrix, q, metric, TOP_K)
            numpy_ms = (time.perf_counter() - start) * 1000

            start = time.perf_counter()
            q_ids, q_scores = qdrant_top_k(client, names[metric], q, metric, TOP_K)
            qdrant_ms = (time.perf_counter() - start) * 1000

            matches = list(map(int, np_ids)) == q_ids
            print(f"N={n:>5,} | {metric:6s} | NumPy={numpy_ms:9.3f} ms "
                  f"| Qdrant exact={qdrant_ms:9.3f} ms | IDs match={matches}")
            print("  NumPy IDs :", list(map(int, np_ids)))
            print("  Qdrant IDs:", q_ids)
            if not matches:
                print("  Note: investigate floating-point ties or score ordering.")

        # Demonstrate unit-normalisation: cosine and dot-product rankings match.
        unit_matrix = matrix / np.maximum(
            np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12
        )
        unit_query = q / max(float(np.linalg.norm(q)), 1e-12)
        cosine_ids, _ = brute_force(unit_matrix, unit_query, "cosine", TOP_K)
        dot_ids, _ = brute_force(unit_matrix, unit_query, "dot", TOP_K)
        print(f"N={n:,} | normalised cosine vs dot ranking identical: "
              f"{np.array_equal(cosine_ids, dot_ids)}\n")

    client.close()


if __name__ == "__main__":
    hand_calculation()
    benchmark()
