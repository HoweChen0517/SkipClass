import argparse
import math
import os
import re
from collections import Counter

import pymupdf
from sentence_transformers import SentenceTransformer
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="pymupdf")
warnings.filterwarnings("ignore", category=UserWarning, module="sentence_transformers")

class SlideMatcher:
    def __init__(
        self,
        slides_dir: str,
        model_name: str = "google/embeddinggemma-300m",
        mode: str = "vector",
        hybrid_weight: float = 0.7,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.slides_dir = slides_dir
        self.model_name = model_name
        self.mode = mode
        self.hybrid_weight = hybrid_weight
        self.k1 = k1
        self.b = b

        self.model = None
        self.doc_paths: list[str] = []
        self.documents: list[str] = []
        self._doc_tokens: list[list[str]] = []
        self._doc_term_freqs: list[Counter] = []
        self._doc_freqs: Counter = Counter()
        self._doc_lengths: list[int] = []
        self._avg_doc_len: float = 0.0

        self._load_documents()
        if self.mode in {"vector", "hybrid"}:
            self._load_model()
        if self.mode in {"keyword", "hybrid"}:
            self._build_bm25_index()

    def _load_model(self) -> None:
        if self.model is None:
            self.model = SentenceTransformer(self.model_name)

    def _load_documents(self) -> None:
        if not os.path.isdir(self.slides_dir):
            raise FileNotFoundError(f"Slides directory not found: {self.slides_dir}")

        pdf_paths = [
            path
            for path in os.listdir(self.slides_dir)
            if path.lower().endswith(".pdf")
        ]
        pdf_paths.sort()
        if not pdf_paths:
            raise FileNotFoundError(f"No PDF files found in: {self.slides_dir}")

        self.doc_paths = pdf_paths
        self.documents = []
        for path in self.doc_paths:
            doc = pymupdf.open(os.path.join(self.slides_dir, path))
            text = ""
            for page in doc:
                text += page.get_text()
            self.documents.append(text)

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r"\b\w+\b", text.lower())

    def _build_bm25_index(self) -> None:
        self._doc_tokens = [self._tokenize(doc) for doc in self.documents]
        self._doc_term_freqs = [Counter(tokens) for tokens in self._doc_tokens]
        self._doc_lengths = [len(tokens) for tokens in self._doc_tokens]
        self._avg_doc_len = sum(self._doc_lengths) / max(len(self._doc_lengths), 1)

        self._doc_freqs = Counter()
        for tokens in self._doc_tokens:
            self._doc_freqs.update(set(tokens))

    def _bm25_score(self, query: str) -> list[float]:
        query_tokens = self._tokenize(query)
        scores = [0.0 for _ in self.documents]
        doc_count = len(self.documents)

        for idx, term_freqs in enumerate(self._doc_term_freqs):
            doc_len = self._doc_lengths[idx]
            for token in query_tokens:
                if token not in term_freqs:
                    continue
                df = self._doc_freqs.get(token, 0)
                idf = math.log(1 + (doc_count - df + 0.5) / (df + 0.5))
                tf = term_freqs[token]
                denom = tf + self.k1 * (1 - self.b + self.b * (doc_len / self._avg_doc_len))
                scores[idx] += idf * (tf * (self.k1 + 1)) / denom
        return scores

    def _vector_score(self, query: str) -> list[float]:
        query_embeddings = self.model.encode_query(query)
        document_embeddings = self.model.encode_document(self.documents)
        similarities = self.model.similarity(query_embeddings, document_embeddings)
        return similarities[0].tolist()

    def _normalize_scores(self, scores: list[float]) -> list[float]:
        if not scores:
            return scores
        min_score = min(scores)
        max_score = max(scores)
        if max_score == min_score:
            return [0.0 for _ in scores]
        return [(score - min_score) / (max_score - min_score) for score in scores]

    def search(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        if self.mode == "vector":
            scores = self._vector_score(query)
        elif self.mode == "keyword":
            scores = self._bm25_score(query)
        elif self.mode == "hybrid":
            vector_scores = self._normalize_scores(self._vector_score(query))
            keyword_scores = self._normalize_scores(self._bm25_score(query))
            scores = [
                self.hybrid_weight * v + (1 - self.hybrid_weight) * k
                for v, k in zip(vector_scores, keyword_scores, strict=True)
            ]
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        ranked = sorted(zip(self.doc_paths, scores), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]


def main() -> None:
    parser = argparse.ArgumentParser(description="Match transcript to course slides.")
    parser.add_argument(
        "--transcript",
        required=True,
        help="Path to a transcript file under data/rawtexts.",
    )
    parser.add_argument(
        "--slides-dir",
        default="data/class_slides",
        help="Directory containing slide PDFs.",
    )
    parser.add_argument(
        "--mode",
        choices=["vector", "keyword", "hybrid"],
        default="vector",
        help="Retrieval mode.",
    )
    parser.add_argument(
        "--hybrid-weight",
        type=float,
        default=0.7,
        help="Weight for vector scores in hybrid mode.",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Number of results to show.")
    args = parser.parse_args()

    with open(args.transcript, "r", encoding="utf-8") as f:
        query = f.read()

    matcher = SlideMatcher(
        slides_dir=args.slides_dir,
        mode=args.mode,
        hybrid_weight=args.hybrid_weight,
    )
    results = matcher.search(query, top_k=args.top_k)
    for path, score in results:
        print(f"{path}\t{score:.4f}")


if __name__ == "__main__":
    main()
