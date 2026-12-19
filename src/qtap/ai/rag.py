"""Retrieval-augmented generation over the platform's research documents.

Corpus: ``docs/knowledge/*.md`` (metric definitions, methodology, statistical
tests, limitations), the generated research reports in ``reports/*.md``, and
any markdown/text files a user uploads.

Documents are chunked by markdown heading and indexed in FAISS (inner product
on L2-normalised vectors, i.e. cosine similarity). Embeddings come from:

* ``LocalEmbedder`` (default): TF-IDF fitted on the corpus. Offline,
  deterministic and free, which keeps tests reproducible.
* ``OpenAIEmbedder``: ``text-embedding-3-small`` when ``RAG_EMBEDDINGS=openai``
  and a key is configured.

Retrieved text is *reference material*. It explains concepts and past studies.
It never replaces a fresh tool computation of a metric.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from qtap.config import PROJECT_ROOT, REPORTS_DIR

KNOWLEDGE_DIR = PROJECT_ROOT / "docs" / "knowledge"
MAX_CHUNK_CHARS = 1500


@dataclass(frozen=True)
class Chunk:
    source: str
    heading: str
    text: str


def chunk_markdown(text: str, source: str, max_chars=MAX_CHUNK_CHARS) -> list[Chunk]:
    """Split on markdown headings, then on paragraphs for long sections.

    Image links and table separator rows are dropped (no retrieval value).
    """
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"^\|?(\s*:?-+:?\s*\|)+\s*$", "", text, flags=re.M)
    chunks, heading, buf = [], "", []

    def flush():
        body = "\n".join(buf).strip()
        if not body:
            return
        paras, cur = re.split(r"\n\s*\n", body), ""
        for p in paras:
            if cur and len(cur) + len(p) > max_chars:
                chunks.append(Chunk(source, heading, cur.strip()))
                cur = ""
            cur += p + "\n\n"
        if cur.strip():
            chunks.append(Chunk(source, heading, cur.strip()[: max_chars * 2]))

    for line in text.splitlines():
        m = re.match(r"^(#{1,4})\s+(.*)", line)
        if m:
            flush()
            heading, buf = m.group(2).strip(), []
        else:
            buf.append(line)
    flush()
    return chunks


class LocalEmbedder:
    name = "local-tfidf"

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vectorizer = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), max_features=8192,
                                          stop_words="english", token_pattern=r"(?u)\b[\w&^.-]*\w\b")

    def fit(self, texts):
        self.vectorizer.fit(texts)
        return self

    def embed(self, texts) -> np.ndarray:
        return self.vectorizer.transform(texts).toarray().astype("float32")


class OpenAIEmbedder:
    name = "openai"

    def __init__(self, client, model):
        self.client, self.model = client, model

    def fit(self, texts):
        return self

    def embed(self, texts) -> np.ndarray:
        out = []
        for i in range(0, len(texts), 64):
            resp = self.client.embeddings.create(model=self.model, input=list(texts[i:i + 64]))
            out.extend(d.embedding for d in resp.data)
        return np.asarray(out, dtype="float32")


def default_sources(extra_dirs=()) -> list[Path]:
    paths = sorted(KNOWLEDGE_DIR.glob("*.md")) + sorted(Path(REPORTS_DIR).glob("*.md"))
    for d in extra_dirs:
        d = Path(d)
        if d.exists():
            paths += sorted(d.glob("*.md")) + sorted(d.glob("*.txt"))
    return paths


class KnowledgeBase:
    def __init__(self, chunks: list[Chunk], embedder=None):
        if not chunks:
            raise ValueError("knowledge base is empty")
        self.chunks = chunks
        texts = [f"{c.heading}\n{c.text}" for c in chunks]
        self.embedder = (embedder or LocalEmbedder()).fit(texts)
        vecs = self.embedder.embed(texts)
        faiss.normalize_L2(vecs)
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)

    @classmethod
    def from_paths(cls, paths, embedder=None):
        chunks = []
        for p in paths:
            p = Path(p)
            try:
                rel = p.relative_to(PROJECT_ROOT).as_posix()
            except ValueError:
                rel = p.name
            chunks += chunk_markdown(p.read_text(encoding="utf-8", errors="replace"), rel)
        return cls(chunks, embedder)

    def search(self, query: str, k=4, min_score=0.05) -> list[dict]:
        if not query.strip():
            return []
        q = self.embedder.embed([query])
        if not np.any(q):
            return []
        faiss.normalize_L2(q)
        scores, ids = self.index.search(q, min(k, len(self.chunks)))
        return [
            {"source": self.chunks[i].source, "heading": self.chunks[i].heading,
             "text": self.chunks[i].text, "score": round(float(s), 4)}
            for s, i in zip(scores[0], ids[0]) if i >= 0 and s >= min_score
        ]


_KB: KnowledgeBase | None = None


def get_knowledge_base(rebuild=False) -> KnowledgeBase:
    """Process-wide index, built lazily and rebuilt when documents are added."""
    global _KB
    if _KB is None or rebuild:
        from qtap.settings import get_settings
        settings = get_settings()
        embedder = None
        # OpenAI embeddings need the OpenAI provider; Groq has no embeddings endpoint, so it uses local TF-IDF
        if settings.rag_embeddings == "openai" and settings.provider == "openai" and settings.llm_configured:
            from qtap.ai.llm import build_client
            embedder = OpenAIEmbedder(build_client(settings), settings.openai_embedding_model)
        _KB = KnowledgeBase.from_paths(default_sources([settings.knowledge_upload_dir]), embedder)
    return _KB


def add_document(content: bytes, filename: str) -> dict:
    """Store an uploaded markdown/text research document and re-index."""
    from qtap.settings import get_settings
    import uuid

    suffix = Path(filename).suffix.lower()
    if suffix not in (".md", ".txt"):
        raise ValueError("only .md and .txt documents are accepted")
    if len(content) > 2 * 1024 * 1024:
        raise ValueError("document larger than 2 MB")
    text = content.decode("utf-8", errors="replace")
    folder = Path(get_settings().knowledge_upload_dir)
    folder.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", Path(filename).stem)[:60] or "document"
    path = folder / f"{safe}_{uuid.uuid4().hex[:8]}{suffix}"
    path.write_text(text, encoding="utf-8")
    kb = get_knowledge_base(rebuild=True)
    return {"stored_as": path.name, "chunks_indexed": len(kb.chunks)}
