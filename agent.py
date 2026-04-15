import os
import re
import json
import time
import hashlib
import logging
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional

import numpy as np
import faiss
import requests
import feedparser

from bs4 import BeautifulSoup
from newspaper import Article
from urllib.parse import urlparse

from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential
from openai import OpenAI


# =========================================================
# PATHS
# =========================================================
BASE_DIR = Path("/Users/rachanakulkarni/Documents/BANDS/SEM4/Groupex3")

DATA_DIR = BASE_DIR / "Data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CACHE_DIR = DATA_DIR / "cache"
LOGS_DIR = BASE_DIR / "logs"
OUTPUTS_DIR = BASE_DIR / "Outputs"

for d in [RAW_DIR, PROCESSED_DIR, CACHE_DIR, LOGS_DIR, OUTPUTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# =========================================================
# LOGGING
# =========================================================
log_file = LOGS_DIR / "digest_agent.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger("digest-agent")


# =========================================================
# OPENAI CLIENT
# =========================================================
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("OPENAI_API_KEY not found in .env")

client = OpenAI(api_key=api_key)


# =========================================================
# CONFIG
# =========================================================
LIVE_FEEDS = [
    "https://techcrunch.com/category/artificial-intelligence/feed/",
    "https://www.artificialintelligence-news.com/feed/",
    "https://venturebeat.com/ai/feed/",
]

EMBED_CACHE_FILE = CACHE_DIR / "embedding_cache.json"
FAISS_INDEX_PATH = PROCESSED_DIR / "faiss_index.bin"
CHUNK_METADATA_PATH = PROCESSED_DIR / "chunk_metadata.json"
ARTICLES_PATH = PROCESSED_DIR / "articles.json"


# =========================================================
# GLOBALS
# =========================================================
if EMBED_CACHE_FILE.exists():
    with open(EMBED_CACHE_FILE, "r", encoding="utf-8") as f:
        embedding_cache = json.load(f)
else:
    embedding_cache = {}

logger.info(f"Embedding cache loaded with {len(embedding_cache)} entries.")

index: Optional[faiss.Index] = None
chunks: List[Dict[str, Any]] = []


# =========================================================
# FILE PARSING / LOADING
# =========================================================
def parse_article_file(file_path: Path) -> Dict[str, Any]:
    text = file_path.read_text(encoding="utf-8", errors="ignore")

    title_match = re.search(r"Title:\s*(.*)", text)
    source_match = re.search(r"Source:\s*(.*)", text)
    date_match = re.search(r"Date:\s*(.*)", text)
    url_match = re.search(r"URL:\s*(.*)", text)

    title = title_match.group(1).strip() if title_match else file_path.stem
    source = source_match.group(1).strip() if source_match else "Unknown"
    date = date_match.group(1).strip() if date_match else ""
    url = url_match.group(1).strip() if url_match else ""

    content = re.sub(r"Title:\s*.*\n", "", text)
    content = re.sub(r"Source:\s*.*\n", "", content)
    content = re.sub(r"Date:\s*.*\n", "", content)
    content = re.sub(r"URL:\s*.*\n", "", content)
    content = content.strip()

    doc_id = hashlib.md5(str(file_path).encode()).hexdigest()[:12]

    return {
        "doc_id": doc_id,
        "file_name": file_path.name,
        "title": title,
        "source": source,
        "date": date,
        "url": url,
        "content": content
    }


def load_all_raw_documents() -> List[Dict[str, Any]]:
    docs: List[Dict[str, Any]] = []

    files = list(RAW_DIR.glob("*.txt"))
    logger.info(f"Found {len(files)} raw files")

    for file_path in files:
        try:
            docs.append(parse_article_file(file_path))
        except Exception as e:
            logger.error(f"Error parsing {file_path.name}: {e}")

    return docs


def save_articles_snapshot(docs: List[Dict[str, Any]]) -> None:
    with open(ARTICLES_PATH, "w", encoding="utf-8") as f:
        json.dump(docs, f, indent=2, ensure_ascii=False)


# =========================================================
# TEXT CLEANING / CHUNKING
# =========================================================
def clean_text(text: str) -> str:
    text = re.sub(r"\r", "\n", text)
    text = re.sub(r"\n{2,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 350, overlap: int = 60) -> List[str]:
    words = text.split()
    output_chunks = []

    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        if chunk.strip():
            output_chunks.append(chunk)
        start += (chunk_size - overlap)

    return output_chunks


def build_chunks_from_docs(
    docs: List[Dict[str, Any]],
    chunk_size: int = 350,
    overlap: int = 60
) -> List[Dict[str, Any]]:
    built_chunks: List[Dict[str, Any]] = []

    for doc in docs:
        cleaned = clean_text(doc["content"])
        doc_chunks = chunk_text(cleaned, chunk_size=chunk_size, overlap=overlap)

        for i, chunk in enumerate(doc_chunks):
            built_chunks.append({
                "chunk_id": f"{doc['doc_id']}_chunk_{i}",
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "source": doc["source"],
                "date": doc["date"],
                "url": doc["url"],
                "chunk_text": chunk
            })

    return built_chunks


def save_chunk_metadata(chunk_records: List[Dict[str, Any]]) -> None:
    with open(CHUNK_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(chunk_records, f, indent=2, ensure_ascii=False)


# =========================================================
# EMBEDDINGS / CACHE
# =========================================================
def text_to_cache_key(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def save_embedding_cache() -> None:
    with open(EMBED_CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(embedding_cache, f)


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
def get_embeddings_batched(
    texts: List[str],
    model: str = "text-embedding-3-small"
) -> List[List[float]]:
    response = client.embeddings.create(
        model=model,
        input=texts
    )
    return [item.embedding for item in response.data]


def embed_texts_with_cache(texts: List[str], batch_size: int = 32) -> List[List[float]]:
    results: List[Optional[List[float]]] = [None] * len(texts)
    uncached_texts: List[str] = []

    for i, text in enumerate(texts):
        key = text_to_cache_key(text)
        if key in embedding_cache:
            results[i] = embedding_cache[key]
        else:
            uncached_texts.append(text)

    logger.info(
        f"Cached embeddings found for {len(texts) - len(uncached_texts)} / {len(texts)} texts"
    )

    for start in range(0, len(uncached_texts), batch_size):
        batch_texts = uncached_texts[start:start + batch_size]
        batch_embeddings = get_embeddings_batched(batch_texts)

        for text, emb in zip(batch_texts, batch_embeddings):
            embedding_cache[text_to_cache_key(text)] = emb

        save_embedding_cache()

    for i, text in enumerate(texts):
        results[i] = embedding_cache[text_to_cache_key(text)]

    return results  # type: ignore


def get_query_embedding(query: str) -> np.ndarray:
    emb = embed_texts_with_cache([query], batch_size=1)[0]
    return np.array([emb]).astype("float32")


# =========================================================
# FAISS BUILD / LOAD
# =========================================================
def rebuild_index_from_raw_docs(
    chunk_size: int = 350,
    overlap: int = 60
) -> Dict[str, Any]:
    global index, chunks

    docs = load_all_raw_documents()
    save_articles_snapshot(docs)

    chunks = build_chunks_from_docs(docs, chunk_size=chunk_size, overlap=overlap)
    save_chunk_metadata(chunks)

    chunk_texts = [c["chunk_text"] for c in chunks]
    chunk_embeddings = embed_texts_with_cache(chunk_texts, batch_size=32)
    chunk_embeddings_np = np.array(chunk_embeddings).astype("float32")

    dimension = chunk_embeddings_np.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(chunk_embeddings_np)

    faiss.write_index(index, str(FAISS_INDEX_PATH))

    logger.info(f"Rebuilt FAISS index with {index.ntotal} vectors")
    logger.info(f"Saved FAISS index to {FAISS_INDEX_PATH}")
    logger.info(f"Saved chunk metadata to {CHUNK_METADATA_PATH}")

    return {
        "documents_loaded": len(docs),
        "chunks_created": len(chunks),
        "vectors_indexed": int(index.ntotal)
    }


def load_faiss_and_metadata() -> None:
    global index, chunks

    if not FAISS_INDEX_PATH.exists():
        raise FileNotFoundError(f"FAISS index not found: {FAISS_INDEX_PATH}")

    if not CHUNK_METADATA_PATH.exists():
        raise FileNotFoundError(f"Chunk metadata not found: {CHUNK_METADATA_PATH}")

    index = faiss.read_index(str(FAISS_INDEX_PATH))

    with open(CHUNK_METADATA_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    logger.info(f"Loaded FAISS index with {index.ntotal} vectors")
    logger.info(f"Loaded {len(chunks)} chunk metadata records")


def is_agent_ready() -> bool:
    return index is not None and len(chunks) > 0


# =========================================================
# LIVE INGESTION
# =========================================================
def fetch_rss_articles(feed_urls: List[str], max_per_feed: int = 5) -> List[Dict[str, str]]:
    articles = []

    for feed_url in feed_urls:
        parsed = feedparser.parse(feed_url)

        for entry in parsed.entries[:max_per_feed]:
            articles.append({
                "title": entry.get("title", "").strip(),
                "url": entry.get("link", "").strip(),
                "published": entry.get("published", "").strip(),
                "source": feed_url
            })

    return articles


def resolve_final_url(url: str) -> str:
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        response = requests.get(url, headers=headers, timeout=15, allow_redirects=True)
        return response.url
    except Exception:
        return url


def extract_article_text(url: str) -> str:
    final_url = resolve_final_url(url)

    try:
        article = Article(final_url)
        article.download()
        article.parse()

        if article.text and len(article.text.split()) > 80:
            return article.text.strip()
    except Exception:
        pass

    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        response = requests.get(final_url, headers=headers, timeout=15)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        for tag in soup(["script", "style", "noscript", "header", "footer", "aside", "nav"]):
            tag.decompose()

        text = soup.get_text(separator="\n")
        text = re.sub(r"\n{2,}", "\n\n", text)
        text = re.sub(r"[ \t]+", " ", text).strip()

        if len(text.split()) > 80:
            return text
    except Exception:
        pass

    return ""


def normalize_live_article(article_meta: Dict[str, str]) -> Dict[str, Any]:
    original_url = article_meta["url"]
    final_url = resolve_final_url(original_url)
    domain = urlparse(final_url).netloc
    text = extract_article_text(final_url)

    return {
        "title": article_meta.get("title", "Untitled"),
        "source": domain,
        "date": article_meta.get("published", ""),
        "url": final_url,
        "content": text
    }


def ingest_live_articles(
    feed_urls: List[str],
    max_per_feed: int = 5,
    min_words: int = 80
) -> List[Dict[str, Any]]:
    rss_articles = fetch_rss_articles(feed_urls, max_per_feed=max_per_feed)

    live_docs = []
    seen_urls = set()

    for article_meta in rss_articles:
        url = article_meta["url"]

        if not url or url in seen_urls:
            continue

        seen_urls.add(url)

        try:
            doc = normalize_live_article(article_meta)
            word_count = len(doc["content"].split())

            logger.info(f"TITLE: {doc['title'][:100]}")
            logger.info(f"URL: {url}")
            logger.info(f"EXTRACTED WORDS: {word_count}")

            if word_count >= min_words:
                doc["doc_id"] = hashlib.md5(url.encode()).hexdigest()[:12]
                doc["file_name"] = f"{doc['doc_id']}.txt"
                live_docs.append(doc)
                logger.info("STATUS: Added")
            else:
                logger.info("STATUS: Skipped (too short)")
        except Exception as e:
            logger.error(f"Failed: {url} | {e}")

    return live_docs


def save_live_docs_to_raw(live_docs: List[Dict[str, Any]]) -> List[Path]:
    saved_files = []

    for doc in live_docs:
        file_path = RAW_DIR / doc["file_name"]

        content = f"""Title: {doc['title']}
Source: {doc['source']}
Date: {doc['date']}
URL: {doc['url']}

{doc['content']}
"""

        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)

        saved_files.append(file_path)

    return saved_files


def fetch_live_news_and_rebuild_index(
    max_per_feed: int = 3,
    min_words: int = 80,
    chunk_size: int = 350,
    overlap: int = 60
) -> Dict[str, Any]:
    live_docs = ingest_live_articles(
        LIVE_FEEDS,
        max_per_feed=max_per_feed,
        min_words=min_words
    )
    saved_files = save_live_docs_to_raw(live_docs)
    rebuild_stats = rebuild_index_from_raw_docs(chunk_size=chunk_size, overlap=overlap)

    return {
        "live_articles_found": len(live_docs),
        "live_articles_saved": len(saved_files),
        **rebuild_stats
    }


# =========================================================
# RETRIEVAL
# =========================================================
def retrieve_relevant_chunks(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    if not is_agent_ready():
        raise RuntimeError("Agent not ready. Run load_faiss_and_metadata() or rebuild_index_from_raw_docs() first.")

    query_vector = get_query_embedding(query)
    distances, indices = index.search(query_vector, top_k)  # type: ignore

    results = []
    for rank, idx in enumerate(indices[0]):
        row = chunks[idx]
        results.append({
            "rank": rank + 1,
            "distance": float(distances[0][rank]),
            "chunk_id": row["chunk_id"],
            "title": row.get("title", ""),
            "source": row.get("source", ""),
            "date": row.get("date", ""),
            "url": row.get("url", ""),
            "chunk_text": row.get("chunk_text", "")
        })

    return results


def build_context_block(retrieved_chunks: List[Dict[str, Any]]) -> str:
    blocks = []

    for i, chunk in enumerate(retrieved_chunks, start=1):
        block = f"""
[Document {i}]
Title: {chunk['title']}
Source: {chunk['source']}
Date: {chunk['date']}
URL: {chunk['url']}

Content:
{chunk['chunk_text']}
"""
        blocks.append(block.strip())

    return "\n\n".join(blocks)


# =========================================================
# PROMPTS
# =========================================================
DIGEST_SYSTEM_PROMPT = """
You are an AI Intelligence Digest Agent.

Your job is to create a concise, grounded, structured digest from retrieved AI-related content.

Rules:
1. Use only the provided context.
2. Do not invent facts.
3. Remove redundancy across similar updates.
4. Focus on what matters most.
5. Keep the digest concise and professional.
6. Output exactly in this structure:

Title:
Date:
Top Updates:
- ...
- ...
- ...

TL;DR:
- ...
- ...
- ...

Why It Matters:
- ...
- ...

Interview Takeaway:
- ...

Sources Used:
- ...
- ...
"""

JUDGE_SYSTEM_PROMPT = """
You are an evaluator for an AI digest.

Score the digest on a scale of 1 to 5 for:
- relevance
- grounding
- conciseness
- non_redundancy
- usefulness

Return valid JSON only in this format:
{
  "relevance": 0,
  "grounding": 0,
  "conciseness": 0,
  "non_redundancy": 0,
  "usefulness": 0,
  "average_score": 0.0,
  "verdict": "pass" or "fail",
  "feedback": "brief explanation"
}
"""

PLANNER_SYSTEM_PROMPT = """
You are a planning agent for an AI digest assistant.

Given a user request, extract:
1. intent
2. topic_focus
3. retrieval_query
4. output_style

Return valid JSON only in this format:
{
  "intent": "...",
  "topic_focus": ["...", "..."],
  "retrieval_query": "...",
  "output_style": "..."
}
"""


# =========================================================
# LLM STEPS
# =========================================================
@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
def generate_digest(
    user_query: str,
    retrieved_chunks: List[Dict[str, Any]],
    model: str = "gpt-5.4-mini"
) -> str:
    context_block = build_context_block(retrieved_chunks)

    user_prompt = f"""
User Request:
{user_query}

Retrieved Context:
{context_block}

Now generate the digest.
"""

    response = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": DIGEST_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ]
    )

    return response.output_text


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
def judge_digest(
    user_query: str,
    retrieved_chunks: List[Dict[str, Any]],
    digest: str,
    model: str = "gpt-5.4-nano"
) -> Dict[str, Any]:
    context_block = build_context_block(retrieved_chunks)

    user_prompt = f"""
User Query:
{user_query}

Retrieved Evidence:
{context_block}

Digest to Evaluate:
{digest}
"""

    response = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ]
    )

    text = response.output_text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        logger.warning("Judge did not return valid JSON.")
        return {
            "relevance": 0,
            "grounding": 0,
            "conciseness": 0,
            "non_redundancy": 0,
            "usefulness": 0,
            "average_score": 0.0,
            "verdict": "fail",
            "feedback": f"Invalid JSON from judge. Raw output: {text}"
        }


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
def run_planner(
    user_query: str,
    model: str = "gpt-4.1-mini"
) -> Dict[str, Any]:
    response = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
            {"role": "user", "content": user_query}
        ]
    )

    text = response.output_text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {
            "intent": "general_digest",
            "topic_focus": ["AI updates"],
            "retrieval_query": user_query,
            "output_style": "structured digest"
        }


# =========================================================
# GUARDRAILS / EVAL
# =========================================================
def validate_digest_structure(digest: str) -> Dict[str, Any]:
    required_sections = [
        "Title:",
        "Date:",
        "Top Updates:",
        "TL;DR:",
        "Why It Matters:",
        "Interview Takeaway:",
        "Sources Used:"
    ]

    missing = [section for section in required_sections if section not in digest]

    return {
        "is_valid": len(missing) == 0,
        "missing_sections": missing
    }


def build_eval_report(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    judge = result.get("judge", {})
    guardrail = result.get("guardrail", {})

    return [
        {"metric": "relevance", "value": judge.get("relevance")},
        {"metric": "grounding", "value": judge.get("grounding")},
        {"metric": "conciseness", "value": judge.get("conciseness")},
        {"metric": "non_redundancy", "value": judge.get("non_redundancy")},
        {"metric": "usefulness", "value": judge.get("usefulness")},
        {"metric": "average_score", "value": judge.get("average_score")},
        {"metric": "judge_verdict", "value": judge.get("verdict")},
        {"metric": "guardrail_valid", "value": guardrail.get("is_valid")},
        {"metric": "latency_seconds", "value": result.get("latency_seconds")},
        {"metric": "retried", "value": result.get("retried")}
    ]


def build_agent_trace(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [
        {"step": "user_query", "value": result.get("query")},
        {"step": "planner", "value": result.get("planner")},
        {"step": "retrieval", "chunks": len(result.get("retrieved_chunks", []))},
        {"step": "generation", "status": "completed"},
        {"step": "judge_score", "value": result.get("judge", {}).get("average_score")},
        {"step": "judge_verdict", "value": result.get("judge", {}).get("verdict")},
        {"step": "guardrail_valid", "value": result.get("guardrail", {}).get("is_valid")},
        {"step": "latency", "value": result.get("latency_seconds")}
    ]


# =========================================================
# MAIN PIPELINE
# =========================================================
def run_digest_pipeline_v2(
    user_query: str,
    top_k: int = 6,
    retry_threshold: float = 4.0
) -> Dict[str, Any]:
    if not is_agent_ready():
        raise RuntimeError("Agent not ready. Run load_faiss_and_metadata() or rebuild_index_from_raw_docs() first.")

    logger.info(f"Starting digest pipeline for query: {user_query}")
    start_time = time.time()

    planner = run_planner(user_query)
    logger.info(f"Planner output: {planner}")

    retrieval_query = planner.get("retrieval_query", user_query)

    retrieved = retrieve_relevant_chunks(retrieval_query, top_k=top_k)
    logger.info(f"Retrieved {len(retrieved)} chunks")

    digest = generate_digest(user_query, retrieved)
    logger.info("Digest generated")

    judge = judge_digest(user_query, retrieved, digest)
    logger.info(
        f"Judge verdict: {judge.get('verdict')} | average_score={judge.get('average_score')}"
    )

    guardrail = validate_digest_structure(digest)
    logger.info(f"Guardrail result: {guardrail}")

    retried = False

    if judge.get("average_score", 0) < retry_threshold or not guardrail["is_valid"]:
        retried = True
        logger.info("Retry triggered due to low judge score or failed guardrail")

        revised_query = f"""
Original user request: {user_query}

Planner output:
{json.dumps(planner, indent=2)}

Judge feedback:
{judge.get('feedback', '')}

Guardrail issues:
{guardrail.get('missing_sections', [])}

Please improve the digest.
"""
        digest = generate_digest(revised_query, retrieved)
        judge = judge_digest(user_query, retrieved, digest)
        guardrail = validate_digest_structure(digest)

    elapsed = round(time.time() - start_time, 2)

    return {
        "query": user_query,
        "planner": planner,
        "retrieved_chunks": retrieved,
        "digest": digest,
        "judge": judge,
        "guardrail": guardrail,
        "retried": retried,
        "latency_seconds": elapsed,
        "timestamp": datetime.now().isoformat()
    }