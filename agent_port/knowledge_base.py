import math
from dataclasses import dataclass
from ssl import SSLCertVerificationError
from sys import platform
from urllib.error import URLError
from urllib.parse import urlsplit

from .http import ApiError, post_json_with_windows_tls, request_json
from .llm import configured_model


CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 3
EMBEDDING_BATCH_SIZE = 64


@dataclass(frozen=True)
class SearchHit:
    index: int
    text: str
    similarity: float


def fixed_length_chunking(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    if chunk_size == 0:
        return []
    if not 0 <= overlap < chunk_size:
        raise ValueError('切片长度必须大于重叠长度。')
    chunks = []
    for start in range(0, len(text), chunk_size - overlap):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk)
        if end >= len(text):
            break
    return chunks


def embed_texts(client, texts):
    if not texts:
        return []
    model, base_url, headers = configured_model(client, 'EMBEDDING')
    url = f'{base_url}/embeddings'
    vectors = []
    use_windows_tls = False
    for offset in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch = texts[offset:offset + EMBEDDING_BATCH_SIZE]
        body = {'model': model, 'input': batch}
        if not use_windows_tls:
            try:
                response = request_json(url, method='POST', headers=headers, body=body, attempts=3)
            except ApiError as exc:
                cause = exc.__cause__
                if (platform != 'win32' or urlsplit(url).scheme != 'https'
                        or not isinstance(cause, URLError) or not isinstance(cause.reason, SSLCertVerificationError)):
                    raise
                use_windows_tls = True
        if use_windows_tls:
            response = post_json_with_windows_tls(url, headers=headers, body=body)
        if not isinstance(response, dict) or not isinstance(response.get('data'), list):
            raise ApiError('Embedding API 缺少向量数据。')
        data = sorted(response['data'], key=lambda item: item['index'])
        if [item['index'] for item in data] != list(range(len(batch))):
            raise ApiError('Embedding API 的向量索引与输入不匹配。')
        vectors.extend(item['embedding'] for item in data)
    if any(not isinstance(vector, list) or not vector or
           any(type(value) not in (int, float) or not math.isfinite(value) for value in vector)
           for vector in vectors):
        raise ApiError('Embedding API 返回了无效向量。')
    return vectors


def cosine_similarity(left, right):
    if len(left) != len(right):
        raise ValueError('向量维度不一致。')
    norm_left = math.hypot(*left)
    norm_right = math.hypot(*right)
    if not norm_left or not norm_right:
        return 0.0
    return sum((x / norm_left) * (y / norm_right) for x, y in zip(left, right))


def vector_search(query, chunks, embed, top_k=TOP_K):
    if top_k < 0:
        raise ValueError('top_k 不能为负数。')
    if not chunks or not top_k:
        return []
    vectors = embed([query, *chunks])
    if len(vectors) != len(chunks) + 1:
        raise ApiError('向量数量与待检索文本不匹配。')
    query_vector = vectors[0]
    ranked = [SearchHit(index, chunk, cosine_similarity(query_vector, vector))
              for index, (chunk, vector) in enumerate(zip(chunks, vectors[1:]))]
    return sorted(ranked, key=lambda hit: hit.similarity, reverse=True)[:top_k]


def rank_web_results(query, results, embed, top_k=TOP_K):
    passages = [(row, chunk) for row in results for chunk in fixed_length_chunking(row['content'])]
    hits = vector_search(query, [f"{row['title']}\n{chunk}" for row, chunk in passages], embed, top_k)
    return [{'title': passages[hit.index][0]['title'], 'url': passages[hit.index][0]['url'],
             'content': passages[hit.index][1], 'similarity': hit.similarity} for hit in hits]
