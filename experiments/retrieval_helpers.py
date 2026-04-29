import re


def extract_lexical_phrases(query: str) -> list[str]:
    """Extract exact-match anchors from the question for chunk fallback."""
    phrases = set()

    for match in re.findall(r"['\"]([^'\"]{3,})['\"]", query):
        phrase = match.strip()
        if phrase:
            phrases.add(phrase)

    pattern = (
        r"\b(?:[A-Z][\w'.-]*|[A-Z][a-z]+)"
        r"(?:\s+(?:[A-Z][\w'.-]*|[A-Z][a-z]+|of|the|du|de|and|by|at|in|on)){1,6}"
    )
    for match in re.finditer(pattern, query):
        phrase = match.group(0).strip(" ?.,;:!()[]{}")
        if len(phrase) >= 5:
            phrases.add(phrase)

    return sorted(phrases, key=lambda item: (-len(item), item.lower()))


async def lexical_chunk_fallback(text_chunk_store, query: str, top_k: int = 3) -> list[dict]:
    """Rescue chunks by exact lexical phrase match when semantic retrieval misses."""
    phrases = extract_lexical_phrases(query)
    if not phrases:
        return []

    chunk_map = getattr(text_chunk_store, "_data", None)
    if not isinstance(chunk_map, dict):
        keys = await text_chunk_store.all_keys()
        chunks = await text_chunk_store.get_by_ids(keys)
        chunk_map = {
            key: chunk
            for key, chunk in zip(keys, chunks)
            if chunk is not None
        }

    scored = []
    for chunk_id, chunk in chunk_map.items():
        if not isinstance(chunk, dict):
            continue
        content = chunk.get("content", "") or chunk.get("text", "")
        if not content:
            continue
        lowered = content.lower()
        score = 0.0
        hits = 0
        for phrase in phrases:
            if phrase.lower() in lowered:
                hits += 1
                score += len(phrase)
        if hits == 0:
            continue
        scored.append((score, hits, len(content), chunk_id, {**chunk, "id": chunk_id}))

    scored.sort(reverse=True)
    return [chunk for *_rest, chunk in scored[:top_k]]
