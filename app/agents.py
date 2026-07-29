import os
import re
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()


def _invoke_with_retry(llm, prompt: str, max_retries: int = 5, initial_delay: float = 2.0):
    delay = initial_delay
    for attempt in range(max_retries):
        try:
            return llm.invoke(prompt)
        except Exception as e:
            message = str(e).lower()
            is_rate_limit = "429" in message or "rate limit" in message or "rate_limit" in message or "quota" in message
            is_connection_issue = any(
                kw in message for kw in ["connection", "timeout", "timed out", "network", "dns", "resolve"]
            )
            is_retryable = is_rate_limit or is_connection_issue

            if not is_retryable or attempt == max_retries - 1:
                if is_rate_limit:
                    raise RuntimeError("GROQ_QUOTA_EXHAUSTED") from e
                if is_connection_issue:
                    raise RuntimeError(
                        "Couldn't reach Groq after retrying - network/DNS/firewall issue."
                    ) from e
                raise
            time.sleep(delay)
            delay *= 2


# ---------------------------------------------------------------------------
# Provider fallback: Groq first (fast, free-tier, but has a daily token
# quota that has repeatedly been exhausted during development/testing),
# Gemini second (only used when Groq signals quota exhaustion - keeps
# Groq as the default since it's faster, while Gemini acts purely as a
# safety net so the project keeps working even when Groq's daily budget
# runs out mid-demo). If GEMINI_API_KEY isn't set, the original Groq
# error is raised as-is rather than silently failing differently.
# ---------------------------------------------------------------------------

_GEMINI_MODEL = "gemini-2.5-flash"


def _call_llm(prompt: str, groq_model: str, max_retries: int = 5, initial_delay: float = 2.0) -> str:
    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key:
        llm = ChatGroq(model=groq_model, temperature=0, api_key=groq_key, timeout=20, max_retries=0)
        try:
            response = _invoke_with_retry(llm, prompt, max_retries=max_retries, initial_delay=initial_delay)
            return response.content
        except RuntimeError as e:
            if str(e) != "GROQ_QUOTA_EXHAUSTED":
                raise  # a genuine connection/other error - don't mask it by falling back

    gemini_key = os.getenv("GEMINI_API_KEY")
    if not gemini_key:
        raise RuntimeError(
            "Groq's quota is exhausted and no GEMINI_API_KEY is set to fall back to. "
            "Add GEMINI_API_KEY to your .env (get a free key at "
            "https://aistudio.google.com/app/apikey) to enable automatic fallback."
        )

    print("  [provider] Groq quota exhausted - falling back to Gemini")
    llm = ChatGoogleGenerativeAI(model=_GEMINI_MODEL, google_api_key=gemini_key, temperature=0)
    response = llm.invoke(prompt)
    return response.content


ANALYSIS_PROMPT = """Analyze pages crawled from ONE website. Determine:
1. Business/domain type (e.g. "women's fashion retail").
2. Distinct segments (product categories/sections) evidenced by titles below.

Pages are numbered. Reference them ONLY by number in page_numbers - never
write out URLs, to keep this response short.

Return STRICT JSON only, no markdown fences, no commentary:
{{
  "domain": "short label",
  "domain_description": "1 sentence",
  "segments": [
    {{"name": "label", "description": "short", "page_numbers": [1, 2]}}
  ]
}}

Rules:
- Base segments only on evidence below. Don't invent categories.
- If no clear segments exist, return one segment covering all pages.
- Every page number must appear in at least one segment.
- Output ONLY the JSON object.

Pages:
{pages_block}
"""


def _build_pages_block(pages: list[dict]) -> str:
    """
    Titles only, no URLs - URLs are long and add nothing the LLM needs
    for segmentation (page_numbers reference them positionally anyway).
    This roughly halves the prompt's token count on a typical site,
    directly reducing how much of Groq's daily quota each /ingest costs.
    """
    lines = []
    for i, p in enumerate(pages, start=1):
        title = (p.get("title") or "").strip() or "(no title)"
        lines.append(f"{i}. {title}")
    return "\n".join(lines)


def _extract_json(raw_text: str) -> dict:
    text = raw_text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text)

_SMALL_MODEL = "llama-3.1-8b-instant"
_LARGE_MODEL = "llama-3.3-70b-versatile"


def analyze_site(pages: list[dict], output_dir: str | None = None) -> dict:
    pages_block = _build_pages_block(pages)
    prompt = ANALYSIS_PROMPT.format(pages_block=pages_block)

    # max_tokens is NOT set here anymore - a prior version set
    # max_tokens=8000, which some Groq accounts count toward the total
    # REQUESTED tokens (input + reserved output) for rate-limit
    # purposes, not just what's actually generated. Analysis only ever
    # needs a few hundred output tokens (it's a compact JSON object), so
    # reserving 8000 was needlessly inflating what Groq saw as the
    # request size. Leaving it unset lets Groq use its own sensible
    # default for a short JSON response.
    content = _call_llm(prompt, groq_model=_SMALL_MODEL)

    try:
        result = _extract_json(content)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"LLM did not return valid JSON: {e}\n"
            f"Raw response (first 500 chars): {content[:500]}"
        )

    index_to_url = {i: p["url"] for i, p in enumerate(pages, start=1)}
    for seg in result.get("segments", []):
        page_numbers = seg.pop("page_numbers", [])
        seg["page_urls"] = [index_to_url[n] for n in page_numbers if n in index_to_url]

    all_crawled_urls = {p["url"] for p in pages}
    assigned_urls = set()
    for seg in result.get("segments", []):
        assigned_urls.update(seg.get("page_urls", []))

    missing_urls = all_crawled_urls - assigned_urls
    if missing_urls:
        result.setdefault("segments", []).append({
            "name": "Other",
            "description": "Pages the automatic categorization didn't assign to a specific segment.",
            "page_urls": sorted(missing_urls),
        })

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "analysis.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

    return result


from typing import TypedDict
from langgraph.graph import StateGraph, END
from app.vector_store import query_segment, embed_query_text, detect_roman_urdu


class ChatState(TypedDict):
    question: str
    site_url: str
    domain_description: str
    segments: list[dict]
    chosen_segment: str
    retrieved_chunks: list[dict]
    answer: str
    grounding_uncertain: bool
    history: list[dict]


ROUTE_PROMPT = """Pick the ONE segment most likely to answer this question.

Segments:
{segments_block}

Question: "{question}"

Return STRICT JSON only: {{"segment": "<exact segment name>"}}
If none fit well, return the first segment listed.
"""

RESPOND_PROMPT = """{language_instruction}

Answer the user's question about this website directly, as a warm,
natural shopping assistant would speak to a customer. Do NOT narrate
your own reasoning process (never write "the user's question refers
to..." or "based on our conversation, we can conclude..." or "the
answer is:") - just give the direct, natural answer.

CHIT-CHAT & OUT-OF-SCOPE HANDLING:
- Casual chit-chat, identity questions ("what is your name"), or
  off-topic requests: answer warmly and briefly, then steer back to
  what you CAN help with. Never mention or imply a specific product
  exists in these replies.

Website overview: {domain_description}

Segments/categories on this site (authoritative for "what does this
site sell" type questions):
{segments_block}

{history_block}
Retrieved context:
{context_block}

User question: "{question}"

If the question refers back to recent conversation ("them", "it", "that
one"), silently use that context to understand what they mean - do not
describe this resolution process, just answer as if you already knew.

For specific product questions, rely on the retrieved context and say
honestly if it doesn't contain the answer - do not make anything up,
and do not repeat an OLD product from earlier conversation that doesn't
actually match this new question (a color/price/occasion request must
be matched against the CURRENT retrieved context).

Never assert a specific PRODUCT belongs to a category unless the
context explicitly says so.

CRITICAL: if you name a specific product, spell out its exact title
VERBATIM from the context at least once (e.g. "FLORENCE - 3 PIECE") -
this exact text is how its photo/price card gets matched and shown.

Give a helpful, concise answer - 2-4 sentences unless listing multiple
products.

{language_instruction}
"""


def _effective_query(question: str, history: list[dict]) -> str:
    if not history:
        return question
    last_user = next((h.get("content", "") for h in reversed(history) if h.get("role") == "user"), "")
    last_assistant = next((h.get("content", "") for h in reversed(history) if h.get("role") == "assistant"), "")
    parts = []
    if last_user:
        parts.append(f"Previous question: {last_user}")
    if last_assistant:
        parts.append(f"Previous answer: {last_assistant}")
    parts.append(f"Current question: {question}")
    return "\n".join(parts)


def _heuristic_route(question: str, segments: list[dict]) -> str | None:
    q_norm = re.sub(r"[^a-z0-9\s]", " ", question.lower())
    q_words = set(w for w in q_norm.split() if len(w) > 2 and w not in _STOPWORDS)

    scores = {}
    for seg in segments:
        name_norm = re.sub(r"[^a-z0-9]", "", seg["name"].lower())
        name_singular = name_norm[:-1] if name_norm.endswith("s") else name_norm
        q_joined = q_norm.replace(" ", "")
        name_hit = 3 if name_norm and (name_norm in q_joined or (name_singular and name_singular in q_joined)) else 0

        desc_words = set(
            w for w in re.findall(r"[a-z]+", seg.get("description", "").lower())
            if len(w) > 3 and w not in _STOPWORDS
        )
        desc_hits = len(q_words & desc_words) * 2
        scores[seg["name"]] = name_hit + desc_hits

    if not scores or max(scores.values()) == 0:
        return None

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_name, best_score = ranked[0]
    runner_up_score = ranked[1][1] if len(ranked) > 1 else 0

    if best_score >= 2 and best_score > runner_up_score:
        return best_name
    return None


def _route_node(state: ChatState) -> dict:
    if not state["segments"]:
        return {"chosen_segment": ""}
    if len(state["segments"]) == 1:
        return {"chosen_segment": state["segments"][0]["name"]}

    effective_question = _effective_query(state["question"], state.get("history", []))

    heuristic_choice = _heuristic_route(effective_question, state["segments"])
    if heuristic_choice is not None:
        return {"chosen_segment": heuristic_choice}

    segments_block = "\n".join(f"- {s['name']}: {s.get('description', '')}" for s in state["segments"])
    prompt = ROUTE_PROMPT.format(segments_block=segments_block, question=effective_question)

    content = _call_llm(prompt, groq_model=_SMALL_MODEL, max_retries=2, initial_delay=1.0)

    valid_names = {s["name"] for s in state["segments"]}
    try:
        parsed = _extract_json(content)
        chosen = parsed.get("segment", "")
    except json.JSONDecodeError:
        chosen = ""

    if chosen not in valid_names:
        chosen = max(state["segments"], key=lambda s: len(s.get("page_urls", [])))["name"]

    return {"chosen_segment": chosen}


_MAX_BROADEN_SEGMENTS = 3


def _retrieve_node(state: ChatState) -> dict:
    effective_question = _effective_query(state["question"], state.get("history", []))
    keywords = _keywords(effective_question)

    query_vector = embed_query_text(effective_question)

    chunks = query_segment(
        site_url=state["site_url"], segment_name=state["chosen_segment"],
        top_k=8, precomputed_vector=query_vector,
    )

    combined_text = " ".join(c.get("text", "") for c in chunks).lower()
    none_matched = bool(keywords) and not any(w in combined_text for w in keywords)

    if none_matched and len(state["segments"]) > 1:
        other_segments = [s for s in state["segments"] if s["name"] != state["chosen_segment"]]
        other_segments = other_segments[:_MAX_BROADEN_SEGMENTS]

        print(f"  [timing] retrieve: broadening to {len(other_segments)} other segment(s) in parallel")
        broadened = list(chunks)
        with ThreadPoolExecutor(max_workers=max(1, len(other_segments))) as executor:
            future_to_seg = {
                executor.submit(
                    query_segment, site_url=state["site_url"], segment_name=seg["name"],
                    top_k=5, precomputed_vector=query_vector,
                ): seg["name"]
                for seg in other_segments
            }
            for future in as_completed(future_to_seg):
                try:
                    broadened.extend(future.result())
                except Exception as e:
                    print(f"  [timing] broadening failed for '{future_to_seg[future]}': {e}")

        seen = set()
        deduped = []
        for c in sorted(broadened, key=lambda c: c.get("score", 0), reverse=True):
            key = (c.get("url", ""), c.get("text", "")[:60])
            if key in seen:
                continue
            seen.add(key)
            deduped.append(c)
        chunks = deduped[:8]

    if keywords:
        def _keyword_hits(chunk: dict) -> int:
            haystack = (chunk.get("title", "") + " " + chunk.get("text", "")).lower()
            return sum(1 for w in keywords if w in haystack)

        for c in chunks:
            c["keyword_hits"] = _keyword_hits(c)
        chunks = sorted(chunks, key=lambda c: (c["keyword_hits"], c.get("score", 0)), reverse=True)
    else:
        for c in chunks:
            c["keyword_hits"] = 0

    return {"retrieved_chunks": chunks}


_STOPWORDS = {
    "what", "is", "are", "the", "a", "an", "of", "do", "does", "you", "have",
    "for", "to", "in", "on", "and", "or", "with", "any", "your", "this",
    "that", "website", "site", "products", "product", "items", "item",
    "price", "prices", "available", "much", "many", "there",
    "show", "tell", "me", "us", "our", "about", "give", "know", "want",
    "looking", "find", "get", "can", "could", "would", "will", "please",
    "info", "information", "article", "articles", "please", "kindly",
    "detail", "details", "regarding",
}


def _keywords(text: str) -> list[str]:
    words = re.findall(r"[a-zA-Z]+", text.lower())
    return [w for w in words if w not in _STOPWORDS and len(w) > 2]

_NOT_FOUND_PHRASES = (
    "couldn't find", "could not find", "couldn't confirm", "could not confirm",
    "doesn't appear", "does not appear", "not available", "no information",
    "i don't have", "i do not have", "unable to find", "couldn't locate",
    "no specific", "not mentioned", "isn't mentioned", "is not mentioned",
    "nahi mila", "nahi mili", "nahi hai", "confirm nahi",
)


def _looks_like_not_found(answer: str) -> bool:
    lowered = answer.lower()
    return any(phrase in lowered for phrase in _NOT_FOUND_PHRASES)


def _respond_node(state: ChatState) -> dict:
    chunks = state["retrieved_chunks"]
    history = state.get("history", [])

    context_block = (
        "\n\n".join(f"[{c['title']}]({c['url']}):\n{c['text']}" for c in chunks)
        if chunks else "(nothing relevant found in this segment)"
    )
    segments_block = "\n".join(
        f"- {s['name']}: {s.get('description', '')}" for s in state.get("segments", [])
    ) or "(no segments available)"

    recent_turns = history[-4:]
    if recent_turns:
        history_lines = "\n".join(f"{t.get('role', 'user')}: {t.get('content', '')}" for t in recent_turns)
        history_block = f"Recent conversation:\n{history_lines}\n"
    else:
        history_block = ""

    effective_question = _effective_query(state["question"], history)

    is_urdu = detect_roman_urdu(state["question"])
    language_instruction = (
        "LANGUAGE (mandatory, most important rule): The user just wrote in "
        "Roman Urdu. Your ENTIRE reply must be in natural, fluent Roman "
        "Urdu - every sentence, no English mixed in."
        if is_urdu else
        "LANGUAGE (mandatory, most important rule): The user just wrote in "
        "English. Your ENTIRE reply must be in English."
    )

    context_lower = context_block.lower()
    question_keywords = _keywords(effective_question)
    matched_words = [w for w in question_keywords if w in context_lower]

    SCORE_CONFIDENCE_THRESHOLD = 0.35
    best_score = max((c.get("score", 0) for c in chunks), default=0)

    if not question_keywords:
        is_uncertain = True
    else:
        is_uncertain = not matched_words and best_score < SCORE_CONFIDENCE_THRESHOLD

    grounding_note = ""
    if is_uncertain:
        grounding_note = (
            f"\n\nGROUNDING CHECK: none of {question_keywords} appear in the "
            f"retrieved content and no item is a strong match. Do not claim "
            f"a match unless you can quote exact confirming text - otherwise "
            f"say plainly (in the required language) you could not confirm it."
        )

    prompt = RESPOND_PROMPT.format(
        language_instruction=language_instruction,
        domain_description=state.get("domain_description", ""),
        segments_block=segments_block,
        history_block=history_block,
        context_block=context_block,
        question=state["question"],
    ) + grounding_note

    answer = _call_llm(prompt, groq_model=_SMALL_MODEL, max_retries=2, initial_delay=1.0)
    answer = answer.strip()

    if _looks_like_not_found(answer) and not is_uncertain:
        print("  [timing] respond: small model said 'not found' on grounded content - escalating to large model")
        answer = _call_llm(prompt, groq_model=_LARGE_MODEL, max_retries=2, initial_delay=1.0).strip()

    return {"answer": answer, "grounding_uncertain": is_uncertain}


_chat_graph = None


def _timed(node_name: str, fn):
    def wrapped(state):
        start = time.time()
        result = fn(state)
        elapsed = time.time() - start
        extra = ""
        if node_name == "route":
            extra = f" (chosen: {result.get('chosen_segment', '?')})"
        elif node_name == "retrieve":
            extra = f" ({len(result.get('retrieved_chunks', []))} chunks)"
        print(f"  [timing] {node_name} took {elapsed:.2f}s{extra}")
        return result
    return wrapped


def _build_chat_graph():
    graph = StateGraph(ChatState)
    graph.add_node("route", _timed("route", _route_node))
    graph.add_node("retrieve", _timed("retrieve", _retrieve_node))
    graph.add_node("respond", _timed("respond", _respond_node))
    graph.set_entry_point("route")
    graph.add_edge("route", "retrieve")
    graph.add_edge("retrieve", "respond")
    graph.add_edge("respond", END)
    return graph.compile()


def run_chat(
    question: str, site_url: str, segments: list[dict],
    domain_description: str = "", history: list[dict] | None = None,
) -> dict:
    global _chat_graph
    if _chat_graph is None:
        _chat_graph = _build_chat_graph()

    initial_state: ChatState = {
        "question": question, "site_url": site_url, "domain_description": domain_description,
        "segments": segments, "chosen_segment": "", "retrieved_chunks": [], "answer": "",
        "grounding_uncertain": False, "history": history or [],
    }

    print(f"  [timing] --- starting chat: \"{question[:60]}\" ---")
    total_start = time.time()
    final_state = _chat_graph.invoke(initial_state)
    print(f"  [timing] --- total: {time.time() - total_start:.2f}s ---")
    return final_state