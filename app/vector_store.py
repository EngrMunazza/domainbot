"""
DomainBot - Vector store: Stage 3, segmented RAG ingestion.

NAMESPACE STRATEGY: ONE Pinecone namespace per WEBSITE (not per segment).
Segmentation is achieved via metadata (each chunk records its segment
name) and query_segment() filters by that metadata within the site's
single namespace.
"""

import os
import re
import json
import time

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()


def _retry_network_call(fn, *args, max_retries=5, initial_delay=2.0, **kwargs):
    delay = initial_delay
    for attempt in range(max_retries):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            message = str(e).lower()
            is_transient = any(
                kw in message for kw in
                ["connection", "timeout", "timed out", "network", "dns", "resolve", "getaddrinfo"]
            )
            if not is_transient or attempt == max_retries - 1:
                if is_transient:
                    raise RuntimeError(
                        "Couldn't reach the vector database after retrying - this "
                        "usually means a network/DNS/firewall issue on this machine "
                        "(not a code bug). Check your internet connection and try again."
                    ) from e
                raise
            time.sleep(delay)
            delay *= 2

INDEX_NAME = "domainbot"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

_embeddings = None


def _get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return _embeddings


def embed_query_text(query_text: str) -> list[float]:
    embeddings_model = _get_embeddings()
    return _retry_network_call(embeddings_model.embed_query, query_text, max_retries=4, initial_delay=1.5)


def _get_pinecone_client() -> Pinecone:
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "PINECONE_API_KEY is not set. Add it to your .env file - "
            "get a free key at https://app.pinecone.io"
        )
    return Pinecone(api_key=api_key)


def _ensure_index_exists(pc: Pinecone):
    existing = [idx["name"] for idx in pc.list_indexes()]
    if INDEX_NAME not in existing:
        pc.create_index(
            name=INDEX_NAME,
            dimension=EMBEDDING_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    return slug or "unknown"


def _site_namespace(site_url: str) -> str:
    return _slugify(re.sub(r"^https?://", "", site_url).rstrip("/"))


def ingest_segments(site_url: str, segments: list[dict], output_dir: str) -> dict:
    pages_path = os.path.join(output_dir, "pages.json")
    if not os.path.exists(pages_path):
        raise FileNotFoundError(
            f"{pages_path} not found - run the crawler (Stage 1) before ingestion."
        )

    with open(pages_path, "r", encoding="utf-8") as f:
        pages = json.load(f)

    url_to_content = {p["url"]: p.get("content", "") for p in pages}
    url_to_images = {p["url"]: p.get("images", []) for p in pages}

    namespace = _site_namespace(site_url)

    pc = _get_pinecone_client()
    _ensure_index_exists(pc)
    index = pc.Index(INDEX_NAME)

    embeddings_model = _get_embeddings()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)

    summary = {}

    try:
        _retry_network_call(index.delete, delete_all=True, namespace=namespace)
    except Exception:
        pass

    for segment in segments:
        segment_name = segment.get("name", "unknown")

        chunk_texts = []
        chunk_metadata = []
        for url in segment.get("page_urls", []):
            content = url_to_content.get(url)
            if not content:
                continue
            page_title = next((p.get("title", "") for p in pages if p["url"] == url), "")
            page_images = url_to_images.get(url, [])
            for chunk in splitter.split_text(content):
                chunk_texts.append(chunk)
                chunk_metadata.append({
                    "url": url,
                    "title": page_title,
                    "segment": segment_name,
                    "text": chunk,
                    "images": page_images,
                })

        summary_key = f"{namespace}::{_slugify(segment_name)}"
        if not chunk_texts:
            summary[summary_key] = 0
            continue

        vectors = _retry_network_call(embeddings_model.embed_documents, chunk_texts)

        segment_slug = _slugify(segment_name)
        to_upsert = [
            {
                "id": f"{namespace}__{segment_slug}-{i}",
                "values": vector,
                "metadata": metadata,
            }
            for i, (vector, metadata) in enumerate(zip(vectors, chunk_metadata))
        ]

        for i in range(0, len(to_upsert), 100):
            _retry_network_call(index.upsert, vectors=to_upsert[i:i + 100], namespace=namespace, timeout=15)

        summary[summary_key] = len(to_upsert)

    return summary


def query_segment(
    site_url: str,
    segment_name: str,
    query_text: str = "",
    top_k: int = 5,
    precomputed_vector: list[float] | None = None,
) -> list[dict]:
    namespace = _site_namespace(site_url)

    pc = _get_pinecone_client()
    index = pc.Index(INDEX_NAME)

    query_vector = precomputed_vector if precomputed_vector is not None else embed_query_text(query_text)

    results = _retry_network_call(
        index.query,
        vector=query_vector,
        top_k=top_k,
        namespace=namespace,
        include_metadata=True,
        filter={"segment": {"$eq": segment_name}},
        timeout=15,
        max_retries=4,
        initial_delay=1.5,
    )

    return [
        {
            "url": match["metadata"].get("url", ""),
            "title": match["metadata"].get("title", ""),
            "text": match["metadata"].get("text", ""),
            "images": match["metadata"].get("images", []),
            "score": match["score"],
        }
        for match in results.get("matches", [])
    ]


def delete_site_data(site_url: str) -> None:
    namespace = _site_namespace(site_url)
    pc = _get_pinecone_client()
    index = pc.Index(INDEX_NAME)
    _retry_network_call(index.delete, delete_all=True, namespace=namespace)


# ---------------------------------------------------------------------------
# Language detection - Roman Urdu vs English. Centralized here so every
# response path uses the exact same detection and stays consistent.
# ---------------------------------------------------------------------------

_ROMAN_URDU_WORDS = {
    "kya", "kaise", "kaisay", "hai", "hain", "ha", "hian", "hei", "mujhe", "mujhy", "mjhe", "mjhy",
    "mein", "me", "btao", "batao", "chahye", "chahiye", "chahiya", "salam", "assalam", "aoa",
    "bhi", "ko", "ka", "ki", "ke", "aur", "pe", "pehly", "pehle",
    "konsa", "konsi", "kon", "dikhao", "dikhaye", "dikhayen", "karo", "krun", "kren", "hun",
    "bolo", "bolen", "shukriya", "bhai", "ap", "aap", "apka", "aapka",
    "karna", "krna", "pata", "pta", "ye", "yeh", "wo", "woh", "hy",
    "kitni", "kitna", "sy", "se", "wali", "wala", "walay", "esa", "aisa", "istarah",
    "mera", "meri", "mery", "jora", "pyara", "pyari", "pyra", "chhaiye", "hei",
}


def detect_roman_urdu(text: str) -> bool:
    words = re.findall(r"[a-zA-Z]+", text.lower())
    hits = sum(1 for w in words if w in _ROMAN_URDU_WORDS)
    return hits >= 2


# ---------------------------------------------------------------------------
# Off-topic / chit-chat detection.
#
# Keyword list expanded after live testing showed real gaps: "mery bht
# headache hai" wasn't caught (only "dard"/"pain" existed, not
# "headache"/"sar"), which sent a genuinely off-topic message through
# the full RAG pipeline where the weaker model hallucinated an unrelated
# old product ("LOVE STRUCK") back into the answer.
# ---------------------------------------------------------------------------

_PRODUCT_INTENT_WORDS = {
    "dress", "dresses", "kapde", "kapray", "kapra", "suit", "suits",
    "cloth", "clothes", "clothing", "outfit", "outfits", "wear",
    "product", "products", "item", "items", "shirt", "shirts",
    "kurta", "kurti", "dupatta", "collection", "article", "jora",
}

_OFFTOPIC_HINTS = {
    "pizza", "burger", "khana", "bhookh", "hungry", "food",
    "dard", "pain", "bimar", "tabiyat", "doctor", "hospital", "sick",
    "headache", "heaDACHE", "sardard", "sar", "migraine", "fever", "bukhar",
    "mausam", "weather", "garmi", "sardi", "barish", "rain", "raining",
    "umrah", "hajj", "vacation", "holiday",
    "sad", "udaas", "bore", "boring", "movie", "film", "song", "music",
}


def detect_offtopic_signal(question: str) -> bool:
    q = question.lower()
    words = set(re.findall(r"[a-zA-Z]+", q))
    if words & _PRODUCT_INTENT_WORDS:
        return False
    return bool(words & _OFFTOPIC_HINTS)


_SHORT_FOLLOWUP_MAX_WORDS = 6


def enrich_short_followup(question: str, history: list[dict] | None) -> str:
    if not history:
        return question

    word_count = len(re.findall(r"[a-zA-Z]+", question.lower()))
    if word_count > _SHORT_FOLLOWUP_MAX_WORDS:
        return question

    last_user_msg = next(
        (turn.get("content", "") for turn in reversed(history) if turn.get("role") == "user"),
        "",
    )
    if not last_user_msg:
        return question

    return f"{last_user_msg} {question}"


# ---------------------------------------------------------------------------
# Deterministic price/filter/collection/SKU/category/about-site query
# handling.
# ---------------------------------------------------------------------------

_UNDER_WORDS = r"\b(under|below|less than|cheaper than|upto|up to|within|max|kam|km|se kam|sy km)\b"
_OVER_WORDS = r"\b(over|above|more than|greater than|min|zyada|ziada|se zyada|sy zyada)\b"
_CHEAPEST_WORDS = r"\b(starting price|cheapest|lowest price|minimum price|min price|starting from|sabse sasta|sab se sasta)\b"
_RANGE_WORDS = r"\b(price range|highest price|most expensive|max price|maximum price)\b"
_CURRENCY_WORDS = r"\b(rupees|rs|pkr)\b"

_NUMBER_PATTERN = re.compile(r"(\d[\d,]*)")

_GENDER_HINTS = {
    "women": ["women", "women's", "womens", "ladies", "female", "females"],
    "kids": ["kids", "kid's", "children", "girls", "boys", "baby"],
    "men": ["men", "men's", "mens", "male", "males"],
}


def _extract_number(question_lower: str) -> float | None:
    match = _NUMBER_PATTERN.search(question_lower)
    if not match:
        return None
    try:
        return float(match.group(1).replace(",", ""))
    except ValueError:
        return None


def detect_price_intent(question: str) -> dict | None:
    q = question.lower()
    number = _extract_number(q)

    if re.search(_UNDER_WORDS, q) and number is not None:
        return {"type": "under", "value": number}
    if re.search(_OVER_WORDS, q) and number is not None:
        return {"type": "over", "value": number}
    if re.search(_CHEAPEST_WORDS, q):
        return {"type": "cheapest"}
    if re.search(_RANGE_WORDS, q):
        return {"type": "range"}
    if number is not None and re.search(_CURRENCY_WORDS, q):
        return {"type": "ambiguous", "value": number}
    return None


def detect_gender_filter(question: str) -> str | None:
    q = question.lower()
    for tag, hints in _GENDER_HINTS.items():
        for hint in hints:
            if re.search(rf"\b{re.escape(hint)}\b", q):
                return tag
    return None


def load_products_catalog(output_dir: str) -> list[dict]:
    path = os.path.join(output_dir, "products_index.json")
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def catalog_entry_to_product(entry: dict) -> dict:
    """
    Converts a products_index.json-style catalog entry into the
    {title, price, url, image_url, images} shape the frontend renders.
    "images" (plural, full list) is included alongside "image_url"
    (singular, first image) so the frontend can show a full photo
    gallery when exactly ONE product is being shown, and a compact
    one-photo-per-card grid when SEVERAL products are shown - per the
    explicit requirement that a single-product answer should show that
    product's multiple angles, not just one photo.
    """
    images = entry.get("images") or []
    return {
        "title": entry.get("title", ""),
        "price": entry.get("price"),
        "url": entry.get("url", ""),
        "image_url": images[0] if images else None,
        "images": images,
    }


def answer_price_query(intent: dict, catalog: list[dict], gender_filter: str | None = None, lang: str = "en") -> dict:
    ur = lang == "ur"
    pool = catalog
    gender_note = ""
    gender_fallback_note = ""
    if gender_filter:
        gender_matched = [p for p in catalog if gender_filter in p.get("gender_tags", [])]
        if gender_matched:
            pool = gender_matched
            gender_note = f" ({gender_filter} ke items)" if ur else f" ({gender_filter}'s items)"
        else:
            gender_fallback_note = (
                f" (Wazahat: crawled data se yeh yaqeeni tor par pata nahi chal saka ke kaunse "
                f"items khaas tor par {gender_filter} ke hain, isliye is filter ke bagair sab "
                f"products shamil hain.)"
                if ur else
                f" (Note: I couldn't reliably tell which items are specifically "
                f"{gender_filter}'s from the crawled data, so this includes all "
                f"products regardless of that filter.)"
            )

    if not pool:
        scope = "is filter se" if (ur and gender_filter) else ("crawled catalog mein" if ur else
                ("matching that filter" if gender_filter else "in the crawled catalog"))
        text = (
            f"Mujhe {scope} koi products nahi mile jinki price check ho sake - agar yeh "
            f"category poori tarah crawl nahi hui to zyada max_pages ke sath dobara crawl "
            f"karna faaydemand ho sakta hai."
            if ur else
            f"I couldn't find any products {scope} to check prices for - "
            f"the site may need a fresh crawl with a higher page limit if "
            f"this category wasn't fully covered."
        )
        return {"text": text, "images": [], "sources": [], "products": []}

    def _format_matches(matches: list[dict], intro: str) -> dict:
        matches = sorted(matches, key=lambda p: p["price"])
        lines = [f"{m['title']} - Rs.{m['price']:,.0f}" for m in matches[:10]]
        text = intro
        if lines:
            text += "\n" + "\n".join(f"- {line}" for line in lines)
            if len(matches) > 10:
                extra = f"\n...aur {len(matches) - 10} aur." if ur else f"\n...and {len(matches) - 10} more."
                text += extra
        images = [img for m in matches[:6] for img in m.get("images", [])][:6]
        sources = [{"url": m["url"], "title": m["title"]} for m in matches[:10]]
        products = [catalog_entry_to_product(m) for m in matches[:6]]
        return {"text": text, "images": images, "sources": sources, "products": products}

    if intent["type"] == "under":
        matches = [p for p in pool if p["price"] <= intent["value"]]
        if not matches:
            text = (
                f"Mujhe{gender_note} Rs.{intent['value']:,.0f} ya us se kam price mein koi "
                f"product nahi mila crawled catalog mein."
                if ur else
                f"I couldn't find any products{gender_note} priced at or under "
                f"Rs.{intent['value']:,.0f} in the crawled catalog."
            )
            result = {"text": text, "images": [], "sources": [], "products": []}
        else:
            intro = (
                f"Yeh rahe products{gender_note} jo Rs.{intent['value']:,.0f} se kam mein hain:"
                if ur else
                f"Here are products{gender_note} under Rs.{intent['value']:,.0f}:"
            )
            result = _format_matches(matches, intro)

    elif intent["type"] == "over":
        matches = [p for p in pool if p["price"] >= intent["value"]]
        if not matches:
            text = (
                f"Mujhe{gender_note} Rs.{intent['value']:,.0f} ya us se zyada price mein koi "
                f"product nahi mila crawled catalog mein."
                if ur else
                f"I couldn't find any products{gender_note} priced at or over "
                f"Rs.{intent['value']:,.0f} in the crawled catalog."
            )
            result = {"text": text, "images": [], "sources": [], "products": []}
        else:
            intro = (
                f"Yeh rahe products{gender_note} jo Rs.{intent['value']:,.0f} se zyada mein hain:"
                if ur else
                f"Here are products{gender_note} over Rs.{intent['value']:,.0f}:"
            )
            result = _format_matches(matches, intro)

    elif intent["type"] == "cheapest":
        cheapest = min(pool, key=lambda p: p["price"])
        text = (
            f"Sabse kam price wala item{gender_note} \"{cheapest['title']}\" hai, "
            f"jiski price Rs.{cheapest['price']:,.0f} hai."
            if ur else
            f"The lowest-priced item{gender_note} I found is \"{cheapest['title']}\" "
            f"at Rs.{cheapest['price']:,.0f}."
        )
        result = {
            "text": text,
            "images": cheapest.get("images", [])[:6],
            "sources": [{"url": cheapest["url"], "title": cheapest["title"]}],
            "products": [catalog_entry_to_product(cheapest)],
        }

    elif intent["type"] == "range":
        cheapest = min(pool, key=lambda p: p["price"])
        priciest = max(pool, key=lambda p: p["price"])
        text = (
            f"Ab tak crawl kiye gaye {len(pool)} product page(s) ke hisaab se{gender_note}, "
            f"prices Rs.{cheapest['price']:,.0f} (\"{cheapest['title']}\") se "
            f"Rs.{priciest['price']:,.0f} (\"{priciest['title']}\") tak hain. Yeh sirf ab tak "
            f"crawl hui site ko reflect karta hai, poori catalog nahi."
            if ur else
            f"Based on the {len(pool)} product page(s) crawled{gender_note}, prices "
            f"range from Rs.{cheapest['price']:,.0f} (\"{cheapest['title']}\") to "
            f"Rs.{priciest['price']:,.0f} (\"{priciest['title']}\"). This reflects only "
            f"what's been crawled so far, not necessarily the site's entire catalog."
        )
        result = {
            "text": text,
            "images": (cheapest.get("images", [])[:3] + priciest.get("images", [])[:3])[:6],
            "sources": [
                {"url": cheapest["url"], "title": cheapest["title"]},
                {"url": priciest["url"], "title": priciest["title"]},
            ],
            "products": [catalog_entry_to_product(cheapest), catalog_entry_to_product(priciest)],
        }
    else:
        result = {"text": "", "images": [], "sources": [], "products": []}

    if gender_fallback_note and result["text"]:
        result["text"] += gender_fallback_note

    return result


def _load_index(output_dir: str) -> list[dict]:
    path = os.path.join(output_dir, "index.json")
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _normalize_for_match(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _stem_for_match(text: str) -> str:
    normalized = _normalize_for_match(text)
    for suffix in ("selling", "sellers", "seller", "sell"):
        normalized = normalized.replace(suffix, "sell")
    return normalized


def find_collection_products(question: str, output_dir: str) -> dict | None:
    index_entries = _load_index(output_dir)
    collection_pages = [e for e in index_entries if "/collections/" in e.get("url", "").lower()]
    if not collection_pages:
        return None

    question_norm = _stem_for_match(question)

    matched_page = None
    for entry in collection_pages:
        url = entry["url"]
        slug = url.rstrip("/").split("/collections/")[-1]
        slug_norm = _stem_for_match(slug)
        title_norm = _stem_for_match(entry.get("title", ""))
        if slug_norm and len(slug_norm) >= 4 and slug_norm in question_norm:
            matched_page = entry
            break
        if title_norm and len(title_norm) >= 4 and title_norm in question_norm:
            matched_page = entry
            break

    if not matched_page:
        return None

    linked_urls = set(matched_page.get("linked_products", []))
    if not linked_urls:
        return {"collection_title": matched_page.get("title", ""), "products": []}

    catalog = load_products_catalog(output_dir)
    catalog_by_url = {p["url"].rstrip("/"): p for p in catalog}

    matched_products = [
        catalog_by_url[u] for u in linked_urls if u.rstrip("/") in catalog_by_url
    ]

    return {"collection_title": matched_page.get("title", ""), "products": matched_products}


def detect_coded_token(question: str) -> str | None:
    for raw_token in question.split():
        token = raw_token.strip(",.!?;:\"'")
        if "/" not in token:
            continue
        parts = token.split("/")
        if len(parts) >= 2 and any(ch.isdigit() for ch in parts[0]) and any(ch.isdigit() for ch in parts[1]):
            return token
    return None


def search_literal_code(code: str, output_dir: str) -> dict | None:
    pages_path = os.path.join(output_dir, "pages.json")
    if not os.path.exists(pages_path):
        return None

    with open(pages_path, "r", encoding="utf-8") as f:
        pages = json.load(f)

    code_lower = code.lower()
    for p in pages:
        content = p.get("content", "")
        haystack = f"{p.get('title', '')} {p.get('url', '')} {content}".lower()
        if code_lower not in haystack:
            continue

        idx = content.lower().find(code_lower)
        if idx != -1:
            start = max(0, idx - 100)
            snippet = content[start:idx + len(code) + 100].strip()
        else:
            snippet = content[:200].strip()

        return {
            "url": p["url"], "title": p.get("title", ""),
            "snippet": snippet, "images": p.get("images", []),
        }

    return None


_GREETING_WORDS = {
    "hi", "hey", "hello", "hii", "heya", "yo", "hiya", "hei",
    "salam", "aoa", "assalam", "assalamualaikum", "asalam",
}
_THANKS_WORDS = {
    "thanks", "thank you", "thanku", "thankyou", "shukriya", "ty", "thx",
}


def detect_greeting(question: str) -> str | None:
    q = question.strip().lower().rstrip("!.,? ")
    if q in _GREETING_WORDS:
        return "greeting"
    if q in _THANKS_WORDS:
        return "thanks"
    return None


_ABOUT_SITE_PATTERN = re.compile(
    r"\bwhat\b.{0,15}\b(is|s)\b.{0,10}\b(this|the)\b.{0,10}\b(site|shop|store|website|business)\b|"
    r"\btell\b.{0,10}\babout\b.{0,10}(?:\b(this|the|your)\b.{0,10})?\b(site|shop|store|website|business)\b|"
    r"\bwhat\b.{0,10}\bdo\b.{0,10}\byou\w*\b.{0,10}\bsell\b(?!.{0,15}\b(under|over|below|above)\b)",
    re.IGNORECASE,
)


def detect_about_site_question(question: str) -> bool:
    q = question.strip().lower()
    return bool(_ABOUT_SITE_PATTERN.search(q))


_CATEGORY_QUESTION_PATTERN = re.compile(
    r"\b(what|which)\b.{0,20}\b(categor|typ|kind|section)\w*\b|"
    r"\bcategor(y|ies)\b.{0,15}\b(do|does|you|u|have|hve|sell)\w*\b|"
    r"\b(show|list|tell)\b.{0,10}\b(collections?|categories)\b",
    re.IGNORECASE,
)


def detect_category_question(question: str) -> bool:
    q = question.strip().lower()
    return bool(_CATEGORY_QUESTION_PATTERN.search(q))