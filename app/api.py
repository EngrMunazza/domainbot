"""
DomainBot - API layer.
"""

import os
import re
import json
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.crawler import SiteCrawler
from app.agents import analyze_site, run_chat
from app.vector_store import ingest_segments
from app import vector_store

app = FastAPI(title="DomainBot")


class IngestRequest(BaseModel):
    url: str
    depth: int = 50
    max_pages: int = 5000
    analyze: bool = True
    embed: bool = True


class CrawlRequest(BaseModel):
    url: str
    depth: int = 50
    max_pages: int = 5000


class AnalyzeRequest(BaseModel):
    pages: list[dict]
    output_dir: str


class EmbedRequest(BaseModel):
    url: str
    segments: list[dict]
    output_dir: str


class ChatRequest(BaseModel):
    session_id: str
    message: str
    site_url: str
    history: list[dict] = []


def _output_dir_for(site_url: str) -> str:
    domain = urlparse(site_url).netloc.replace(":", "_")
    return os.path.join("scraped_data", domain)


@app.post("/ingest")
def ingest(req: IngestRequest):
    try:
        crawler = SiteCrawler(base_url=req.url, max_depth=req.depth, max_pages=req.max_pages)
        documents, index = crawler.crawl()
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Failed to crawl {req.url}: {e}")

    if not documents:
        raise HTTPException(
            status_code=502,
            detail=f"Crawled 0 pages from {req.url}. The site may be "
                    "unreachable, down, or blocking automated requests - "
                    "check your internet connection and that the URL loads "
                    "in a normal browser, then try again.",
        )

    result = {
        "url": req.url,
        "pages_scraped": len(documents),
        "output_dir": crawler.output_dir,
        "pages": index,
        "stop_reason": crawler.stop_reason,
        "coverage_note": crawler.coverage_note,
    }

    segments = None
    if req.analyze:
        try:
            analysis = analyze_site(index, output_dir=crawler.output_dir)
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Crawl succeeded but analysis failed: {e}")
        segments = analysis.get("segments")
        result["domain"] = analysis.get("domain")
        result["domain_description"] = analysis.get("domain_description")
        result["segments"] = segments

    if req.embed:
        if not segments:
            raise HTTPException(
                status_code=400,
                detail="Cannot embed without segments - set analyze=true (segments come from Stage 2).",
            )
        try:
            embed_summary = ingest_segments(req.url, segments, crawler.output_dir)
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Crawl and analysis succeeded but embedding failed: {e}")
        result["vector_namespaces"] = embed_summary

    return result


@app.post("/ingest/crawl")
def ingest_crawl(req: CrawlRequest):
    try:
        crawler = SiteCrawler(base_url=req.url, max_depth=req.depth, max_pages=req.max_pages)
        documents, index = crawler.crawl()
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Failed to crawl {req.url}: {e}")

    if not documents:
        raise HTTPException(
            status_code=502,
            detail=f"Crawled 0 pages from {req.url}. The site may be "
                    "unreachable, down, or blocking automated requests.",
        )

    return {
        "url": req.url,
        "pages_scraped": len(documents),
        "output_dir": crawler.output_dir,
        "pages": index,
        "stop_reason": crawler.stop_reason,
        "coverage_note": crawler.coverage_note,
    }


@app.post("/ingest/analyze")
def ingest_analyze(req: AnalyzeRequest):
    try:
        analysis = analyze_site(req.pages, output_dir=req.output_dir)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Analysis failed: {e}")

    return {
        "domain": analysis.get("domain"),
        "domain_description": analysis.get("domain_description"),
        "segments": analysis.get("segments"),
    }


@app.post("/ingest/embed")
def ingest_embed(req: EmbedRequest):
    try:
        embed_summary = ingest_segments(req.url, req.segments, req.output_dir)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Embedding failed: {e}")

    return {"vector_namespaces": embed_summary}


def _clean_title_for_match(title: str) -> str:
    cleaned = re.sub(r"[\u2013\u2014-]\s*[^-\u2013\u2014]{2,40}$", "", title)
    return cleaned.strip().lower()


def _products_from_answer_text(answer: str, catalog: list[dict], limit: int = 4) -> list[dict]:
    """
    Builds product cards from whichever catalog product TITLES actually
    appear in the LLM's own answer text - guarantees text and cards
    always describe the same product(s). Each returned dict now also
    carries "images" (the full photo list for that product), which
    api.py's caller uses to decide single-product-gallery vs
    multi-product-grid display.
    """
    if not catalog:
        return []
    answer_lower = answer.lower()
    matched = []
    seen_urls = set()
    for entry in catalog:
        title = entry.get("title", "")
        cleaned = _clean_title_for_match(title)
        if len(cleaned) < 3:
            continue
        if cleaned in answer_lower:
            url_key = entry["url"].rstrip("/")
            if url_key not in seen_urls:
                seen_urls.add(url_key)
                matched.append(vector_store.catalog_entry_to_product(entry))
            if len(matched) >= limit:
                break
    return matched


@app.post("/chat")
def chat(req: ChatRequest):
    output_dir = _output_dir_for(req.site_url)
    analysis_path = os.path.join(output_dir, "analysis.json")

    if not os.path.exists(analysis_path):
        raise HTTPException(
            status_code=404,
            detail=f"No analysis found for {req.site_url} - run /ingest on it first.",
        )

    with open(analysis_path, "r", encoding="utf-8") as f:
        analysis = json.load(f)

    segments = analysis.get("segments")
    if not segments:
        raise HTTPException(
            status_code=400,
            detail=f"No segments found for {req.site_url} - re-run /ingest with analyze=true.",
        )

    is_urdu = vector_store.detect_roman_urdu(req.message)

    detection_text = vector_store.enrich_short_followup(req.message, req.history)

    greeting_kind = vector_store.detect_greeting(req.message)
    if greeting_kind == "greeting":
        domain_desc = analysis.get("domain_description", "this site")
        reply = (
            f"Salam! Main is store ka AI shopping assistant hoon. Main aap ko products dhoondnay, "
            f"prices check karnay, ya {domain_desc} ke baare mein madad kar sakta hoon. Aap kya "
            f"dhoond rahe hain?"
            if is_urdu else
            f"Hi! I can help you find products, check prices, or answer questions "
            f"about {domain_desc}. What are you looking for today?"
        )
        return {
            "session_id": req.session_id, "reply": reply,
            "segment_used": "", "sources": [], "images": [], "products": [],
        }
    if greeting_kind == "thanks":
        reply = (
            "Koi baat nahi! Agar aap ko koi aur madad chahiye ho to zaroor bataiye ga."
            if is_urdu else
            "You're welcome! Let me know if there's anything else you'd like to know."
        )
        return {
            "session_id": req.session_id, "reply": reply,
            "segment_used": "", "sources": [], "images": [], "products": [],
        }

    if vector_store.detect_offtopic_signal(req.message):
        reply = (
            "Yeh thoda mere scope se bahar hai - lekin main aapko is store ke "
            "collection mein kuch dhoondne mein zaroor madad kar sakta hoon! "
            "Aap kya dekhna chahenge?"
            if is_urdu else
            "That's a bit outside what I can help with here - but I'd love to "
            "help you find something from our collection! What are you "
            "looking for today?"
        )
        return {
            "session_id": req.session_id, "reply": reply,
            "segment_used": "", "sources": [], "images": [], "products": [],
        }

    if vector_store.detect_about_site_question(detection_text):
        domain_desc = analysis.get("domain_description", "")
        domain = analysis.get("domain", "")
        if domain_desc:
            reply = domain_desc
        elif domain:
            reply = f"Yeh ek {domain} website hai." if is_urdu else f"This is a {domain} website."
        else:
            reply = (
                "Mere paas is site ka description abhi maujood nahi - dobara ingest karke dekhein."
                if is_urdu else
                "I don't have a description of this site yet - try re-ingesting it."
            )
        return {
            "session_id": req.session_id, "reply": reply,
            "segment_used": "", "sources": [], "images": [], "products": [],
        }

    if vector_store.detect_category_question(detection_text):
        seg_lines = [f"- {s['name']}: {s.get('description', '')}" for s in segments]
        intro = "Yeh rahi is site ki categories/sections:" if is_urdu else "Here are the categories/sections available on this site:"
        return {
            "session_id": req.session_id,
            "reply": intro + "\n" + "\n".join(seg_lines),
            "segment_used": "", "sources": [], "images": [], "products": [],
        }

    price_intent = vector_store.detect_price_intent(detection_text)
    gender_filter = vector_store.detect_gender_filter(detection_text)

    if price_intent and price_intent["type"] == "ambiguous":
        reply = (
            f"Yeh confirm karne ke liye - \"Rs.{price_intent['value']:,.0f}\" se aapka matlab "
            f"is price ke qareeb products hain, ya kuch aur (jaise delivery/courier fee)? "
            f"Bata dein, main check kar leta hoon."
            if is_urdu else
            f"Just to make sure I answer the right thing - by "
            f"\"Rs.{price_intent['value']:,.0f}\" do you mean you're "
            f"looking for products around that price, or asking about "
            f"something else (like a delivery/courier fee)? Let me "
            f"know and I'll look it up."
        )
        return {
            "session_id": req.session_id, "reply": reply,
            "segment_used": "", "sources": [], "images": [], "products": [],
        }

    coded_token = vector_store.detect_coded_token(detection_text)
    if coded_token:
        match = vector_store.search_literal_code(coded_token, output_dir)
        if match:
            match_imgs = match.get("images", [])[:6]
            reply = (
                f"\"{coded_token}\" \"{match['title']}\" page par mila: {match['snippet']}"
                if is_urdu else
                f"Found \"{coded_token}\" on the \"{match['title']}\" page: {match['snippet']}"
            )
            return {
                "session_id": req.session_id, "reply": reply,
                "segment_used": "",
                "sources": [{"url": match["url"], "title": match["title"]}],
                "images": match_imgs,
                "products": [{"title": match["title"], "price": None, "url": match["url"],
                               "image_url": match_imgs[0] if match_imgs else None,
                               "images": match_imgs}],
            }
        reply = (
            f"Mujhe \"{coded_token}\" crawled pages mein kahin nahi mila."
            if is_urdu else
            f"I couldn't find \"{coded_token}\" anywhere in the crawled pages."
        )
        return {
            "session_id": req.session_id, "reply": reply,
            "segment_used": "", "sources": [], "images": [], "products": [],
        }

    collection_result = vector_store.find_collection_products(detection_text, output_dir)
    if collection_result is not None:
        products_pool = collection_result["products"]
        collection_title = collection_result["collection_title"]
        if not products_pool:
            reply = (
                f"\"{collection_title}\" page mil gaya, lekin uske products crawled catalog se "
                f"match nahi ho sake - fresh crawl ki zaroorat ho sakti hai."
                if is_urdu else
                f"I found the \"{collection_title}\" page, but couldn't match its "
                f"products against the crawled catalog - it may need a fresh crawl."
            )
            return {
                "session_id": req.session_id, "reply": reply,
                "segment_used": "", "sources": [], "images": [], "products": [],
            }
        if price_intent:
            result = vector_store.answer_price_query(
                price_intent, products_pool, gender_filter=gender_filter,
                lang="ur" if is_urdu else "en",
            )
        else:
            pool = products_pool
            if gender_filter:
                pool = [p for p in pool if gender_filter in p.get("gender_tags", [])]
            lines = [f"- {p['title']} - Rs.{p['price']:,.0f}" for p in pool[:10]]
            intro = f"\"{collection_title}\" mein products:" if is_urdu else f"Products in \"{collection_title}\":"
            none_text = (
                f"\"{collection_title}\" mein is filter ke sath koi product nahi mila."
                if is_urdu else
                f"No products matched in \"{collection_title}\" for that filter."
            )
            result = {
                "text": intro + "\n" + "\n".join(lines) if lines else none_text,
                "images": [img for p in pool[:6] for img in p.get("images", [])][:6],
                "sources": [{"url": p["url"], "title": p["title"]} for p in pool[:10]],
                "products": [vector_store.catalog_entry_to_product(p) for p in pool[:6]],
            }
        return {
            "session_id": req.session_id, "reply": result["text"],
            "segment_used": "", "sources": result["sources"], "images": result["images"],
            "products": result.get("products", []),
        }

    if price_intent:
        catalog = vector_store.load_products_catalog(output_dir)
        price_result = vector_store.answer_price_query(
            price_intent, catalog, gender_filter=gender_filter,
            lang="ur" if is_urdu else "en",
        )
        return {
            "session_id": req.session_id, "reply": price_result["text"],
            "segment_used": "", "sources": price_result["sources"], "images": price_result["images"],
            "products": price_result.get("products", []),
        }

    # --- Nothing matched a deterministic shortcut - full LLM/RAG path -
    try:
        result = run_chat(
            question=req.message,
            site_url=req.site_url,
            segments=segments,
            domain_description=analysis.get("domain_description", ""),
            history=req.history,
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Chat failed: {e}")

    seen_urls = set()
    sources = []
    for c in result["retrieved_chunks"]:
        if c["url"] not in seen_urls:
            seen_urls.add(c["url"])
            sources.append({"url": c["url"], "title": c["title"]})

    catalog = vector_store.load_products_catalog(output_dir)
    products = _products_from_answer_text(result["answer"], catalog)

    images = []
    if not products and not result.get("grounding_uncertain"):
        chunks_by_url = {}
        for c in result["retrieved_chunks"]:
            chunks_by_url.setdefault(c["url"], []).append(c)

        def _url_keyword_hits(u: str) -> int:
            return max((c.get("keyword_hits", 0) for c in chunks_by_url[u]), default=0)

        def _url_score(u: str) -> float:
            return max((c.get("score", 0) for c in chunks_by_url[u]), default=0)

        urls_with_hits = [u for u in chunks_by_url if _url_keyword_hits(u) > 0]
        if urls_with_hits:
            max_hits = max(_url_keyword_hits(u) for u in urls_with_hits)
            top_urls = [u for u in urls_with_hits if _url_keyword_hits(u) == max_hits]
            top_urls.sort(key=_url_score, reverse=True)
            top_urls = top_urls[:4]
        else:
            ranked_urls = sorted(chunks_by_url.keys(), key=_url_score, reverse=True)
            top_urls = ranked_urls[:1] if ranked_urls else []

        seen_images = set()
        for u in top_urls:
            for c in chunks_by_url[u]:
                for img_url in c.get("images", []):
                    if img_url not in seen_images:
                        seen_images.add(img_url)
                        images.append(img_url)
                    if len(images) >= 6:
                        break
                if len(images) >= 6:
                    break
            if len(images) >= 6:
                break

    NOT_FOUND_PHRASES = (
        "couldn't find", "could not find", "couldn't confirm", "could not confirm",
        "doesn't appear", "does not appear", "not available", "no information",
        "i don't have", "i do not have", "unable to find", "couldn't locate",
        "no specific", "not mentioned", "isn't mentioned", "is not mentioned",
        "nahi mila", "nahi mili", "confirm nahi",
    )
    if any(phrase in result["answer"].lower() for phrase in NOT_FOUND_PHRASES):
        images = []
        products = []
    elif not products and result.get("grounding_uncertain"):
        images = []

    if vector_store.detect_offtopic_signal(req.message):
        images = []
        products = []

    return {
        "session_id": req.session_id,
        "reply": result["answer"],
        "segment_used": result["chosen_segment"],
        "sources": sources,
        "images": images,
        "products": products,
    }