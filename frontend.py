import io
import os as _os
import streamlit as st
import requests
from PIL import Image

BACKEND_URL = _os.getenv("BACKEND_URL", "http://127.0.0.1:8000")

IMAGE_REQUEST_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; DomainBot/1.0)"}
MIN_IMAGE_DIMENSION_PX = 40


def _fetch_image_bytes(image_url: str):
    try:
        response = requests.get(image_url, headers=IMAGE_REQUEST_HEADERS, timeout=10)
        response.raise_for_status()
        return response.content
    except requests.exceptions.RequestException:
        return None


def _is_real_image(image_bytes: bytes) -> bool:
    try:
        img = Image.open(io.BytesIO(image_bytes))
        img.verify()
    except Exception:
        return False

    try:
        img = Image.open(io.BytesIO(image_bytes))
        width, height = img.size
        if width < MIN_IMAGE_DIMENSION_PX or height < MIN_IMAGE_DIMENSION_PX:
            return False

        small = img.convert("RGB").resize((32, 32))
        colors = small.getcolors(maxcolors=1024)
        if colors and len(colors) == 1:
            return False
    except Exception:
        return False

    return True


def _render_images(image_urls: list[str]):
    if not image_urls:
        return

    valid_images = []
    for url in image_urls:
        image_bytes = _fetch_image_bytes(url)
        if image_bytes and _is_real_image(image_bytes):
            valid_images.append(image_bytes)

    if not valid_images:
        return

    cols = st.columns(len(valid_images))
    for col, image_bytes in zip(cols, valid_images):
        with col:
            st.image(image_bytes, use_container_width=True)


def _render_single_product_gallery(product: dict):
    """
    When exactly ONE product is being shown, display its full photo
    gallery (all crawled angles of that dress) instead of just one
    thumbnail - matches the explicit requirement: a single-product
    answer should show multiple images of that product, not just one.
    """
    title = product.get("title", "Product")
    price = product.get("price")
    product_url = product.get("url", "#")
    all_images = product.get("images") or ([product.get("image_url")] if product.get("image_url") else [])

    valid_images = []
    for url in all_images:
        if not url:
            continue
        image_bytes = _fetch_image_bytes(url)
        if image_bytes and _is_real_image(image_bytes):
            valid_images.append(image_bytes)

    if valid_images:
        cols = st.columns(min(len(valid_images), 4))
        for col, image_bytes in zip(cols, valid_images[:4]):
            with col:
                st.image(image_bytes, use_container_width=True)

    st.markdown(f"**{title}**")
    if isinstance(price, (int, float)):
        st.markdown(f"<span style='color:#27ae60;font-weight:bold;'>Rs. {price:,.0f}</span>", unsafe_allow_html=True)
    elif price:
        st.markdown(f"<span style='color:#27ae60;font-weight:bold;'>{price}</span>", unsafe_allow_html=True)
    if product_url and product_url != "#":
        st.link_button("View Product ↗", product_url)


def _render_products_grid(products: list[dict]):
    """Multiple products - one photo per card, in a row."""
    cols = st.columns(min(len(products), 4))
    for col, prod in zip(cols, products[:4]):
        with col:
            img_url = prod.get("image_url")
            title = prod.get("title", "Product")
            price = prod.get("price")
            product_url = prod.get("url", "#")

            if img_url:
                image_bytes = _fetch_image_bytes(img_url)
                if image_bytes and _is_real_image(image_bytes):
                    st.image(image_bytes, use_container_width=True)

            st.markdown(f"**{title}**")
            if isinstance(price, (int, float)):
                st.markdown(f"<span style='color:#27ae60;font-weight:bold;'>Rs. {price:,.0f}</span>", unsafe_allow_html=True)
            elif price:
                st.markdown(f"<span style='color:#27ae60;font-weight:bold;'>{price}</span>", unsafe_allow_html=True)
            if product_url and product_url != "#":
                st.link_button("View Product ↗", product_url)


def _render_products(products: list[dict]):
    """
    Dispatches to the right layout: exactly one product -> full photo
    gallery of that product; several products -> compact grid, one
    photo each.
    """
    if not products:
        return
    valid_products = [p for p in products if p.get("image_url") or p.get("images")]
    if not valid_products:
        return

    if len(valid_products) == 1:
        _render_single_product_gallery(valid_products[0])
    else:
        _render_products_grid(valid_products)


st.set_page_config(page_title="DomainBot", page_icon="🤖", layout="centered")

defaults = {
    "site_url": None,
    "domain": None,
    "domain_description": None,
    "segments": None,
    "chat_history": [],
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

st.title("🤖 DomainBot")
st.caption("Turn any website into a chatbot that understands its actual structure.")

with st.expander("1. Ingest a website", expanded=st.session_state.site_url is None):
    url_input = st.text_input("Website URL", placeholder="https://example.com/")

    col1, col2 = st.columns(2)
    with col1:
        depth = st.number_input("Crawl depth (safety cap)", min_value=1, max_value=200, value=50)
    with col2:
        max_pages = st.number_input("Max pages (safety cap)", min_value=5, max_value=20000, value=5000)

    if st.button("Ingest website", type="primary", disabled=not url_input):
        try:
            with st.status("Starting ingestion...", expanded=True) as status:
                status.update(label="🕷️ Crawling website (until fully explored or a safety cap is hit)...")
                crawl_response = requests.post(
                    f"{BACKEND_URL}/ingest/crawl",
                    json={"url": url_input, "depth": int(depth), "max_pages": int(max_pages)},
                    timeout=1800,
                )
                crawl_response.raise_for_status()
                crawl_data = crawl_response.json()
                st.write(f"✅ Crawled {crawl_data['pages_scraped']} pages")

                coverage_note = crawl_data.get("coverage_note", "")
                stop_reason = crawl_data.get("stop_reason", "")
                if coverage_note:
                    if stop_reason == "queue_exhausted":
                        st.write(f"ℹ️ {coverage_note}")
                    else:
                        st.warning(coverage_note)

                status.update(label="🧠 Analyzing site structure...")
                analyze_response = requests.post(
                    f"{BACKEND_URL}/ingest/analyze",
                    json={"pages": crawl_data["pages"], "output_dir": crawl_data["output_dir"]},
                    timeout=300,
                )
                analyze_response.raise_for_status()
                analyze_data = analyze_response.json()
                segment_count = len(analyze_data.get("segments") or [])
                st.write(f"✅ Found {segment_count} segments — domain: {analyze_data.get('domain')}")

                status.update(label="📦 Embedding into Pinecone...")
                embed_response = requests.post(
                    f"{BACKEND_URL}/ingest/embed",
                    json={
                        "url": url_input,
                        "segments": analyze_data.get("segments") or [],
                        "output_dir": crawl_data["output_dir"],
                    },
                    timeout=300,
                )
                embed_response.raise_for_status()
                embed_data = embed_response.json()
                total_chunks = sum(embed_data.get("vector_namespaces", {}).values())
                st.write(f"✅ Embedded {total_chunks} chunks")

                status.update(label="Done!", state="complete", expanded=False)
        except requests.exceptions.RequestException as e:
            detail = None
            if e.response is not None:
                try:
                    detail = e.response.json().get("detail")
                except ValueError:
                    pass
            st.error(f"Backend error: {detail or e}")
        else:
            st.session_state.site_url = crawl_data["url"]
            st.session_state.domain = analyze_data.get("domain")
            st.session_state.domain_description = analyze_data.get("domain_description")
            st.session_state.segments = analyze_data.get("segments", [])
            st.session_state.chat_history = []
            st.success(f"Ingested {crawl_data['pages_scraped']} pages from {crawl_data['url']}")

    if st.session_state.site_url:
        st.markdown(f"**Currently chatting about:** {st.session_state.site_url}")
        if st.session_state.domain:
            st.markdown(f"**Domain:** {st.session_state.domain}")
        if st.session_state.domain_description:
            st.markdown(f"_{st.session_state.domain_description}_")
        if st.session_state.segments:
            with st.expander("Detected segments"):
                for seg in st.session_state.segments:
                    st.markdown(f"- **{seg['name']}**: {seg.get('description', '')}")

st.divider()

st.subheader("2. Chat")

if not st.session_state.site_url:
    st.info("Ingest a website above before chatting.")
else:
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("products"):
                _render_products(msg["products"])
            elif msg.get("images"):
                _render_images(msg["images"])
            if msg.get("sources"):
                with st.expander("Sources"):
                    for s in msg["sources"]:
                        st.markdown(f"- [{s['title']}]({s['url']})")

    user_message = st.chat_input("Ask a question about this site...")
    if user_message:
        history_payload = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.chat_history[-6:]
        ]

        st.session_state.chat_history.append({"role": "user", "content": user_message, "sources": [], "images": [], "products": []})
        with st.chat_message("user"):
            st.markdown(user_message)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = requests.post(
                        f"{BACKEND_URL}/chat",
                        json={
                            "session_id": "streamlit-session",
                            "message": user_message,
                            "site_url": st.session_state.site_url,
                            "history": history_payload,
                        },
                        timeout=300,
                    )
                    response.raise_for_status()
                    data = response.json()
                    reply = data["reply"]
                    sources = data.get("sources", [])
                    images = data.get("images", [])
                    products = data.get("products", [])
                except requests.exceptions.RequestException as e:
                    detail = None
                    if e.response is not None:
                        try:
                            detail = e.response.json().get("detail")
                        except ValueError:
                            pass
                    reply = f"Backend error: {detail or e}"
                    sources = []
                    images = []
                    products = []

                st.markdown(reply)
                if products:
                    _render_products(products)
                elif images:
                    _render_images(images)
                if sources:
                    with st.expander("Sources"):
                        for s in sources:
                            st.markdown(f"- [{s['title']}]({s['url']})")

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": reply,
            "sources": sources,
            "images": images,
            "products": products,
        })