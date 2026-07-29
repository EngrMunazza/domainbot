import os
import re
import time
import json
import argparse
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlparse, urljoin

import requests
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

ISO_639_1_CODES = {
    "aa", "ab", "ae", "af", "ak", "am", "an", "ar", "as", "av", "ay", "az",
    "ba", "be", "bg", "bh", "bi", "bm", "bn", "bo", "br", "bs",
    "ca", "ce", "ch", "co", "cr", "cs", "cu", "cv", "cy",
    "da", "de", "dv", "dz",
    "ee", "el", "en", "eo", "es", "et", "eu",
    "fa", "ff", "fi", "fj", "fo", "fr", "fy",
    "ga", "gd", "gl", "gn", "gu", "gv",
    "ha", "he", "hi", "ho", "hr", "ht", "hu", "hy", "hz",
    "ia", "id", "ie", "ig", "ii", "ik", "io", "is", "it", "iu",
    "ja", "jv",
    "ka", "kg", "ki", "kj", "kk", "kl", "km", "kn", "ko", "kr", "ks", "ku", "kv", "kw", "ky",
    "la", "lb", "lg", "li", "ln", "lo", "lt", "lu", "lv",
    "mg", "mh", "mi", "mk", "ml", "mr", "ms", "mt", "my",
    "na", "nb", "nd", "ne", "ng", "nl", "nn", "no", "nr", "nv", "ny",
    "oc", "oj", "om", "or", "os",
    "pa", "pi", "pl", "ps", "pt",
    "qu",
    "rm", "rn", "ro", "ru", "rw",
    "sa", "sc", "sd", "se", "sg", "si", "sk", "sl", "sm", "sn", "so", "sq", "sr", "ss", "st", "su", "sv", "sw",
    "ta", "te", "tg", "th", "ti", "tk", "tl", "tn", "to", "tr", "ts", "tt", "tw", "ty",
    "ug", "uk", "ur", "uz",
    "ve", "vi", "vo",
    "wa", "wo",
    "xh",
    "yi", "yo",
    "za", "zh", "zu",
}

COMMON_LOCALE_REGIONS = [
    "en-us", "en-gb", "en-ca", "en-au", "fr-fr", "fr-ca",
    "es-es", "es-mx", "pt-br", "pt-pt", "de-de", "ar-ae", "ar-sa",
]

ASSET_EXTENSIONS = (
    ".css", ".js", ".json", ".xml", ".oembed",
    ".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico", ".webp",
    ".woff", ".woff2", ".ttf", ".eot",
    ".mp4", ".webm", ".mov", ".avi",
    ".mp3", ".wav",
    ".pdf", ".zip", ".doc", ".docx",
)

LOCALE_SEGMENT = re.compile(r"^/([a-z]{2})(?:-([a-z]{2}))?(?=/|$)", re.IGNORECASE)


def _slugify_url(url: str) -> str:
    parsed = urlparse(url)
    path = parsed.path.strip("/") or "home"
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", path).strip("_")
    return slug or "home"


class SiteCrawler:
    def __init__(self, base_url: str, max_depth: int = 50, max_pages: int = 5000, output_dir: str = "scraped_data"):
        self.base_url = base_url
        self.max_depth = max_depth
        self.max_pages = max_pages

        domain = urlparse(base_url).netloc.replace(":", "_")
        self.output_dir = os.path.join(output_dir, domain)
        self.html_dir = os.path.join(self.output_dir, "html")
        os.makedirs(self.html_dir, exist_ok=True)

        self._images_by_url = {}
        self._linked_products_by_url = {}

        self.stop_reason = ""
        self.coverage_note = ""
        self.total_429_count = 0


    _PLACEHOLDER_HINTS = (
        "placeholder", "blank", "spacer", "transparent", "loading",
        "lazyload", "lazy-load", "1x1", "pixel.gif", "pixel.png",
        "no-image", "noimage", "no_image", "default-image", "data-uri",
    )
    _ICON_FILENAME_HINTS = (
        "plus.png", "plus.svg", "minus.png", "minus.svg",
        "close.png", "close.svg", "arrow.png", "arrow.svg",
        "chevron", "hamburger", "menu-icon", "search-icon",
        "cart-icon", "icon-", "-icon.",
        "sale-badge", "salebadge", "discount-badge", "off-badge",
        "new-badge", "sale-tag", "badge-sale", "ribbon", "sold-out",
        "soldout",
    )
    _TINY_WIDTH_PATTERN = re.compile(r"[?&]width=(\d+)")

    _BADGE_METADATA_HINTS = (
        "sale", "badge", "discount", "off", "tag", "label",
        "ribbon", "sold-out", "soldout", "new-arrival",
    )

    def _looks_like_badge_element(self, img) -> bool:
        alt = (img.get("alt") or "").lower().strip()
        img_class = " ".join(img.get("class") or []).lower()
        parent = img.parent
        parent_class = ""
        if parent is not None and hasattr(parent, "get"):
            parent_class = " ".join(parent.get("class") or []).lower()
        haystack = f"{alt} {img_class} {parent_class}"
        return any(hint in haystack for hint in self._BADGE_METADATA_HINTS)

    _WIDTH_PARAM_PATTERN = re.compile(r"[?&]width=(\d+)")

    def _looks_like_placeholder(self, src: str) -> bool:
        lowered = src.lower()
        if any(hint in lowered for hint in self._PLACEHOLDER_HINTS):
            return True
        if any(hint in lowered for hint in self._ICON_FILENAME_HINTS):
            return True
        width_match = self._TINY_WIDTH_PATTERN.search(lowered)
        if width_match and int(width_match.group(1)) < 20:
            return True
        return False

    def _largest_from_srcset(self, srcset: str) -> str | None:
        candidates = []
        for part in srcset.split(","):
            part = part.strip()
            if not part:
                continue
            pieces = part.split()
            url = pieces[0].strip()
            if not url:
                continue
            size = 0
            if len(pieces) > 1:
                descriptor = pieces[1].strip().lower()
                match = re.match(r"(\d+(?:\.\d+)?)[wx]", descriptor)
                if match:
                    size = float(match.group(1))
            candidates.append((size, url))
        if not candidates:
            return None
        candidates.sort(key=lambda c: c[0])
        return candidates[-1][1]

    def _best_image_src(self, img) -> str | None:
        data_srcset = img.get("data-srcset")
        if data_srcset:
            candidate = self._largest_from_srcset(data_srcset)
            if candidate:
                return candidate
        data_src = img.get("data-src") or img.get("data-original") or img.get("data-lazy-src")
        if data_src:
            return data_src
        srcset = img.get("srcset")
        if srcset:
            candidate = self._largest_from_srcset(srcset)
            if candidate:
                return candidate
        return img.get("src")

    def _dedupe_by_base_image(self, image_urls: list[str]) -> list[str]:
        best_by_base = {}
        order = []
        for img_url in image_urls:
            base = self._WIDTH_PARAM_PATTERN.sub("", img_url).rstrip("?&")
            match = self._WIDTH_PARAM_PATTERN.search(img_url)
            width = int(match.group(1)) if match else 0
            if base not in best_by_base:
                order.append(base)
                best_by_base[base] = (width, img_url)
            elif width > best_by_base[base][0]:
                best_by_base[base] = (width, img_url)
        return [best_by_base[base][1] for base in order]

    _RELATED_PRODUCTS_MARKERS = (
        "you may also like", "related products", "recommended for you",
        "similar products", "complete the look", "you might also like",
        "customers also bought", "frequently bought together", "you may like",
    )

    def _collect_gallery_images(self, soup, url: str) -> list[str]:
        images = []
        for element in soup.descendants:
            name = getattr(element, "name", None)
            if name is None:
                continue
            if name in ("h1", "h2", "h3", "h4", "div", "section", "p"):
                text = element.get_text(" ", strip=True).lower()
                if len(text) < 60 and any(marker in text for marker in self._RELATED_PRODUCTS_MARKERS):
                    break
            if name == "img":
                if self._looks_like_badge_element(element):
                    continue
                src = self._best_image_src(element)
                if not src or src.startswith("data:") or self._looks_like_placeholder(src):
                    continue
                absolute_url = urljoin(url, src)
                if absolute_url not in images:
                    images.append(absolute_url)
            elif name == "source":
                srcset = element.get("data-srcset") or element.get("srcset")
                if not srcset:
                    continue
                candidate = self._largest_from_srcset(srcset)
                if not candidate or candidate.startswith("data:") or self._looks_like_placeholder(candidate):
                    continue
                absolute_url = urljoin(url, candidate)
                if absolute_url not in images:
                    images.append(absolute_url)
        return self._dedupe_by_base_image(images)


    _PRICE_PATTERN = re.compile(r"Rs\.?\s?([\d,]+)", re.IGNORECASE)

    def _extract_prices(self, text: str) -> list[float]:
        prices = []
        for match in self._PRICE_PATTERN.finditer(text):
            try:
                value = float(match.group(1).replace(",", ""))
            except ValueError:
                continue
            if value <= 0:
                continue
            prices.append(value)
        return prices

    _GENDER_HINTS = {
        "women": ["women", "women's", "womens", "ladies", "female", "females"],
        "kids": ["kids", "kid's", "children", "girls", "boys", "baby"],
        "men": ["men", "men's", "mens", "male", "males"],
    }

    def _detect_gender_tags(self, url: str, text: str) -> list[str]:
        haystack = f"{url} {text}".lower()
        tags = []
        for tag, hints in self._GENDER_HINTS.items():
            for hint in hints:
                if re.search(rf"\b{re.escape(hint)}\b", haystack):
                    tags.append(tag)
                    break
        return tags

    def _extract_product_links(self, soup, url: str) -> list[str]:
        links = []
        for a in soup.find_all("a", href=True):
            href = a["href"]
            if "/product/" in href or "/products/" in href:
                absolute_url = urljoin(url, href).split("?")[0].rstrip("/")
                if absolute_url not in links:
                    links.append(absolute_url)
        return links

    def _extract_all_links(self, soup, url: str) -> list[str]:
        links = []
        for a in soup.find_all("a", href=True):
            absolute_url = urljoin(url, a["href"]).split("#")[0]
            if absolute_url not in links:
                links.append(absolute_url)
        return links

    def _process_page(self, raw_html: str, url: str) -> dict | None:
        stripped = raw_html.lstrip()
        if stripped.startswith(("<?xml", "<urlset", "<sitemapindex")):
            return None

        try:
            soup = BeautifulSoup(raw_html, "lxml")
        except Exception:
            try:
                soup = BeautifulSoup(raw_html, "html.parser")
            except Exception as e:
                print(f"  [skipped] could not parse {url}: {e}")
                return None

        title = ""
        if soup.title and soup.title.string:
            title = soup.title.string.strip()

        images = self._collect_gallery_images(soup, url)
        linked_products = self._extract_product_links(soup, url)
        all_links = self._extract_all_links(soup, url)

        text_soup = BeautifulSoup(raw_html, "lxml")
        for tag in text_soup(["script", "style", "noscript"]):
            tag.decompose()
        content = text_soup.get_text(separator="\n")
        content = re.sub(r"\n\s*\n+", "\n\n", content).strip()

        prices = self._extract_prices(content)
        gender_tags = self._detect_gender_tags(url, content)

        return {
            "title": title,
            "content": content,
            "images": images[:5],
            "linked_products": linked_products,
            "all_links": all_links,
            "prices": prices,
            "gender_tags": gender_tags,
        }

    def crawl(self):
        base = self.base_url.rstrip("/")
        exclude_prefixes = [
            f"{base}/cdn/", f"{base}/cdn-cgi/",
            f"{base}/account/", f"{base}/cart/", f"{base}/checkout/",
        ]
        exclude_prefixes += [f"{base}/{code}/" for code in ISO_639_1_CODES]
        exclude_prefixes += [f"{base}/{code}/" for code in COMMON_LOCALE_REGIONS]

        def _is_asset(u: str) -> bool:
            return u.lower().split("?")[0].endswith(ASSET_EXTENSIONS)

        def _is_excluded(u: str) -> bool:
            return any(u.startswith(p) for p in exclude_prefixes)

        def _same_domain(u: str) -> bool:
            return urlparse(u).netloc == urlparse(self.base_url).netloc

        def _normalize(u: str) -> str:
            path = urlparse(u).path.strip()
            path = re.sub(r"/{2,}", "/", path)
            match = LOCALE_SEGMENT.match(path)
            if match and match.group(1).lower() in ISO_639_1_CODES:
                path = path[match.end():]
            return path.rstrip("/") or "/"

        session = requests.Session()
        session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                          "AppleWebKit/537.36 (KHTML, like Gecko) "
                          "Chrome/124.0.0.0 Safari/537.36",
        })

        def _fetch(u: str):
            try:
                resp = session.get(u, timeout=10)
                if resp.status_code >= 400:
                    print(f"Unable to load {u}. Received HTTP status {resp.status_code}")
                    return None, resp.status_code
                return resp.text, resp.status_code
            except Exception as e:
                print(f"Unable to load {u}. Received error {e}")
                return None, None

        seen_normalized = set()
        documents = []

        workers = 5
        inter_level_delay = 0.2

        current_level = [self.base_url]
        depth = 0

        self.total_429_count = 0

        while current_level and len(documents) < self.max_pages and depth <= self.max_depth:
            level_to_fetch = []
            for u in current_level:
                if len(documents) + len(level_to_fetch) >= self.max_pages:
                    break
                if _is_asset(u) or _is_excluded(u) or not _same_domain(u):
                    continue
                key = _normalize(u)
                if key in seen_normalized:
                    continue
                seen_normalized.add(key)
                level_to_fetch.append(u)

            if not level_to_fetch:
                break

            next_level_links = []
            level_429_count = 0

            with ThreadPoolExecutor(max_workers=workers) as executor:
                future_to_url = {executor.submit(_fetch, u): u for u in level_to_fetch}
                for future in as_completed(future_to_url):
                    u = future_to_url[future]
                    raw_html, status = future.result()
                    if status == 429:
                        level_429_count += 1
                    if raw_html is None:
                        continue

                    processed = self._process_page(raw_html, u)
                    if processed is None:
                        continue

                    slug = _slugify_url(u)
                    html_path = os.path.join(self.html_dir, f"{slug}.html")
                    with open(html_path, "w", encoding="utf-8") as f:
                        f.write(raw_html)

                    documents.append({
                        "url": u, "title": processed["title"], "content": processed["content"],
                        "html_path": html_path,
                    })
                    self._images_by_url[u] = processed["images"]
                    self._linked_products_by_url[u] = processed["linked_products"]

                    if depth < self.max_depth:
                        for link in processed["all_links"]:
                            if _same_domain(link) and not _is_asset(link) and not _is_excluded(link):
                                next_level_links.append(link)

                    if len(documents) >= self.max_pages:
                        break

            self.total_429_count += level_429_count

            if level_429_count > 0:
                workers = max(1, workers - 2)
                inter_level_delay = min(inter_level_delay * 3, 5.0)
                print(f"  [backing off] {level_429_count} rate-limit response(s) this level - "
                      f"reducing to {workers} concurrent worker(s), {inter_level_delay:.1f}s between levels")

            current_level = next_level_links
            depth += 1
            if current_level:
                time.sleep(inter_level_delay)

        if depth > self.max_depth:
            self.stop_reason = "depth_limit"
            self.coverage_note = (
                f"Crawl stopped because the depth safety cap ({self.max_depth} levels) was "
                f"reached, not because the site ran out of pages - there may be more content "
                f"deeper in the site that wasn't captured."
            )
        elif len(documents) >= self.max_pages:
            self.stop_reason = "page_limit"
            self.coverage_note = (
                f"Crawl stopped because the page safety cap ({self.max_pages} pages) was "
                f"reached, not because the site ran out of pages - there may be more content "
                f"that wasn't captured. Consider raising max_pages if this site is larger."
            )
        elif self.total_429_count > 5:
            self.stop_reason = "queue_exhausted_with_rate_limiting"
            self.coverage_note = (
                f"Crawl queue ran out of new pages to visit, but the site rate-limited "
                f"{self.total_429_count} request(s) along the way - some pages may not have "
                f"been reached because of that, so this crawl may not be fully complete. "
                f"Waiting a while and re-ingesting may pick up anything missed."
            )
        else:
            self.stop_reason = "queue_exhausted"
            self.coverage_note = (
                f"Crawl completed naturally - every reachable page from the starting URL was "
                f"visited and no further limit was hit, so this should be a complete crawl of "
                f"what's linked from this site."
            )

        print(f"  [crawl finished] stop_reason={self.stop_reason} - {self.coverage_note}")

        def _image_signature(img_url: str) -> str:
            return img_url.split("?", 1)[0]

        total_pages = len(documents)
        signature_page_counts = {}
        for doc in documents:
            signatures_on_page = {_image_signature(i) for i in self._images_by_url.get(doc["url"], [])}
            for sig in signatures_on_page:
                signature_page_counts[sig] = signature_page_counts.get(sig, 0) + 1

        site_wide_signatures = set()
        if total_pages >= 3:
            threshold = max(2, int(total_pages * 0.3))
            site_wide_signatures = {sig for sig, count in signature_page_counts.items() if count >= threshold}

        index = []
        pages = []
        for doc in documents:
            url = doc["url"]
            images = [img for img in self._images_by_url.get(url, []) if _image_signature(img) not in site_wide_signatures]
            prices = self._extract_prices(doc["content"])
            gender_tags = self._detect_gender_tags(url, doc["content"])

            index.append({
                "url": url, "title": doc["title"], "html_file": doc["html_path"],
                "text_length": len(doc["content"]), "images": images,
                "prices": prices, "gender_tags": gender_tags,
                "linked_products": self._linked_products_by_url.get(url, []),
            })
            pages.append({
                "url": url, "title": doc["title"], "content": doc["content"],
                "images": images, "prices": prices, "gender_tags": gender_tags,
            })

        with open(os.path.join(self.output_dir, "index.json"), "w", encoding="utf-8") as f:
            json.dump(index, f, indent=2, ensure_ascii=False)
        with open(os.path.join(self.output_dir, "pages.json"), "w", encoding="utf-8") as f:
            json.dump(pages, f, indent=2, ensure_ascii=False)

        PRODUCT_PATH_HINTS = ("/products/", "/product/")
        products_catalog = []
        for entry in index:
            is_product_page = any(hint in entry["url"].lower() for hint in PRODUCT_PATH_HINTS)
            if is_product_page and entry["prices"]:
                products_catalog.append({
                    "url": entry["url"], "title": entry["title"],
                    "price": min(entry["prices"]),
                    "original_price": max(entry["prices"]) if len(entry["prices"]) > 1 else None,
                    "gender_tags": entry["gender_tags"], "images": entry["images"],
                })
        with open(os.path.join(self.output_dir, "products_index.json"), "w", encoding="utf-8") as f:
            json.dump(products_catalog, f, indent=2, ensure_ascii=False)

        fake_documents = [
            type("Doc", (), {"metadata": {"source": d["url"]}, "page_content": d["content"]})()
            for d in documents
        ]
        return fake_documents, index


def main():
    parser = argparse.ArgumentParser(description="DomainBot Stage 1 - crawl a site (BFS, queue-exhaustion stop)")
    parser.add_argument("url", help="Starting URL, e.g. https://example.com")
    parser.add_argument("--depth", type=int, default=50)
    parser.add_argument("--max-pages", type=int, default=5000)
    args = parser.parse_args()

    print(f"Crawling {args.url} (safety caps: depth<={args.depth}, pages<={args.max_pages})...")
    crawler = SiteCrawler(base_url=args.url, max_depth=args.depth, max_pages=args.max_pages)
    documents, index = crawler.crawl()

    print(f"\nDone. {len(documents)} pages scraped. Reason: {crawler.stop_reason}")
    print(f"{crawler.coverage_note}\n")
    print(f"Saved to: {crawler.output_dir}/")
    for entry in index:
        print(f"  [{entry['text_length']:>6} chars] {entry['title'] or '(no title)'}  -  {entry['url']}")


if __name__ == "__main__":
    main()