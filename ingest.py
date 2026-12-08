import hashlib
import json
import logging
import re
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from playwright.sync_api import sync_playwright

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

load_dotenv()

BASE_URL = "https://rbg.ai"
PERSIST_DIR = "./chroma_db"
IMAGE_STORE_DIR = Path("./assets/images")
IMAGE_STORE_DIR.mkdir(parents=True, exist_ok=True)

LOCAL_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def normalize_spa_url(current_url: str, href: str) -> str | None:
    """Resolve relative and hash-based SPA routes into canonical URLs."""
    href = href.strip()
    if not href or href.startswith(("mailto:", "tel:", "javascript:")):
        return None
    if href.startswith("#/"):
        return f"{BASE_URL}/{href}".rstrip("/")
    if href.startswith("#"):
        return None
    return urljoin(current_url, href).split("?")[0].rstrip("/")


def is_valid_content_image(img_url: str) -> bool:
    """Filter out UI icons, logos, and trackers while keeping all portraits and diagrams."""
    low = img_url.lower()
    if low.startswith("data:image") and len(img_url) < 500:
        return False

    ignored_tokens = (
        "favicon",
        "spinner",
        "loader",
        "pixel",
        "arrow",
        "social",
        "logo",
    )
    if any(token in low for token in ignored_tokens):
        return False
    if low.endswith((".svg", ".ico")):
        return False
    return True


def cache_image_locally(img_url: str) -> str:
    """Download image locally so Streamlit renders it reliably without CORS or hotlink failures."""
    if img_url.startswith("data:"):
        return img_url

    url_hash = hashlib.md5(img_url.encode("utf-8")).hexdigest()[:16]
    parsed_path = urlparse(img_url).path.lower()
    ext = (
        ".png"
        if parsed_path.endswith(".png")
        else ".webp"
        if parsed_path.endswith(".webp")
        else ".jpg"
    )
    local_path = IMAGE_STORE_DIR / f"{url_hash}{ext}"

    if local_path.exists() and local_path.stat().st_size > 500:
        return str(local_path).replace("\\", "/")

    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        resp = requests.get(img_url, headers=headers, timeout=12)
        if resp.status_code == 200 and len(resp.content) > 500:
            local_path.write_bytes(resp.content)
            return str(local_path).replace("\\", "/")
    except Exception as exc:
        logger.debug("Failed to cache image %s locally: %s", img_url, exc)

    return img_url


def extract_team_profiles_from_about(page, base_url: str) -> list[Document]:
    """Extract all team member portraits, roles, and qualifications across grids and carousels."""
    logger.info("Extracting team member profiles & sliding carousel cards from /#/about...")

    # Scroll through the entire /#/about page so lazy sections mount
    height = page.evaluate("document.body.scrollHeight")
    for pos in range(0, height + 800, 300):
        page.evaluate(f"window.scrollTo(0, {pos})")
        page.wait_for_timeout(250)

    collected_profiles: dict[str, dict] = {}

    def harvest_visible_cards():
        cards_data = page.evaluate(
            """() => {
                const profiles = [];
                // Find all candidate card containers holding an image + name + bio text
                const allImgs = Array.from(document.querySelectorAll("img"));

                allImgs.forEach(img => {
                    if (img.closest("nav, footer, header")) return;
                    const rect = img.getBoundingClientRect();
                    // Skip tiny top-left corner icons/badges on cards (portraits are >= 60px)
                    const naturalW = img.naturalWidth || rect.width;
                    const naturalH = img.naturalHeight || rect.height;
                    if (naturalW < 60 || naturalH < 60) return;

                    const src = img.currentSrc || img.getAttribute("src") || img.getAttribute("data-src");
                    if (!src) return;

                    // Walk up to find the enclosing member card (with name + role + qualification)
                    let card = img.parentElement;
                    let bestLines = [];
                    for (let i = 0; i < 6 && card; i++) {
                        if (card.tagName === "BODY" || card.tagName === "MAIN") break;
                        const lines = (card.innerText || "")
                            .split("\\n")
                            .map(l => l.trim())
                            .filter(l => l.length > 1 && l.toLowerCase() !== "report");

                        // A person card typically has 2 to 6 lines: Name, Role, Qualification/Bio
                        if (lines.length >= 2 && lines.length <= 7) {
                            bestLines = lines;
                            if (lines.length >= 3) break;
                        }
                        card = card.parentElement;
                    }

                    if (bestLines.length >= 2) {
                        profiles.push({
                            src,
                            lines: bestLines
                        });
                    }
                });

                return profiles;
            }"""
        )

        for item in cards_data:
            full_img_url = urljoin(base_url, item["src"].strip())
            if not is_valid_content_image(full_img_url):
                continue

            lines = item["lines"]
            name = lines[0]
            role = lines[1] if len(lines) > 1 else ""
            qualification = " ".join(lines[2:]) if len(lines) > 2 else ""

            # Deduplicate by person name (or image URL if name is generic)
            key = re.sub(r"\s+", " ", name.lower()).strip()
            if len(key) < 3:
                continue

            if key not in collected_profiles or len(qualification) > len(
                collected_profiles[key]["qualification"]
            ):
                local_img = cache_image_locally(full_img_url)
                collected_profiles[key] = {
                    "name": name,
                    "role": role,
                    "qualification": qualification,
                    "photo": local_img,
                    "remote_photo": full_img_url,
                }

    # 1. Harvest initial visible grids (Advisory Board, Executives, Research Executives, Slide 1)
    harvest_visible_cards()

    # 2. Advance the horizontal carousel (pagination dots / next arrows / wheel / auto-slide)
    dot_selectors = [
        ".slick-dots li button",
        ".swiper-pagination-bullet",
        "[class*='carousel'] button",
        "[class*='slider'] button",
        "button[aria-label*='slide' i]",
        "button[aria-label*='next' i]",
    ]
    for sel in dot_selectors:
        try:
            buttons = page.locator(sel).all()
            for btn in buttons[:30]:
                try:
                    btn.click(force=True, timeout=600)
                    page.wait_for_timeout(450)
                    harvest_visible_cards()
                except Exception:
                    continue
        except Exception:
            continue

    # 3. Also wait through auto-sliding ticks and drag/scroll horizontally across sliders
    for _ in range(12):
        page.wait_for_timeout(1200)
        harvest_visible_cards()

    profile_docs: list[Document] = []
    for prof in collected_profiles.values():
        profile_text = (
            f"Team Member Profile — RBG.AI\n"
            f"Name: {prof['name']}\n"
            f"Role / Designation: {prof['role']}\n"
            f"Qualification & Bio: {prof['qualification']}\n"
            f"Source URL: https://rbg.ai/#/about"
        )
        img_meta = json.dumps(
            [
                {
                    "url": prof["photo"],
                    "caption": f"{prof['name']} — {prof['role']}",
                }
            ],
            ensure_ascii=False,
        )
        profile_docs.append(
            Document(
                page_content=profile_text,
                metadata={
                    "source": "https://rbg.ai/#/about",
                    "title": f"RBG.AI Team — {prof['name']}",
                    "images": img_meta,
                    "person_name": prof["name"],
                },
            )
        )

    logger.info("Extracted %d individual team member profiles with photos!", len(profile_docs))
    return profile_docs


def extract_visual_assets_from_dom(page, base_url: str) -> list[dict]:
    """Extract general page diagrams and product visuals along with card context."""
    raw_assets = page.evaluate(
        """() => {
            const results = [];
            const seen = new Set();

            function getCardContext(el) {
                let curr = el.parentElement;
                let bestText = "";
                for (let i = 0; i < 8 && curr; i++) {
                    if (curr.tagName === "BODY" || curr.tagName === "MAIN") break;
                    const text = (curr.innerText || "").replace(/\\s+/g, " ").trim();
                    if (text.length >= 4 && text.length <= 350) {
                        bestText = text;
                        if (text.length >= 12 && text.length <= 200) return text;
                    }
                    curr = curr.parentElement;
                }
                return bestText;
            }

            document.querySelectorAll("img").forEach(img => {
                const src = img.currentSrc || img.getAttribute("src") || img.getAttribute("data-src");
                if (!src || seen.has(src)) return;
                if (Boolean(img.closest("nav, footer, header"))) return;
                const rect = img.getBoundingClientRect();
                if ((img.naturalWidth || rect.width) < 60) return;

                seen.add(src);
                results.push({
                    src,
                    alt: (img.getAttribute("alt") || img.getAttribute("title") || "").trim(),
                    context: getCardContext(img)
                });
            });

            return results;
        }"""
    )

    curated = []
    for item in raw_assets:
        full_url = urljoin(base_url, item["src"].strip())
        if not is_valid_content_image(full_url):
            continue

        combined_caption = " - ".join(
            part for part in [item["alt"], item["context"]] if len(part) > 2
        )
        local_path = cache_image_locally(full_url)
        curated.append({"url": local_path, "caption": combined_caption[:260]})

    return curated[:50]


def extract_deep_dom(page) -> list[str]:
    """Scroll through lazy-loaded sections and expand interactive tabs or modals."""
    height = page.evaluate("document.body.scrollHeight")
    for pos in range(0, height + 800, 300):
        page.evaluate(f"window.scrollTo(0, {pos})")
        page.wait_for_timeout(250)

    interactive_selectors = [
        "[role='tab']",
        "[aria-expanded='false']",
        "button:has-text('More')",
        "button:has-text('more')",
        "button:has-text('Bio')",
        "button:has-text('View')",
    ]
    for selector in interactive_selectors:
        try:
            elements = page.locator(selector).all()
            for element in elements[:20]:
                if element.is_visible():
                    element.click(timeout=600)
                    page.wait_for_timeout(300)
        except Exception:
            continue

    return [page.content()]


def scrape_all_pages(base_url: str) -> list[Document]:
    """Crawl the target SPA and extract both dedicated team profiles and general pages."""
    domain = urlparse(base_url).netloc
    visited: set[str] = set()
    seen_hashes: set[str] = set()

    seed_routes = [
        "",
        "/#/about",
        "/#/research",
        "/#/products",
        "/#/solutions",
        "/#/services",
        "/#/MLloOps",
        "/#/Dhvani",
        "/#/DhvaniCore",
        "/#/KnowVoice",
        "/#/DeedParser",
        "/#/FormExtractor",
        "/#/CaptchaSolver",
        "/#/MLStack",
        "/#/careers",
        "/#/contact",
        "/#/Terms",
        "/#/policy",
    ]
    to_visit = list(dict.fromkeys([f"{base_url}{r}".rstrip("/") for r in seed_routes]))
    documents: list[Document] = []
    team_profile_docs: list[Document] = []

    logger.info("Starting multimodal SPA crawl across %d seed URLs...", len(to_visit))

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1920, "height": 1080})
        page = context.new_page()

        while to_visit:
            url = to_visit.pop(0)
            if url in visited:
                continue
            visited.add(url)

            try:
                response = page.goto(url, wait_until="networkidle", timeout=30000)
                if response and response.status >= 400:
                    continue

                page.wait_for_timeout(2500)

                # Dedicated structured extraction for the About / Team page
                if url.endswith("/#/about"):
                    team_profile_docs = extract_team_profiles_from_about(page, base_url)

                snapshots = extract_deep_dom(page)
                dom_images = extract_visual_assets_from_dom(page, base_url)

                combined_lines: list[str] = []
                seen_lines: set[str] = set()
                page_title = url

                for html in snapshots:
                    soup = BeautifulSoup(html, "html.parser")
                    if soup.title and soup.title.string:
                        page_title = soup.title.string.strip()

                    for link in soup.find_all("a", href=True):
                        full_url = normalize_spa_url(url, link["href"])
                        if not full_url:
                            continue
                        parsed = urlparse(full_url)
                        if (
                            parsed.netloc == domain
                            and full_url not in visited
                            and full_url not in to_visit
                            and not full_url.endswith(
                                (".pdf", ".png", ".jpg", ".jpeg", ".svg", ".zip", ".mp4")
                            )
                        ):
                            to_visit.append(full_url)

                    for non_content in soup(["script", "style", "noscript", "svg"]):
                        non_content.decompose()

                    for line in soup.get_text(separator="\n").splitlines():
                        clean_line = line.strip()
                        if clean_line and clean_line not in seen_lines:
                            seen_lines.add(clean_line)
                            combined_lines.append(clean_line)

                full_text = "\n".join(combined_lines)
                if len(full_text) < 150:
                    continue

                content_hash = hashlib.md5(full_text.encode("utf-8")).hexdigest()
                if content_hash in seen_hashes:
                    continue
                seen_hashes.add(content_hash)

                documents.append(
                    Document(
                        page_content=full_text,
                        metadata={
                            "source": url,
                            "title": page_title,
                            "images": json.dumps(dom_images, ensure_ascii=False),
                        },
                    )
                )
                logger.info(
                    "Scraped [%s] (%d chars, %d images): %s",
                    page_title,
                    len(full_text),
                    len(dom_images),
                    url,
                )

            except Exception as exc:
                logger.warning("Skipped %s due to error: %s", url, exc)

        browser.close()

    return team_profile_docs + documents


def build_vector_database() -> None:
    """Chunk scraped documents and persist local HuggingFace embeddings to ChromaDB."""
    all_raw_docs = scrape_all_pages(BASE_URL)
    logger.info("Completed scraping %d total documents (including individual profiles).", len(all_raw_docs))

    if not all_raw_docs:
        logger.error("No documents extracted. Aborting vector database creation.")
        return

    # Keep individual team profile documents intact (do not split a person's card across chunks)
    profile_docs = [d for d in all_raw_docs if d.metadata.get("person_name")]
    general_docs = [d for d in all_raw_docs if not d.metadata.get("person_name")]

    with open("scraped_data.txt", "w", encoding="utf-8") as file:
        for doc in all_raw_docs:
            file.write(
                f"=== URL: {doc.metadata['source']} | {doc.metadata.get('title', '')} ===\n"
                f"{doc.page_content}\n"
                f"Images: {doc.metadata['images']}\n\n"
            )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=250,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunked_general = splitter.split_documents(general_docs)

    for chunk in chunked_general:
        src = chunk.metadata.get("source", "")
        title = chunk.metadata.get("title", "")
        chunk.page_content = (
            f"Page Title: {title}\nSource URL: {src}\nContent:\n{chunk.page_content}"
        )

    final_chunks = profile_docs + chunked_general
    logger.info(
        "Prepared %d profile documents + %d general chunks = %d total entries.",
        len(profile_docs),
        len(chunked_general),
        len(final_chunks),
    )

    embeddings = HuggingFaceEmbeddings(model_name=LOCAL_EMBEDDING_MODEL)
    vector_db = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)
    vector_db.add_documents(final_chunks)

    logger.info("Vector database successfully persisted to '%s'.", PERSIST_DIR)


if __name__ == "__main__":
    build_vector_database()