import os
import time
import hashlib
from urllib.parse import urljoin, urlparse
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from playwright.sync_api import sync_playwright
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma

# .env file-la irundhu GOOGLE_API_KEY load pannum
load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("⚠️ GOOGLE_API_KEY not found! `.env` file-la API key add pannunga.")

BASE_URL = "https://rbg.ai"

def normalize_spa_url(current_url, href):
    """Hash routes (#/about, #/team) preserve pannum"""
    href = href.strip()
    if not href or href.startswith(("mailto:", "tel:", "javascript:")):
        return None
    if href.startswith("#/"):
        return f"{BASE_URL}/{href}".rstrip("/")
    if href.startswith("#"):
        return None
    full = urljoin(current_url, href).split("?")[0].rstrip("/")
    return full

def extract_deep_dom(page):
    """Scroll + Tabs + Modals/Cards click panni hidden details ellam veliya edukkum"""
    height = page.evaluate("document.body.scrollHeight")
    for pos in range(0, height + 600, 400):
        page.evaluate(f"window.scrollTo(0, {pos})")
        page.wait_for_timeout(250)

    selectors = [
        "[role='tab']",
        "[aria-expanded='false']",
        "button:has-text('More')",
        "button:has-text('more')",
        "button:has-text('Bio')",
        "button:has-text('View')",
        "button:has-text('Team')",
        "button:has-text('Leadership')",
        "button:has-text('Advisory')",
    ]
    for sel in selectors:
        try:
            items = page.locator(sel).all()
            for el in items[:20]:
                if el.is_visible():
                    el.click(timeout=700)
                    page.wait_for_timeout(350)
        except Exception:
            pass

    html_snapshots = [page.content()]

    try:
        cards = page.locator("div[class*='card' i], div[class*='team' i], div[class*='member' i], img").all()
        for card in cards[:25]:
            try:
                if card.is_visible():
                    card.click(timeout=500)
                    page.wait_for_timeout(300)
                    html_snapshots.append(page.content())
                    page.keyboard.press("Escape")
                    page.wait_for_timeout(200)
            except Exception:
                pass
    except Exception:
        pass

    return html_snapshots

def scrape_all_pages(base_url):
    domain = urlparse(base_url).netloc
    visited = set()
    seen_hashes = set()

    known_routes = [
        "",
        "/#/about", "/#/team", "/#/people", "/#/leadership", "/#/founders",
        "/#/research", "/#/products", "/#/solutions", "/#/services",
        "/#/MLloOps", "/#/Dhvani", "/#/DhvaniCore", "/#/KnowVoice",
        "/#/DeedParser", "/#/FormExtractor", "/#/CaptchaSolver", "/#/MLStack",
        "/#/careers", "/#/contact", "/#/gallery", "/#/Terms", "/#/policy"
    ]
    to_visit = [f"{base_url}{r}".rstrip("/") for r in known_routes]
    to_visit = list(dict.fromkeys(to_visit))
    documents = []

    print(f"Deep SPA scraping start aagudhu... Initial URLs: {len(to_visit)}")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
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
                snapshots = extract_deep_dom(page)

                combined_lines = []
                seen_lines = set()
                extra_metadata_texts = []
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
                        if parsed.netloc == domain and full_url not in visited and full_url not in to_visit:
                            if not full_url.endswith((".pdf", ".png", ".jpg", ".jpeg", ".svg", ".zip", ".mp4")):
                                to_visit.append(full_url)

                    for tag in soup.find_all(True):
                        for attr in ("alt", "aria-label", "title"):
                            val = tag.get(attr)
                            if isinstance(val, str) and len(val.strip()) > 2:
                                extra_metadata_texts.append(val.strip())

                    for bad in soup(["script", "style", "noscript", "svg"]):
                        bad.decompose()

                    for line in soup.get_text(separator="\n").splitlines():
                        clean_l = line.strip()
                        if clean_l and clean_l not in seen_lines:
                            seen_lines.add(clean_l)
                            combined_lines.append(clean_l)

                if extra_metadata_texts:
                    unique_meta = list(dict.fromkeys(extra_metadata_texts))
                    combined_lines.append("Labels & Image Alt Texts: " + " | ".join(unique_meta))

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
                        metadata={"source": url, "title": page_title}
                    )
                )
                print(f"✅ Scraped [{page_title}] ({len(full_text)} chars): {url}")

            except Exception as e:
                print(f"⚠️ Skipped {url}: {e}")

        browser.close()

    return documents

def create_vector_db():
    docs = scrape_all_pages(BASE_URL)
    print(f"\nTotal {len(docs)} unique valid pages scrape panniyachu!")

    with open("scraped_data.txt", "w", encoding="utf-8") as f:
        for d in docs:
            f.write(f"=== URL: {d.metadata['source']} ===\n{d.page_content}\n\n")
    print("📄 Full scraped text saved to 'scraped_data.txt'.")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=250,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = text_splitter.split_documents(docs)

    for chunk in chunks:
        src = chunk.metadata.get("source", "")
        title = chunk.metadata.get("title", "")
        chunk.page_content = f"Page Title: {title}\nSource URL: {src}\nContent:\n{chunk.page_content}"

    print(f"Total {len(chunks)} chunks ready. Batch-by-batch embedding start aagudhu...")

    if not chunks:
        print("No chunks found!")
        return

    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vector_db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

    batch_size = 45
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        vector_db.add_documents(batch)
        print(f"✅ Saved chunks {i + 1} to {min(i + batch_size, len(chunks))} / {len(chunks)}")

        if i + batch_size < len(chunks):
            print("⏳ Free tier rate limit-kaga 65 seconds wait panrom...")
            time.sleep(65)

    print("🎉 Ella chunks-um successfully './chroma_db'-la save aayiduchu!")

if __name__ == "__main__":
    create_vector_db()