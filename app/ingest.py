import json
import re
from collections import Counter

from pypdf import PdfReader

# The header at the top of every page (it wraps onto two lines)
HEADER = re.compile(r"^Enterprise Cloud Operations Handbook \|.*?Page \d+ of \d+\s*",
                    re.M | re.S)


def load_pages(path):
    pages = []
    for number, page in enumerate(PdfReader(path).pages, start=1):
        text = HEADER.sub("", page.extract_text()).strip()
        title = text.split("\n")[0]  # e.g. "Data Protection: Key Management"
        if number > 1 and ":" in title:
            domain, topic = title.split(":", 1)
        else:
            domain, topic = "Introduction", "About this handbook"
        pages.append({"page": number, "domain": domain.strip(),
                      "topic": topic.strip(), "text": text})
    return pages


if __name__ == "__main__":
    pages = load_pages("data/handbook.pdf")
    with open("data/pages.json", "w", encoding="utf-8") as f:
        json.dump(pages, f, indent=2)
    print("Pages:", len(pages))
    for domain, count in Counter(p["domain"] for p in pages).items():
        print(f"  {count:>2}  {domain}")
    print("Page 45:", pages[44]["domain"], "|", pages[44]["topic"])