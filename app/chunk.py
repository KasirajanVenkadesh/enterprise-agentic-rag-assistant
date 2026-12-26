import json
import re

SECTIONS = ["Purpose and scope", "Recommended approach", "Verification and evidence",
            "Practical checklist", "Example scenario", "Review questions"]
MAX_WORDS = 180


def split_sections(text):
    pattern = "^(" + "|".join(SECTIONS) + r")\s*$"
    parts = re.split(pattern, text, flags=re.M)
    if len(parts) == 1:  # page 1 has no section headings
        return [("Overview", text)]
    return [(parts[i], parts[i + 1]) for i in range(1, len(parts), 2)]


def split_long(text):
    """Keep whole sentences together, up to MAX_WORDS per piece."""
    pieces, current = [], []
    for sentence in re.split(r"(?<=[.?!])\s+", " ".join(text.split())):
        words = sentence.split()
        if current and len(current) + len(words) > MAX_WORDS:
            pieces.append(" ".join(current))
            current = []
        current += words
    if current:
        pieces.append(" ".join(current))
    return pieces


def build_chunks(pages):
    chunks = []
    for page in pages:
        for section, body in split_sections(page["text"]):
            for piece in split_long(body):
                prefix = (f"Domain: {page['domain']}. Topic: {page['topic']}. "
                          f"Section: {section}.\n")
                chunks.append({"id": len(chunks), "page": page["page"],
                               "domain": page["domain"], "topic": page["topic"],
                               "section": section, "text": piece,
                               "embed_text": prefix + piece})
    return chunks


if __name__ == "__main__":
    with open("data/pages.json", encoding="utf-8") as f:
        chunks = build_chunks(json.load(f))
    with open("data/chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2)
    print("Chunks:", len(chunks))
    sample = next(c for c in chunks
                  if c["page"] == 45 and c["section"] == "Practical checklist")
    print(sample["embed_text"])