import html
import re

MAX_CHARS = 20000
PAD, UNK = 0, 1

def clean_text(subject, body):
    """Join subject and body, strip markup and mask URLs, emails and long numbers."""
    parts = [p for p in (subject, body) if isinstance(p, str)]
    text = html.unescape(" ".join(parts)[:MAX_CHARS])
    text = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", text)
    # keep link targets before the tags are removed
    text = re.sub(r"""(?i)<a\s[^<>]*?href\s*=\s*["']?((?:https?://|www\.)[^"'\s<>]+)[^<>]*>""", r" \1 ", text)
    text = re.sub(r"(?i)\b(?:https?://|www\.)[^\s<>\"']+", " urltoken ", text)
    text = re.sub(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b", " emailtoken ", text)
    text = re.sub(r"</?[A-Za-z!][^<>]{0,500}>", " ", text)
    text = re.sub(r"\d{5,}", " numtoken ", text)
    return re.sub(r"\s+", " ", text).strip()

def tokenize(text):
    return re.findall(r"[a-z]+|\d+|[!$%?]", text.lower())

def encode(text, vocab, max_len):
    ids = [vocab.get(t, UNK) for t in tokenize(text)[:max_len]]
    return ids + [PAD] * (max_len - len(ids))
