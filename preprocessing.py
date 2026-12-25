import html
import quopri
import re
from email.header import decode_header, make_header

MAX_CHARS = 20000
MAX_LEN = 200
PAD, UNK = 0, 1
MASKS = ("urltoken", "emailtoken", "numtoken")

_TLD = r"(?:com|net|org|edu|gov|biz|info|uk|ru|cn|hk|in|de|us|jp|au|ca|fr)\b"
# Some sources put spaces inside links and addresses ("http : / / www . site . com / page")
_HOST = r"(?:(?:[\w-]+\s*\.\s*){0,5}?[\w-]+\s*\.\s*" + _TLD + r"(?:\s*\.\s*(?:uk|au|cn|hk|jp)\b)?|[\w-]+)"
_PATH = r"(?:\s*/(?:\s*[\w%~-]+(?:\s*[.?=&#_-]\s*[\w%~-]+)*)?)*"
# no word boundary in front: links are sometimes glued to the text before them ("$3.42http://...")
SPACED_URL = re.compile(r"(?i)(?:https?\s*:\s*/\s*/\s*|www\s*(?:\.\s*)+)(?:www\s*\.\s*)?(?:" + _HOST + _PATH + r")?")
SPACED_EMAIL = re.compile(r"(?i)\b[\w.+-]+\s*@\s*(?:[\w-]+\s*\.\s*){1,4}?" + _TLD)

ENCODED_WORD = re.compile(r"=\?[\w-]+\?[bBqQ]\?[^?\s]*\?=")
SIGNATURE = re.compile(r"(?s)-----BEGIN PGP SIGNATURE-----.*?-----END PGP SIGNATURE-----")

def _decode_word(match):
    try:
        return str(make_header(decode_header(match.group(0))))
    except Exception:
        return " "

def decode_email_codes(text):
    """Undo the encodings some emails still carry, such as =?UTF-8?B?...?= and =20."""
    text = ENCODED_WORD.sub(_decode_word, text)
    if re.search(r"=(?:20|3D|\r?\n)", text):
        text = quopri.decodestring(text.encode("utf-8", "ignore")).decode("utf-8", "ignore")
    return SIGNATURE.sub(" ", text)

def clean_text(subject, body):
    """Join subject and body, strip markup and mask links, email addresses and long numbers."""
    parts = [p for p in (subject, body) if isinstance(p, str)]
    text = html.unescape(decode_email_codes(" ".join(parts)[:MAX_CHARS]))
    text = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", text)
    # keep link targets before the tags are removed
    text = re.sub(r"""(?i)<a\s[^<>]*?href\s*=\s*["']?((?:https?://|www\.)[^"'\s<>]+)[^<>]*>""", r" \1 ", text)
    text = re.sub(r"(?i)(?:https?://|www\.)[^\s<>\"']+", " urltoken ", text)
    text = SPACED_URL.sub(" urltoken ", text)
    text = SPACED_EMAIL.sub(" emailtoken ", text)
    text = re.sub(r"</?[A-Za-z!][^<>]{0,500}>", " ", text)
    text = re.sub(r"[A-Za-z0-9+/]{40,}={0,2}", " ", text)        # leftover attachment or base64 data
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", " ", text)    # unreadable control characters
    text = re.sub(r"\d{5,}", " numtoken ", text)
    return re.sub(r"\s+", " ", text).strip()

def tokenize(text, cues=False):
    """cues=False keeps words only. cues=True also keeps links, addresses, numbers, money signs and '!'."""
    text = text.lower()
    if not cues:
        return [t for t in re.findall(r"[a-z]+", text) if t not in MASKS]
    tokens = re.findall(r"[a-z]+|\d+|[$\u00a3\u20ac]|!", text)
    return ["numtoken" if t.isdigit() else "exclaimtoken" if t == "!" else
            "moneytoken" if t in "$\u00a3\u20ac" else t for t in tokens]

def encode(text, vocab, cues=False, max_len=MAX_LEN):
    ids = [vocab.get(t, UNK) for t in tokenize(text, cues)[:max_len]]
    return ids + [PAD] * (max_len - len(ids))
