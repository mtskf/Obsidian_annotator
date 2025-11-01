import os
import re
import time
import json
import random
import logging
import shutil
import urllib.request
import urllib.error
from collections import OrderedDict
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace
from typing import List, Tuple, Set, Union

from dotenv import load_dotenv
from openai import OpenAI

# =========================================
# Config & Setup
# =========================================
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise EnvironmentError("OPENAI_API_KEY is missing in .env file")

# Model and chunk settings
MODEL_NAME = "gpt-4.1"
# (1) Upper bound on tokens per chunk (input-side target)
CHUNK_TOKENS = 3400
ANNOTATION_TEMPERATURE = float(os.getenv("ANNOTATION_TEMPERATURE", "0.3"))

# Output filename suffix
OUTPUT_SUFFIX = "_annotated.txt"

# Whether to keep chunk cache files (deleted by default); keep when env is "1" / "true" / "yes"
KEEP_CHUNKS = os.getenv("KEEP_CHUNKS", "").lower() in ("1", "true", "yes")

# Logging setup
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

# Vocabulary memory settings
VOCAB_MEMORY_PROMPT_LIMIT = 40
VOCAB_MEMORY_STORE_LIMIT = 200
VOCAB_MEMORY_SUFFIX = "_vocab_memory.json"

# Token margin reserved for footnotes (shrink input to avoid overflow)
FOOTNOTE_MARGIN_TOKENS = max(0, int(os.getenv("FOOTNOTE_MARGIN_TOKENS", "300")))
MIN_EFFECTIVE_CHUNK_TOKENS = 200

# Token counting cache settings
TOKEN_COUNT_CACHE_SIZE = max(32, int(os.getenv("TOKEN_COUNT_CACHE_SIZE", "4096")))

# Emoji configuration (kept concise for GPT-4.1 prompts)
ALLOWED_EMOJIS: Tuple[str, ...] = (
    "📚",
    "💓",
    "🔧",
    "🧠",
    "🗝️",
    "🇯🇵",
    "🌍",
    "🧩",
    "⏳",
)
ALLOWED_EMOJI_INLINE = "".join(ALLOWED_EMOJIS)
EMOJI_LEGEND_TEXT = "📚 vocab / 💓 emotion / 🔧 grammar / 🧠 nuance / 🗝️ symbolism / 🇯🇵 JP gloss / 🌍 culture / 🧩 interpretation / ⏳ tense"

SHRINK_FACTORS = (0.9, 0.75, 0.6)

# Timeout settings (scaled for GPT-4.1 throughput)
def _default_api_timeout() -> int:
    # Roughly 30ms per input token plus a safety margin, clamped to reasonable bounds
    scaled = int(CHUNK_TOKENS * 0.03)
    return max(60, min(180, scaled))

API_TIMEOUT = int(os.getenv("OPENAI_TIMEOUT", str(_default_api_timeout())))

# (4) Explicit timeout
client = OpenAI(api_key=api_key, timeout=API_TIMEOUT)

# API endpoints
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
RESPONSES_URL = f"{OPENAI_BASE_URL}/responses"
OPENAI_ORGANIZATION = os.getenv("OPENAI_ORGANIZATION") or os.getenv("OPENAI_ORG")

# Regular expressions for references/definitions
REF_PATTERN = re.compile(r"\[\^(\d+)\](?!:)")   # [^n]
DEF_PATTERN = re.compile(r"\[\^(\d+)\]:")       # [^n]:

# tiktoken support (fallback to word count if unavailable)
try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except Exception:
    TIKTOKEN_AVAILABLE = False

_token_count_cache: "OrderedDict[Tuple[str, str], int]" = OrderedDict()

def _count_tokens_uncached(s: str, model: str = MODEL_NAME) -> int:
    if TIKTOKEN_AVAILABLE:
        try:
            enc = tiktoken.encoding_for_model(model)
        except Exception:
            enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(s))
    return max(1, len(s.split()))  # Rough fallback

def count_tokens(s: str, model: str = MODEL_NAME) -> int:
    key = (model, s)
    cached = _token_count_cache.get(key)
    if cached is not None:
        _token_count_cache.move_to_end(key)
        return cached

    tokens = _count_tokens_uncached(s, model)
    _token_count_cache[key] = tokens
    if len(_token_count_cache) > TOKEN_COUNT_CACHE_SIZE:
        _token_count_cache.popitem(last=False)
    return tokens

def _make_request_headers() -> dict:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if OPENAI_ORGANIZATION:
        headers["OpenAI-Organization"] = OPENAI_ORGANIZATION
    return headers

def _flatten_message_content(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text" and "text" in item:
                    parts.append(str(item["text"]))
                elif "text" in item:
                    parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


def _prepare_responses_io(messages: List[dict]) -> Tuple[str, List[dict]]:
    instructions_parts: List[str] = []
    formatted_messages: List[dict] = []

    for message in messages:
        role = message.get("role", "user")
        text = _flatten_message_content(message.get("content", ""))

        if role == "system":
            instructions_parts.append(text)
            continue

        if role == "assistant":
            content_segments = [{"type": "output_text", "text": text}]
        else:
            content_segments = [{"type": "input_text", "text": text}]

        formatted_messages.append({"role": role, "content": content_segments})

    instructions = "\n".join(instructions_parts).strip() if instructions_parts else ""
    return instructions, formatted_messages

def _post_responses_stream(serialized_payload: Union[str, bytes]) -> str:
    payload_bytes = serialized_payload.encode("utf-8") if isinstance(serialized_payload, str) else serialized_payload
    headers = _make_request_headers()
    headers["Accept"] = "text/event-stream"
    request = urllib.request.Request(
        RESPONSES_URL,
        data=payload_bytes,
        headers=headers,
        method="POST",
    )

    chunks: List[str] = []
    with urllib.request.urlopen(request, timeout=API_TIMEOUT) as response:
        for raw_line in response:
            line = raw_line.decode("utf-8", "ignore").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                event = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            event_type = event.get("type") or event.get("object")
            if event_type == "response.output_text.delta":
                delta = event.get("delta")
                if isinstance(delta, str):
                    chunks.append(delta)
            elif event_type == "response.output_text":
                content = event.get("content") or event.get("output_text")
                if isinstance(content, list):
                    text_parts = []
                    for item in content:
                        if isinstance(item, dict) and item.get("type") == "output_text" and "text" in item:
                            text_parts.append(item["text"])
                        elif isinstance(item, dict) and "text" in item:
                            text_parts.append(item["text"])
                        elif isinstance(item, str):
                            text_parts.append(item)
                    if text_parts:
                        chunks.append("".join(text_parts))
                elif isinstance(content, str):
                    chunks.append(content)
            elif event_type == "response.error":
                detail = event.get("error") or event
                raise RuntimeError(f"OpenAI response error: {detail}")

    return "".join(chunks)

def _to_namespace(obj):
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _to_namespace(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_namespace(item) for item in obj]
    return obj

# =========================================
# (1) Safe chunking based on token counts
# =========================================
def split_into_token_chunks(text: str, max_tokens: int = CHUNK_TOKENS, model: str = MODEL_NAME) -> List[str]:
    """
    Group paragraphs and split before exceeding the token limit.
    If tiktoken is unavailable, approximate via word counts.
    """
    effective_max_tokens = max(MIN_EFFECTIVE_CHUNK_TOKENS, max_tokens - FOOTNOTE_MARGIN_TOKENS)
    if effective_max_tokens < max_tokens:
        logging.info(
            "Applying footnote margin: chunk tokens %s -> %s (margin %s)",
            max_tokens,
            effective_max_tokens,
            FOOTNOTE_MARGIN_TOKENS,
        )
    paragraphs = re.split(r'\n\s*\n', text.strip())
    chunks, cur, cur_tok = [], [], 0
    for p in paragraphs:
        tok = count_tokens(p, model=model)
        if cur and cur_tok + tok > effective_max_tokens:
            chunks.append("\n\n".join(cur))
            cur, cur_tok = [], 0
        cur.append(p)
        cur_tok += tok
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks

# =========================================
# (2) Source preservation utilities
# =========================================
FOOTNOTE_REF_RE = re.compile(r"\[\^\d+\]")  # [^n]
FOOTNOTE_DEF_BLOCK_RE = re.compile(
    r"\n\[\^\d+\]:(?:.*(?:\n(?!\[\^\d+\]:).*)*)?", re.DOTALL
)
FOOTNOTE_DEF_RE = re.compile(r"^\[\^\d+\]:(.*)$", re.MULTILINE)

EMOJI_PREFIXES = ALLOWED_EMOJIS

def strip_footnotes_for_compare(text: str) -> str:
    """Remove references and definitions, then normalize whitespace for comparison."""
    without_refs = FOOTNOTE_REF_RE.sub("", text)
    without_defs = FOOTNOTE_DEF_BLOCK_RE.sub("", without_refs)
    return re.sub(r"\s+", " ", without_defs).strip()

def _first_words(s: str, n: int = 8) -> str:
    return " ".join(s.split()[:n])

def _last_words(s: str, n: int = 8) -> str:
    return " ".join(s.split()[-n:])

def validate_preserve_source(src: str, annotated: str) -> bool:
    """
    Heuristically confirm that the source text remains intact.
    1) After removing annotations, check if the normalized source appears as a contiguous substring.
    2) If not, trim potential leading/trailing noise and retry (using first/last word anchors).
    """
    src_norm = re.sub(r"\s+", " ", src.strip())

    # Remove references and definition blocks
    body = FOOTNOTE_REF_RE.sub("", annotated)
    body = FOOTNOTE_DEF_BLOCK_RE.sub("", body)
    body_norm = re.sub(r"\s+", " ", body).strip()

    # Strict check
    if src_norm in body_norm:
        return True

    # Lenient re-check (trim head/tail padding)
    fw = _first_words(src_norm)
    lw = _last_words(src_norm)
    start = body_norm.find(fw)
    end = body_norm.rfind(lw)
    if start != -1 and end != -1 and end > start:
        window = body_norm[start:end + len(lw)]
        if src_norm in window:
            return True

    return False

def validate_footnote_emojis(text: str) -> bool:
    """
    Ensure every footnote definition begins with one of the required emojis.
    """
    matches = list(FOOTNOTE_DEF_RE.finditer(text))
    if not matches:
        return True  # nothing to validate (will be caught elsewhere if missing)
    for m in matches:
        content = m.group(1).lstrip()
        if not content:
            return False
        if not content.startswith(EMOJI_PREFIXES):
            return False
    return True

class VocabMemory:
    """
    Tracks recently annotated vocabulary to avoid redundant glosses across chunks.
    """

    def __init__(self, path: Path, store_limit: int = VOCAB_MEMORY_STORE_LIMIT):
        self.path = path
        self.store_limit = store_limit
        self.terms: List[str] = []
        self._lower: Set[str] = set()
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception as e:
            logging.warning(f"Failed to load vocab memory {self.path}: {e}")
            return

        if not isinstance(data, list):
            logging.warning(f"Invalid vocab memory format in {self.path} (expected list).")
            return

        filtered: List[str] = []
        seen: Set[str] = set()
        for item in data:
            if not isinstance(item, str):
                continue
            clean = item.strip()
            if not clean:
                continue
            key = clean.lower()
            if key in seen:
                continue
            filtered.append(clean)
            seen.add(key)

        if len(filtered) > self.store_limit:
            filtered = filtered[-self.store_limit:]

        self.terms = filtered
        self._lower = {term.lower() for term in self.terms}

    def save(self) -> None:
        try:
            payload = self.terms[-self.store_limit:]
            self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:
            logging.warning(f"Failed to save vocab memory {self.path}: {e}")

    def recent(self, limit: int) -> List[str]:
        if limit <= 0:
            return []
        return self.terms[-limit:].copy()

    def update_from_text(self, text: str) -> bool:
        terms = self.extract_terms(text)
        return self._add_terms(terms)

    def _add_terms(self, terms: List[str]) -> bool:
        updated = False
        for term in terms:
            clean = term.strip()
            if not clean:
                continue
            key = clean.lower()
            if key in self._lower:
                continue
            self.terms.append(clean)
            self._lower.add(key)
            updated = True

        if len(self.terms) > self.store_limit:
            self.terms = self.terms[-self.store_limit:]
            self._lower = {term.lower() for term in self.terms}

        return updated

    @staticmethod
    def extract_terms(text: str) -> List[str]:
        terms: List[str] = []
        for match in FOOTNOTE_DEF_RE.finditer(text):
            content = match.group(1).lstrip()
            if not content:
                continue
            stripped = content
            for emoji in EMOJI_PREFIXES:
                if stripped.startswith(emoji):
                    stripped = stripped[len(emoji):].lstrip()
                    break
            if not stripped:
                continue
            candidate = stripped
            for sep in (":", "：", " - ", " — ", " – ", "—", "–"):
                idx = candidate.find(sep)
                if idx != -1:
                    candidate = candidate[:idx]
                    break
            term = candidate.strip()
            if term:
                terms.append(term)
        return terms

def vocab_memory_path(input_path: Path) -> Path:
    return input_path.with_name(input_path.stem + VOCAB_MEMORY_SUFFIX)

# =========================================
# (3) Safe footnote renumbering (first appearance order + right-to-left replacement)
# =========================================
def normalize_footnotes_safe(text: str, start: int = 1) -> Tuple[str, int]:
    """
    1) Assign old_id -> new_id based on first appearance from left to right.
    2) Replace from right to left to avoid index shifts.
    """
    # Collect positions of references and definitions
    ref_matches = [(m.start(), m.group(1), "ref") for m in re.finditer(r"\[\^(\d+)\](?!:)", text)]
    def_matches = [(m.start(), m.group(1), "def") for m in re.finditer(r"\[\^(\d+)\]:", text)]

    # --- (A) Decide numbering order: first appearance left-to-right ---
    order_seen = []
    seen_set = set()
    for idx, old, kind in sorted(ref_matches, key=lambda x: x[0]):  # left-to-right
        if old not in seen_set:
            order_seen.append(old)
            seen_set.add(old)
    for idx, old, kind in sorted(def_matches, key=lambda x: x[0]):  # left-to-right
        if old not in seen_set:
            order_seen.append(old)
            seen_set.add(old)

    # Build old_id -> new_id map (1, 2, 3, ...)
    mapping = {}
    next_id = start
    for old in order_seen:
        mapping[old] = str(next_id)
        next_id += 1

    # --- (B) Perform replacements right-to-left to avoid index drift ---
    items = sorted(ref_matches + def_matches, key=lambda x: x[0], reverse=True)
    for idx, old, kind in items:
        new = mapping.get(old)
        if not new:
            new = mapping.setdefault(old, str(next_id)); next_id += 1
        if kind == "def":
            # "[^old]:" → "[^new]:"
            text = text[:idx] + f"[^{new}]:" + text[idx + len(old) + 4:]
        else:
            # "[^old]" → "[^{new}]"
            text = text[:idx] + f"[^{new}]" + text[idx + len(old) + 3:]
    return text, next_id

# =========================================
# (4) API call with exponential backoff
# =========================================
def call_chat_with_backoff(messages, temperature=0.5, max_retries=6):
    """
    Exponential backoff with jitter for anticipated 429/5xx responses.
    """
    instructions, formatted_input = _prepare_responses_io(messages)
    payload = {
        "model": MODEL_NAME,
        "input": formatted_input,
        "temperature": temperature,
        "stream": True,
    }
    if instructions:
        payload["instructions"] = instructions
    serialized_payload = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    delay = 1.5
    for attempt in range(max_retries):
        try:
            text = _post_responses_stream(serialized_payload)
            raw = {"choices": [{"message": {"content": text}}]}
            return _to_namespace(raw)
        except urllib.error.HTTPError as e:
            status = e.code
            body = e.read().decode("utf-8", "ignore") if hasattr(e, "read") else str(e)
            should_retry = status in (
                HTTPStatus.TOO_MANY_REQUESTS,
                HTTPStatus.BAD_GATEWAY,
                HTTPStatus.SERVICE_UNAVAILABLE,
                HTTPStatus.GATEWAY_TIMEOUT,
            )
            if not should_retry:
                raise RuntimeError(f"OpenAI API error {status}: {body}") from e
            jitter = random.uniform(0.2, 0.6)
            sleep_for = delay + jitter
            logging.warning(
                f"API error (attempt {attempt+1}/{max_retries}): HTTP {status} -> retry in {sleep_for:.1f}s"
            )
            time.sleep(sleep_for)
            delay = min(delay * 1.7, 20.0)
        except urllib.error.URLError as e:
            if attempt >= max_retries - 1:
                raise RuntimeError(f"OpenAI API network error: {e}") from e
            jitter = random.uniform(0.2, 0.6)
            sleep_for = delay + jitter
            logging.warning(
                f"Network error (attempt {attempt+1}/{max_retries}): {e} -> retry in {sleep_for:.1f}s"
            )
            time.sleep(sleep_for)
            delay = min(delay * 1.7, 20.0)
        except Exception as e:
            raise RuntimeError(f"OpenAI API call failed: {e}") from e
    raise RuntimeError("Exceeded max retries for API call")

# =========================================
# Existing logic (genre detection and guidance)
# =========================================
def detect_genre_intro(text: str) -> str:
    messages = [
        {"role": "system", "content": "You are a helpful assistant that classifies the genre of English book excerpts."},
        {"role": "user", "content": (
            "Here is the beginning of a book. Based on the style, tone, and content, what is the most appropriate genre?\n\n"
            + text[:1000] +
            "\n\nChoose one from: literary fiction, sci-fi, fantasy, philosophy, biography, thriller, romance, academic writing, self-help, children's book, other. "
            "Reply with only: genre: [your_choice]"
        )},
    ]
    resp = call_chat_with_backoff(messages, temperature=0.3)
    content = resp.choices[0].message.content
    m = re.search(r"genre:\s*(.+)", content, re.IGNORECASE)
    return m.group(1).strip().lower() if m else "other"

def get_genre_guidance(genre: str) -> str:
    guidance_map = {
        "literary fiction": "Focus on subtle emotional tone, literary metaphors, and abstract expressions.",
        "sci-fi": "Explain technical or futuristic terms and unfamiliar concepts clearly.",
        "fantasy": "Clarify mythical elements, symbolic terms, or invented vocabulary.",
        "philosophy": "Emphasise logical structure, abstract concepts, and difficult sentence constructions.",
        "biography": "Focus on historical references and less common vocabulary.",
        "thriller": "Clarify idiomatic suspense language or psychological tension.",
        "romance": "Highlight emotional tone and cultural idioms.",
        "academic writing": "Explain formal constructions, logical connectors, and field-specific vocabulary.",
        "self-help": "Clarify abstract motivational language and practical expressions.",
        "children's book": "Add only minimal annotation — focus on occasionally unfamiliar terms.",
        "other": "Annotate as usual based on clarity and learner needs."
    }
    return guidance_map.get(genre, guidance_map["other"])

# Guardrail to prevent extra output
OUTPUT_FORMAT_GUARD = """
Output format (strict):
- Output ONLY the annotated text.
- Do NOT add any headings, labels, quotes, code fences, or explanations.
- The output must be: the original text with inline [^n] markers, then a blank line, then footnote definitions.
- You may only insert [^n] markers into the original text and append new footnote definition lines; every other character (including whitespace and punctuation) must remain identical to the input chunk.
- Start every footnote definition with exactly one emoji from {allowed_emojis}.
""".strip()

ANNOTATION_PROMPT_TEMPLATE_BASE = """Your role is to help me quickly and deeply understand English texts while improving my English skills.
Follow the guidelines below to carefully examine the entire text sentence by sentence and add annotations when needed.
Never skip or remove any part of the original text — even short lines or chapter titles like "Chapter no 8" must be preserved.
Read each sentence in context and add annotations in **simple English**.

Rules (hard):
0) Preserve the input text exactly: you may only INSERT inline [^n] markers within the body and APPEND footnote definition lines at the end. Never delete, replace, reorder, or re-wrap any existing characters or whitespace.
1) Multiple annotations per sentence are allowed. There is no strict upper limit, but avoid excessive repetition.
2) Prioritise VOCABULARY and EXPRESSIONS that could confuse B2–C1 learners:
   - uncommon or literary words
   - figurative / metaphorical uses of common words
   - idioms, phrasal verbs, collocations, cultural expressions
3) Keep grammar notes SHORT; add only when structure itself blocks understanding.
4) Use Obsidian footnotes strictly: inline [^n], and definitions at the end as "[^n]: ...".
5) Provide brief Japanese gloss ONLY when it meaningfully improves understanding (subtle nuance, culture-specific usage, false friends, tricky polysemy, or idiomatic sense). Keep it short. If plain English is sufficient, omit Japanese.
6) Begin EVERY footnote definition with exactly one emoji chosen from {allowed_emojis}. No emoji → invalid.
7) Do NOT invent or paraphrase content not present verbatim in the input; annotate only what actually appears in the text.
8) Before submitting, double-check that the body text matches the input exactly (apart from inserted [^n] markers) and that all footnotes start with an allowed emoji.

{output_format_guard}

{recent_vocab_block}

📘 Genre-specific focus: {genre_guidance}

---

🔍 When to annotate:
- Annotate any word, phrase, or sentence that may feel subtle, abstract, literary, or unfamiliar.
- Especially highlight:
  - words that carry emotion or imagery
  - metaphorical uses
  - idiomatic or cultural nuances
  - rare or precise vocabulary
  - ambiguous expressions that can have multiple interpretations

---

📝 Annotation style:
- Add footnote markers (e.g. [^1]) immediately after the word or phrase.
- Write footnotes at the end of the chunk in Obsidian style.
- Emoji legend: {emoji_legend}
- Keep each annotation concise but informative.

✍️ Text to annotate:

{chunk}
""".strip()

def make_prompt(chunk: str, genre_guidance: str, recent_vocab: List[str]) -> str:
    recent_block = ""
    if recent_vocab:
        recent_block = (
            "🚫 Recently annotated vocabulary — skip unless the context clearly expresses a new sense: "
            + ", ".join(recent_vocab)
        )
    formatted_guard = OUTPUT_FORMAT_GUARD.format(allowed_emojis=ALLOWED_EMOJI_INLINE)
    return ANNOTATION_PROMPT_TEMPLATE_BASE.format(
        genre_guidance=genre_guidance,
        output_format_guard=formatted_guard,
        recent_vocab_block=recent_block,
        allowed_emojis=ALLOWED_EMOJI_INLINE,
        emoji_legend=EMOJI_LEGEND_TEXT,
        chunk=chunk,
    )


def _plan_shrunk_subchunks(chunk_text: str) -> List[str]:
    for factor in SHRINK_FACTORS:
        new_limit = max(MIN_EFFECTIVE_CHUNK_TOKENS, int(CHUNK_TOKENS * factor))
        if new_limit >= CHUNK_TOKENS:
            continue
        subchunks = split_into_token_chunks(chunk_text, max_tokens=new_limit, model=MODEL_NAME)
        if len(subchunks) > 1 and any(sub.strip() for sub in subchunks):
            return subchunks
    return []


def _annotate_shrunk_subchunks(
    subchunks: List[str],
    guidance: str,
    memory: "VocabMemory",
    chunk_idx: int,
    total_chunks: int,
) -> str:
    annotated_parts = []
    for sub_idx, sub_text in enumerate(subchunks, start=1):
        logging.info(
            f"[{chunk_idx}/{total_chunks}] fallback subchunk {sub_idx}/{len(subchunks)} annotating..."
        )
        recent_vocab = memory.recent(VOCAB_MEMORY_PROMPT_LIMIT)
        sub_prompt = make_prompt(sub_text, guidance, recent_vocab)
        annotated = annotate_chunk_with_prompt(sub_text, sub_prompt)
        annotated_norm, _ = normalize_footnotes_safe(annotated, start=1)
        annotated_parts.append(annotated_norm)
        if memory.update_from_text(annotated_norm):
            memory.save()

    combined = "\n\n".join(annotated_parts)
    combined_norm, _ = normalize_footnotes_safe(combined, start=1)
    return combined_norm

# =========================================
# (4) Annotation call with backoff + (2) source preservation check
# =========================================
def annotate_chunk_with_prompt(chunk: str, prompt_template: str) -> str:
    messages = [
        {"role": "system", "content": (
            "You are GPT-4.1 operating in deterministic annotation mode for English-learning footnotes. "
            "Follow every instruction exactly. "
            "Use Obsidian-style footnotes and never annotate the same word or phrase more than once per chunk. "
            "Preserve the input text verbatim: you may only insert inline [^n] markers in-place and append footnote definition lines after the body. "
            "Never delete, reorder, or alter any existing characters, punctuation, whitespace, or line breaks. "
            "Before replying, compare the input and your draft output to ensure they match character-for-character apart from the allowed insertions. "
            f"Every footnote definition must begin with exactly one emoji from this allowed set: {ALLOWED_EMOJI_INLINE}. "
            "If you cannot comply, reply with `ERROR: unable to annotate`."
        )},
        {"role": "user", "content": prompt_template},
    ]
    resp = call_chat_with_backoff(messages, temperature=ANNOTATION_TEMPERATURE)
    content = resp.choices[0].message.content or ""
    if not content:
        raise RuntimeError("Empty response from OpenAI")

    # Validate source preservation (raise so the outer loop can retry)
    if not validate_preserve_source(chunk, content):
        raise RuntimeError("Model modified or dropped source text")
    if not validate_footnote_emojis(content):
        raise RuntimeError("Footnote definitions missing required emoji prefix")
    return content

# =========================================
# (7) Cache and resume
#  - Store each chunk result in a file
#  - Skip existing chunks on rerun when resume is enabled
#  - Renormalize footnotes across the entire document at the end
# =========================================
def cache_dir_for_file(input_path: Path) -> Path:
    return input_path.with_name(input_path.stem + "_chunks")

def cache_chunk_path(cache_dir: Path, idx: int) -> Path:
    return cache_dir / f"{idx:04d}.md"

def prompt_yes_no(question: str) -> bool:
    """Simple y/n prompt."""
    while True:
        answer = input(f"{question} (y/n): ").strip().lower()
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("Please answer with 'y' or 'n'.")

def next_available_output_path(path: Path) -> Path:
    """Find a non-conflicting path when the default already exists."""
    counter = 1
    while True:
        candidate = path.with_name(f"{path.stem}_{counter}{path.suffix}")
        if not candidate.exists():
            return candidate
        counter += 1

def process_file(file_path: str, resume: bool = True):
    input_path = Path(file_path)
    output_path = input_path.with_name(input_path.stem + OUTPUT_SUFFIX)
    cache_dir = cache_dir_for_file(input_path)
    cache_dir.mkdir(exist_ok=True)
    memory_path = vocab_memory_path(input_path)
    memory = VocabMemory(memory_path, VOCAB_MEMORY_STORE_LIMIT)

    if output_path.exists():
        logging.warning(f"Output exists: {output_path.name}")
        if prompt_yes_no(f"Overwrite existing file '{output_path.name}'?"):
            logging.info(f"Overwriting existing file: {output_path.name}")
        else:
            new_path = next_available_output_path(output_path)
            logging.info(f"Keeping both files. Writing to: {new_path.name}")
            output_path = new_path

    # Read input
    input_text = input_path.read_text(encoding="utf-8")

    # Detect genre
    logging.info("Detecting genre from intro...")
    genre = detect_genre_intro(input_text)
    guidance = get_genre_guidance(genre)
    logging.info(f"Detected genre: {genre} | Guidance: {guidance}")

    # Split into chunks (token-based)
    chunks = split_into_token_chunks(input_text, max_tokens=CHUNK_TOKENS, model=MODEL_NAME)
    logging.info(f"Total chunks: {len(chunks)}")

    # Process each chunk (reuse cache when possible)
    for i, chunk in enumerate(chunks, start=1):
        cpath = cache_chunk_path(cache_dir, i)
        if resume and cpath.exists() and cpath.stat().st_size > 0:
            logging.info(f"[{i}/{len(chunks)}] cache hit -> skip")
            cached_text = cpath.read_text(encoding="utf-8")
            if memory.update_from_text(cached_text):
                memory.save()
            continue

        logging.info(f"[{i}/{len(chunks)}] annotating...")
        recent_vocab = memory.recent(VOCAB_MEMORY_PROMPT_LIMIT)
        # Build prompt
        prompt = make_prompt(chunk, guidance, recent_vocab)

        # Call with backoff + source preservation validation
        # Retry a few times if preservation fails
        tries, success = 0, False
        last_err = None
        while tries < 3 and not success:
            tries += 1
            try:
                annotated = annotate_chunk_with_prompt(chunk, prompt)
                # Normalize footnote numbers within the chunk first (safety before global renumbering)
                annotated_norm, _ = normalize_footnotes_safe(annotated, start=1)
                cpath.write_text(annotated_norm, encoding="utf-8")
                if memory.update_from_text(annotated_norm):
                    memory.save()
                success = True
            except Exception as e:
                last_err = e
                logging.warning(f"annotate retry {tries}/3 due to: {e}")

                # After two consecutive failures (usually long timeouts), shrink the chunk and retry.
                is_timeout = "timeout" in str(e).lower()
                if tries >= 2 and is_timeout:
                    subchunks = _plan_shrunk_subchunks(chunk)
                    if subchunks:
                        logging.info(
                            f"Timeout persists; shrinking chunk {i} into {len(subchunks)} subchunks"
                        )
                        try:
                            combined_norm = _annotate_shrunk_subchunks(
                                subchunks,
                                guidance,
                                memory,
                                chunk_idx=i,
                                total_chunks=len(chunks),
                            )
                            cpath.write_text(combined_norm, encoding="utf-8")
                            success = True
                            break
                        except Exception as shrink_err:
                            last_err = shrink_err
                            logging.warning(
                                f"Fallback subchunk annotation failed: {shrink_err}"
                            )

                if success:
                    break

                time.sleep(1.2 * tries + random.uniform(0, 0.5))
        if not success:
            raise RuntimeError(f"Failed to annotate chunk {i}: {last_err}")

    # Combine chunks and renumber footnotes for the entire document
    logging.info("Combining chunks & renumbering footnotes across the document...")
    annotated_chunks = []
    for i in range(1, len(chunks) + 1):
        cpath = cache_chunk_path(cache_dir, i)
        if not cpath.exists():
            raise FileNotFoundError(f"Missing cached chunk: {cpath}")
        annotated_chunks.append(cpath.read_text(encoding="utf-8"))

    combined_chunks = []
    next_id = 1
    for chunk_text in annotated_chunks:
        chunk_norm, next_id = normalize_footnotes_safe(chunk_text, start=next_id)
        combined_chunks.append(chunk_norm)
    combined = "\n\n".join(combined_chunks)

    memory.save()

    output_path.write_text(combined, encoding="utf-8")
    logging.info(f"✅ Annotated output saved to: {output_path}")

    # Remove cache directory after success unless KEEP_CHUNKS is set
    if not KEEP_CHUNKS:
        try:
            shutil.rmtree(cache_dir)
            logging.info(f"🧹 Removed cache directory: {cache_dir}")
        except Exception as e:
            logging.warning(f"Could not remove cache directory {cache_dir}: {e}")

# =========================================
# CLI
# =========================================
def main():
    import argparse
    global CHUNK_TOKENS  # declared near the top
    p = argparse.ArgumentParser()
    p.add_argument("input_file", help="Path to the input file")
    p.add_argument("--no-resume", action="store_true", help="Ignore cache and re-run all chunks")
    p.add_argument("--chunk-tokens", type=int, default=CHUNK_TOKENS, help="Target input tokens per chunk")
    args = p.parse_args()

    CHUNK_TOKENS = args.chunk_tokens

    process_file(args.input_file, resume=not args.no_resume)

if __name__ == "__main__":
    main()
