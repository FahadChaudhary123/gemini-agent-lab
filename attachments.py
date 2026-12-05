"""
attachments.py — pictures and documents the user adds to a chat message.

    browser ──POST /api/upload (the file's bytes)──► server ──► Gemini Files API
                                                        │         (keeps it 48 h)
            ◄── {"id": ...} ────────────────────────────┘
    browser ──POST /api/chat {"message", "files": [id]}──► the agent sees the file

Why the Files API and not the bytes in the chat history? The chat's memory is saved in
Redis after every message (server.py), and a photo would make that ~1000x bigger. A file
reference is ~100 characters. The cost: Gemini deletes files after 48 hours, so older
references are replaced by a short note (drop_expired) before the history is sent again.

Security:
  * only a few types are accepted, and the first bytes must match the claimed type,
  * the browser only ever gets OUR random id: the chat maps it back to a file
    that THIS user uploaded, so nobody can make the agent read someone else's file,
  * file names are shown as text and given to the model as data, never as instructions.
"""

import re

from google.genai import types

MAX_BYTES = 4_000_000            # Vercel refuses request bodies over 4.5 MB
MAX_FILES_PER_MESSAGE = 5
MAX_UPLOADS_PER_DAY = 50         # per user
FILE_SECONDS = 46 * 3600         # Gemini deletes uploads after 48 h; stop using them a bit earlier
FILE_ID = r"^[0-9a-f]{32}$"
FILE_CHARS = 3000                # how "big" a file counts for memory compaction (memory_agent.py)

# type → what its first bytes must look like (None = text: must be valid UTF-8 instead)
ALLOWED = {
    "image/png": (b"\x89PNG\r\n\x1a\n",),
    "image/jpeg": (b"\xff\xd8\xff",),
    "image/webp": (b"RIFF",),
    "image/gif": (b"GIF87a", b"GIF89a"),
    "application/pdf": (b"%PDF-",),
    "text/plain": None,
    "text/markdown": None,
    "text/csv": None,
}


def problem_with(data: bytes, mime: str) -> str | None:
    """Why this upload is refused, or None if it's fine."""
    if mime not in ALLOWED:
        return "Only pictures (PNG, JPEG, WebP, GIF), PDFs and text files (.txt, .md, .csv) can be added."
    if not data:
        return "The file is empty."
    if len(data) > MAX_BYTES:
        return f"The file is too big (max {MAX_BYTES // 1_000_000} MB)."
    magic = ALLOWED[mime]
    if magic is None:
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            return "This text file isn't UTF-8 text."
    elif not data.startswith(magic) or (mime == "image/webp" and data[8:12] != b"WEBP"):
        return "The file's content doesn't match its type."
    return None


def clean_name(name: str) -> str:
    """'C:\\fakepath\\My photo.jpg' → 'My photo.jpg'; no control characters, max 100 chars."""
    name = re.split(r"[\\/]", name)[-1]
    name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip()
    return name[:100] or "file"


def parts_for(files: list[dict]) -> list[types.Part]:
    """What the model sees for each attached file: a label, then the file itself."""
    parts = []
    for f in files:
        parts.append(types.Part.from_text(text=f"[The user attached a file named {f['name']!r}]"))
        parts.append(types.Part.from_uri(file_uri=f["uri"], mime_type=f["mime"]))
    return parts


def drop_expired(history: list[types.Content], still_there) -> int:
    """Replace references to files Gemini has deleted. `still_there(uri) -> bool`."""
    dropped = 0
    for content in history:
        for i, p in enumerate(content.parts or []):
            if p.file_data and not still_there(p.file_data.file_uri):
                content.parts[i] = types.Part.from_text(
                    text="[That file is no longer available: attached files are kept for 2 days. "
                         "If it is needed, ask the user to attach it again.]")
                dropped += 1
    return dropped
