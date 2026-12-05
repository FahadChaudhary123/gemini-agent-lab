"""
memory_agent.py — Stage 5: an agent with memory that scales.

Three kinds of memory, like a person:

  1. WORKING MEMORY   — recent messages, sent in full every call (self.history)
  2. COMPACTED MEMORY — older messages squeezed into a SUMMARY (this file)
  3. KNOWLEDGE        — your documents, searched by meaning (rag.py / search_documents)
                        + notes it saved (save_note / read_notes)

Two techniques, cheapest first:
  A. TRIM old tool results (free): raw PDF passages / web pages from finished
     turns are cut down — the answer already contains what mattered.
  B. SUMMARISE old turns (one LLM call), only if history is still too big.

Why compaction? The model is stateless: every call resends the WHOLE history.
After 50 messages with web pages and PDF passages, that's huge: slow,
expensive, eventually over the model's limit, and the model gets worse at
finding what matters in a long, noisy context. So once history is too big,
we summarise the old part and keep only the recent turns word-for-word.

    before: [turn1][turn2][turn3][turn4][turn5][turn6][turn7]   ← 40,000 chars
    after:  [SUMMARY of 1-3][turn4][turn5][turn6][turn7]        ← 9,000 chars

Important detail: we cut ONLY at the start of a user turn. A tool call and its
tool result must stay together — splitting them would confuse the model (and
the API rejects a function response without its function call).
"""

import asyncio

from google.genai import types

from agent import MODEL
from async_agent import ASYNC_SYSTEM_PROMPT, AsyncAgent
from async_tools import close_http
from attachments import FILE_CHARS
from rag import get_store

KEEP_RECENT_TURNS = 3       # always keep the last N user turns word-for-word
MAX_HISTORY_CHARS = 15_000  # compact when the history is bigger than this (low on purpose, so you see it)
TRIM_TOOL_RESULTS_OVER = 800  # in finished turns, tool results longer than this get trimmed...
TRIM_KEEP_CHARS = 300         # ...down to their first 300 chars
MIN_CHARS_WORTH_SUMMARISING = 2_000  # don't spend an LLM call to compress less than this

MEMORY_SYSTEM_PROMPT = ASYNC_SYSTEM_PROMPT + """
- For questions about the user's documents, use search_documents first and cite
  the source file and page, e.g. (documents/report.pdf, page 3).
- If search_documents finds nothing relevant, say so instead of guessing.
- Your own knowledge stops at your training date and is often out of date. For anything
  that can change (news, prices, rates, sports results, who holds an office, software
  versions, any "latest", "current", "now" or "this year" question), search the web
  FIRST, with recent and/or news set, instead of answering from memory. Say how recent
  your source is (e.g. "as of 3 December 2026"). If results are older than the question
  needs, say so.
- The conversation may start with a [MEMORY] summary of earlier messages. Those
  facts are things the user told you in THIS chat: answer from them directly.
  (Saved notes are a different, permanent memory; a fact can be in MEMORY
  without being in the notes.)"""

SUMMARIZER_PROMPT = """You compress a conversation between a user and an AI assistant into
memory notes the assistant will rely on later. Keep: facts about the user, their goals and
preferences, decisions made, important results (numbers, names, file names, URLs) and open
questions. Drop: greetings, filler, and raw tool output that was already summarised in an answer.
Write compact bullet points. Merge with the previous summary if one is given."""


def _content_chars(content: types.Content) -> int:
    """Rough size of one message (text, tool calls and tool results)."""
    total = 0
    for p in content.parts or []:
        if p.text:
            total += len(p.text)
        elif p.function_call:
            total += len(str(p.function_call.args))
        elif p.function_response:
            total += len(str(p.function_response.response))
        elif p.file_data:
            # An attached picture/PDF has no text, but it is resent (and paid for) on every
            # call, so it counts, and old ones eventually get summarised away.
            total += FILE_CHARS
    return total


def _render(content: types.Content) -> str:
    """One message as plain text for the summarizer."""
    lines = []
    for p in content.parts or []:
        if p.text and not p.thought:
            who = "User" if content.role == "user" else "Assistant"
            lines.append(f"{who}: {p.text}")
        elif p.function_call:
            lines.append(f"(assistant used tool {p.function_call.name}({dict(p.function_call.args or {})}))")
        elif p.function_response:
            result = str((p.function_response.response or {}).get("result", ""))
            lines.append(f"(tool {p.function_response.name} returned: {result[:300]}...)")
        elif p.file_data:
            lines.append(f"(the user attached a {p.file_data.mime_type} file)")
    return "\n".join(lines)


class MemoryAgent(AsyncAgent):
    def __init__(self):
        super().__init__(system_prompt=MEMORY_SYSTEM_PROMPT)
        self.summary = ""  # everything older than the recent turns, compressed

    def history_chars(self) -> int:
        return sum(_content_chars(c) for c in self.history)

    def _user_turn_starts(self) -> list[int]:
        """Indexes where a real user turn starts (user TEXT, not a tool result).
        These are the only safe places to cut the history."""
        first = 2 if self.summary else 0  # skip the summary message pair
        return [i for i, c in enumerate(self.history) if i >= first and c.role == "user"
                and any(p.text for p in c.parts or [])]

    async def run(self, user_message: str, files: list[types.Part] | None = None) -> str:
        answer = await super().run(user_message, files)
        self.trim_old_tool_results()
        await self.maybe_compact()
        return answer

    def trim_old_tool_results(self):
        """TECHNIQUE 1 — cheap, no LLM call. Big tool results (PDF passages, web
        pages) are only needed while the model writes its answer. In FINISHED
        turns the answer already contains what mattered, so we shrink the raw
        output. This alone often removes most of the history's size."""
        starts = self._user_turn_starts()
        if not starts:
            return
        last_turn = starts[-1]  # don't touch the turn that just happened
        for content in self.history[:last_turn]:
            for p in content.parts or []:
                fr = p.function_response
                if not fr or not fr.response:
                    continue
                result = str(fr.response.get("result", ""))
                if len(result) > TRIM_TOOL_RESULTS_OVER:
                    fr.response = {"result": result[:TRIM_KEEP_CHARS]
                                   + f"... [trimmed {len(result) - TRIM_KEEP_CHARS:,} chars: old tool output]"}

    async def maybe_compact(self):
        """TECHNIQUE 2 — costs one LLM call. If history is STILL too big,
        summarise the old turns."""
        starts = self._user_turn_starts()
        size = self.history_chars()
        if size <= MAX_HISTORY_CHARS or len(starts) <= KEEP_RECENT_TURNS:
            return
        cut = starts[-KEEP_RECENT_TURNS]
        old = self.history[(2 if self.summary else 0):cut]
        recent = self.history[cut:]
        if sum(_content_chars(c) for c in old) < MIN_CHARS_WORTH_SUMMARISING:
            # The bulk is in the RECENT turns (kept anyway). Summarising a few
            # hundred chars would cost an LLM call and save nothing.
            return

        transcript = "\n".join(_render(c) for c in old)
        prompt = (f"Previous summary:\n{self.summary or '(none)'}\n\n"
                  f"New conversation part to add:\n{transcript}")
        response = await self._generate(
            contents=[types.Content(role="user", parts=[types.Part.from_text(text=prompt)])],
            config=types.GenerateContentConfig(system_instruction=SUMMARIZER_PROMPT),
        )
        self.summary = (response.text or "").strip()
        self.history = [
            types.Content(role="user", parts=[types.Part.from_text(
                text="[MEMORY — summary of the earlier part of THIS conversation. Everything "
                     "below is already known; answer from it directly, no tool lookup needed.]\n"
                     f"{self.summary}")]),
            types.Content(role="model", parts=[types.Part.from_text(
                text="Understood — I remember all of this and will use it.")]),
            *recent,
        ]
        print(f"  🗜️  memory summarised: {size:,} → {self.history_chars():,} chars "
              f"(kept last {KEEP_RECENT_TURNS} turns word-for-word)")

    def reset(self):
        super().reset()
        self.summary = ""


async def main():
    agent = MemoryAgent()
    print("📚 Checking document index...")
    print("   " + await (await get_store()).update())
    print(f"🧠 Memory agent ready (model: {MODEL}).")
    print("   Commands: 'memory' = show what it remembers, 'reset' = forget all, 'exit' = quit\n")
    try:
        while True:
            try:
                user = (await asyncio.to_thread(input, "You: ")).strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user:
                continue
            cmd = user.lower()
            if cmd in {"exit", "quit"}:
                break
            if cmd == "reset":
                agent.reset()
                print("🧹 Memory cleared.\n")
                continue
            if cmd == "memory":
                print(f"\n📏 history: {len(agent.history)} messages, {agent.history_chars():,} chars "
                      f"(compacts above {MAX_HISTORY_CHARS:,})")
                print(f"🗜️  summary:\n{agent.summary or '(nothing compacted yet)'}\n")
                continue
            try:
                print(f"Agent: {await agent.run(user)}\n")
            except Exception as e:
                print(f"⚠️  Error: {type(e).__name__}: {e}\n")
    finally:
        await close_http()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
