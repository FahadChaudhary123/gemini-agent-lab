"""
speed_test.py — PROOF that async is faster. No Gemini calls, no API cost.

Fetches weather for 5 cities twice:
  1. sync  — one after another (Stage 1 tools)
  2. async — all at once with asyncio.gather (Stage 2 tools)

Run:  .venv\\Scripts\\python speed_test.py
"""

import asyncio
import time

import async_tools
import tools

CITIES = ["Lahore", "Karachi", "Istanbul", "London", "Tokyo"]


def sync_version():
    for city in CITIES:
        tools.get_weather(city)


async def async_version():
    await asyncio.gather(*(async_tools.get_weather(city) for city in CITIES))
    await async_tools.close_http()


if __name__ == "__main__":
    t = time.perf_counter()
    sync_version()
    sync_time = time.perf_counter() - t
    print(f"🐢 sync  (one by one): {sync_time:.2f}s")

    t = time.perf_counter()
    asyncio.run(async_version())
    async_time = time.perf_counter() - t
    print(f"⚡ async (parallel)  : {async_time:.2f}s")

    print(f"\n→ async was {sync_time / async_time:.1f}x faster for {len(CITIES)} cities")
