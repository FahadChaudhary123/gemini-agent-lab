"""
oauth.py — "Continue with Google" for the chat app, through Appwrite.

    browser ──/api/oauth/google──► Appwrite ──► Google ──► Appwrite
       ▲                                                      │
       └── our login cookie ◄── /api/oauth/callback?state&userId&secret

Appwrite talks to Google and checks the account; we get back a one-time (userId, secret).
Our SERVER swaps that for a session with a private Appwrite API key, reads the verified
user, then hands out the app's OWN login cookie, so everything else (limits, notes, cookie
flags) works exactly as with a password login. The Appwrite session is deleted right away:
we only needed it to learn who the user is.

Settings (environment): APPWRITE_ENDPOINT (e.g. https://fra.cloud.appwrite.io/v1),
APPWRITE_PROJECT_ID, APPWRITE_API_KEY (scopes: sessions.write, users.read, users.write).

Lessons:
  1. THE SECRET STAYS ON THE SERVER. The API key never reaches the browser; the browser
     only ever carries a one-time code that is useless after we redeem it.
  2. STATE AGAINST LOGIN-CSRF. Before sending you to Google we set a random value in a
     cookie AND in the return address. On the way back both must match. Without it, an
     attacker could send you a link that logs YOU into THEIR account, and read what you type.
  3. VERIFIED, ACTIVE ACCOUNTS ONLY. A blocked Appwrite user is refused.
"""

import os
import re
from urllib.parse import urlencode

import httpx


class OAuthError(Exception):
    pass


class AppwriteOAuth:
    def __init__(self, endpoint: str | None = None, project: str | None = None, api_key: str | None = None,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.endpoint = (endpoint or os.getenv("APPWRITE_ENDPOINT", "")).rstrip("/")
        self.project = project or os.getenv("APPWRITE_PROJECT_ID", "")
        self.api_key = api_key or os.getenv("APPWRITE_API_KEY", "")
        self._transport = transport

    @property
    def configured(self) -> bool:
        return bool(self.endpoint and self.project and self.api_key)

    def login_url(self, provider: str, success: str, failure: str) -> str:
        """Where the browser goes to sign in. No secret in it: project id and return addresses."""
        query = urlencode({"project": self.project, "success": success, "failure": failure})
        return f"{self.endpoint}/account/tokens/oauth2/{provider}?{query}"

    async def finish(self, user_id: str, secret: str) -> dict:
        """Redeem the one-time (userId, secret) → the verified user {id, email, name}."""
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", user_id or "") or not secret or len(secret) > 1024:
            raise OAuthError("malformed sign-in response")
        headers = {"X-Appwrite-Project": self.project, "X-Appwrite-Key": self.api_key}
        async with httpx.AsyncClient(base_url=self.endpoint, headers=headers, timeout=15,
                                     transport=self._transport) as http:
            r = await http.post("/account/sessions/token", json={"userId": user_id, "secret": secret})
            if r.status_code != 201 and r.status_code != 200:
                raise OAuthError(f"sign-in code rejected ({r.status_code})")
            session = r.json()
            r = await http.get(f"/users/{user_id}")
            if r.status_code != 200:
                raise OAuthError(f"could not read the user ({r.status_code})")
            user = r.json()
            # We only needed the session to prove who this is: delete it (best effort).
            if session.get("$id"):
                await http.delete(f"/users/{user_id}/sessions/{session['$id']}")
        if user.get("status") is False:
            raise OAuthError("this account is blocked")
        if not user.get("email"):
            raise OAuthError("the account has no email address")
        return {"id": user["$id"], "email": user["email"], "name": user.get("name") or ""}


def username_for(appwrite_user_id: str) -> str:
    """Our user names are ^[a-z0-9_-]{3,32}$ (they also name notes): 'g-' + the Appwrite id."""
    clean = re.sub(r"[^a-z0-9_-]", "", appwrite_user_id.lower())[:30]
    if len(clean) < 1:
        raise OAuthError("unusable user id")
    return f"g-{clean}"
