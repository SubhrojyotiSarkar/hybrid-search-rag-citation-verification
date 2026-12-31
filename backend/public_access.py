"""Public demo access: daily limits for visitors who use the site without an account.

With PUBLIC_ACCESS=true, requests without a login act as a read-only visitor. Every visitor
question or search spends the site owner's Gemini quota, so each is counted per day (UTC):
- per visitor, identified by a keyed hash of their IP address (raw IPs are never stored);
- for the whole site, which is the hard limit on cost.

Limitations, stated honestly: the visitor IP is read from X-Forwarded-For (set by the
hosting proxy, e.g. Render). A client can add its own value to that header, so the per-visitor
limit can be dodged; the site-wide limit cannot. Signed-in users (admins, viewers) are not
limited.
"""

import hashlib
import hmac
import time
from dataclasses import dataclass
from datetime import UTC, datetime

from fastapi import Request

from backend.auth import Principal

PUBLIC_VISITOR = Principal("visitor", "viewer", anonymous=True)

KINDS = {
    # kind: (settings attribute per visitor, settings attribute per day, noun for messages)
    "ask": ("public_questions_per_visitor", "public_questions_per_day", "questions"),
    "search": ("public_searches_per_visitor", "public_searches_per_day", "searches"),
}


class PublicLimitReached(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("X-Forwarded-For", "")
    first = forwarded.split(",")[0].strip()
    if first:
        return first
    return request.client.host if request.client else "unknown"


def visitor_id(request: Request, secret: str) -> str:
    """A stable, non-reversible ID for the visitor's IP address."""
    return hmac.new(secret.encode("utf-8"), client_ip(request).encode("utf-8"), hashlib.sha256).hexdigest()[:32]


@dataclass
class Usage:
    used: int
    limit: int
    site_used: int
    site_limit: int

    @property
    def remaining(self) -> int:
        return max(0, min(self.limit - self.used, self.site_limit - self.site_used))


class PublicQuota:
    def __init__(self, repository, settings, secret: str, clock=time.time) -> None:
        self.repository = repository  # backend.storage.repositories.PublicUsageRepository
        self.settings = settings
        self.secret = secret
        self.clock = clock

    def _day(self) -> str:
        return datetime.fromtimestamp(self.clock(), UTC).date().isoformat()

    def usage(self, kind: str, request: Request) -> Usage:
        per_visitor, per_day, _ = KINDS[kind]
        day, visitor = self._day(), visitor_id(request, self.secret)
        return Usage(
            used=self.repository.count(kind, day, visitor), limit=getattr(self.settings, per_visitor),
            site_used=self.repository.count(kind, day), site_limit=getattr(self.settings, per_day),
        )

    def consume(self, kind: str, request: Request) -> Usage:
        """Count one use, or raise PublicLimitReached if a daily limit is used up. Uses are
        counted before the work starts, so failed attempts count too (they also cost quota)."""
        usage = self.usage(kind, request)
        noun = KINDS[kind][2]
        if usage.site_used >= usage.site_limit:
            raise PublicLimitReached(
                "public_limit_site",
                f"The public demo has used all of today's {noun} ({usage.site_limit}). Please try again tomorrow.")
        if usage.used >= usage.limit:
            raise PublicLimitReached(
                "public_limit_visitor",
                f"You have used all {usage.limit} of today's free {noun} in this demo. Please come back tomorrow.")
        self.repository.record(kind, visitor_id(request, self.secret), self._day(), self.clock())
        usage.used += 1
        usage.site_used += 1
        return usage
