"""Guards for an app that only listens on 127.0.0.1 but runs next to a browser.

Listening on localhost is not enough on its own: any web page open in the
browser can still send a form POST to http://127.0.0.1:8150 (cross-site
request forgery), and a hostile domain can point its DNS at 127.0.0.1 to read
our pages (DNS rebinding). TrustedHostMiddleware handles the second; this
middleware handles the first by rejecting writes whose Origin (or, failing
that, Referer) is another site.
"""

from urllib.parse import urlsplit

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import PlainTextResponse, Response

SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


class SameOriginWritesMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if request.method not in SAFE_METHODS:
            source = request.headers.get("origin") or request.headers.get("referer")
            # No header at all: not a browser (curl, tests). Browsers always
            # send Origin on cross-site POSTs.
            if source and urlsplit(source).netloc != request.headers.get("host"):
                return PlainTextResponse("Cross-site request blocked", status_code=403)
        return await call_next(request)
