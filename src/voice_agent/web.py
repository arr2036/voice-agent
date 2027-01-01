"""The web page: the files of the page, the token, and the TLS settings of the
port. `TcpServer` in `server.py` serves the page.

When `address` is not a loopback address, any program on the network can reach
the port. Any web page can also make a browser send a request to the port.
Because of both risks, every request except a request for a file of the page
must hold the token. Only the user can read the token file, and another web
page does not have the token.
"""

import argparse
import logging
import os
import secrets
import ssl
from pathlib import Path

from .config import WebSettings, web_settings_load
from .paths import WEB_TOKEN_PATH
from .server import PageFile

LOG = logging.getLogger("voice_agent.daemon")

# The page that `pnpm --dir web build` writes.
PAGE_PATH = Path(__file__).parent / "webpage"

_CONTENT_TYPES = {".html": "text/html; charset=utf-8",
                  ".js": "text/javascript; charset=utf-8",
                  ".css": "text/css; charset=utf-8",
                  ".svg": "image/svg+xml", ".png": "image/png",
                  ".webmanifest": "application/manifest+json"}

# The browser runs only scripts from the daemon, and lets the page connect only
# to the daemon.
_PAGE_FIELDS = {
    "content-security-policy":
        "default-src 'none'; script-src 'self'; style-src 'self'; "
        "img-src 'self' data:; connect-src 'self'; worker-src 'self'; "
        "manifest-src 'self'; base-uri 'none'; form-action 'none'; "
        "frame-ancestors 'none'",
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer"}

def token_read(path: Path = WEB_TOKEN_PATH) -> str:
    """Return the token, and create the token if the file does not exist."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                             0o600)
    except FileExistsError:
        return path.read_text(encoding="ascii").strip()
    with os.fdopen(descriptor, "w", encoding="ascii") as file:
        token = secrets.token_urlsafe(32)
        file.write(token + "\n")
    return token


def page_load(page_path: Path = PAGE_PATH) -> dict[str, PageFile]:
    """Return the files of the page, by the path of the request. Without a
    built page, return no file, because programs do not need the page."""
    files = {}
    for path in page_path.rglob("*"):
        if path.suffix not in _CONTENT_TYPES:
            continue
        name = f"/{path.relative_to(page_path)}"
        # The build puts a hash of the content in the name of each asset.
        caching = "public, max-age=31536000, immutable" \
            if name.startswith("/assets/") else "no-cache"
        files[name] = PageFile(path.read_bytes(), _CONTENT_TYPES[path.suffix],
                               {**_PAGE_FIELDS, "cache-control": caching})
    if "/index.html" in files:
        files["/"] = files["/index.html"]
    else:
        LOG.warning("Serving programs only, no web page in %s. Build the page "
                    "with pnpm --dir web install and pnpm --dir web build",
                    page_path)
    return files


def context_create(settings: WebSettings) -> ssl.SSLContext:
    """Return the TLS settings of the port. A connection that starts after
    the certificate changes gets the new certificate. If the new certificate
    does not load, the connection gets the old certificate."""
    def certificate_load() -> tuple[int, ssl.SSLContext]:
        loaded = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        loaded.minimum_version = ssl.TLSVersion.TLSv1_2
        loaded.set_alpn_protocols(["h2"])
        changed_at = os.stat(settings.certificate).st_mtime_ns
        loaded.load_cert_chain(settings.certificate, settings.key)
        return changed_at, loaded

    def certificate_check(connection: ssl.SSLObject, _name,
                          _context: ssl.SSLContext) -> None:
        nonlocal loaded_at, current
        try:
            if os.stat(settings.certificate).st_mtime_ns != loaded_at:
                loaded_at, current = certificate_load()
        except (OSError, ssl.SSLError) as error:
            LOG.warning("Keeping the old certificate, the new certificate "
                        "does not load: %s", error)
        connection.context = current

    loaded_at, current = certificate_load()
    first = current
    first.sni_callback = certificate_check
    return first


def main(argv: list[str] | None = None, prog: str | None = None) -> None:
    """Print the address that opens the page, or the token alone."""
    parser = argparse.ArgumentParser(
        prog=prog, description="Print the address that opens the web page. "
        "Anyone who has the address can run your calls.")
    parser.add_argument("--token", action="store_true",
                        help="print only the token, which a client on another "
                             "computer needs")
    args = parser.parse_args(argv)
    if args.token:
        print(token_read())
        return
    settings = web_settings_load()
    if settings is None:
        raise SystemExit("Exiting, config.ini has no [web] section")
    # A browser does not send the part after the # to the server.
    print(f"https://{settings.host}:{settings.port}/#{token_read()}")
