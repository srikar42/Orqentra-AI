"""Public HTTPS only. Pin the validated IP while retaining TLS hostname checks."""

import ipaddress
import re
import socket
from typing import Any
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup


def target(url: str) -> tuple[str, str, str]:
    p = urlsplit(url)
    if (
        len(url) > 2048
        or p.scheme != "https"
        or p.port not in (None, 443)
        or not re.fullmatch(r"[a-zA-Z0-9.-]+", p.netloc.removesuffix(":443"))
        or not p.hostname
        or p.fragment
        or "\\" in url
        or any(ord(x) <= 32 for x in url)
    ):
        raise ValueError("Use public HTTPS")
    ips = [
        ipaddress.ip_address(a[4][0])
        for a in socket.getaddrinfo(p.hostname, 443, type=socket.SOCK_STREAM)
    ]
    if not ips or any(
        not i.is_global
        or i.is_multicast
        or i.is_reserved
        or i.is_link_local
        or (
            i.version == 6
            and (
                i.ipv4_mapped
                or i.sixtofour
                or i.teredo
                or i in ipaddress.ip_network("64:ff9b::/96")
            )
        )
        for i in ips
    ):
        raise ValueError("Private address")
    ip = next((str(i) for i in ips if i.version == 4), f"[{ips[0]}]")
    return (
        p.hostname,
        "https://" + ip,
        (p.path or "/") + ("?" + p.query if p.query else ""),
    )


def extract_website_content(url: str) -> dict[str, Any]:
    """Fetch bounded public HTML if robots permits. Redirects are refused."""
    host, origin, route = target(url)

    class Pinned(requests.adapters.HTTPAdapter):
        def init_poolmanager(self, *a, **kw):
            super().init_poolmanager(
                *a, assert_hostname=host, server_hostname=host, **kw
            )

    with requests.Session() as client:
        client.trust_env = False
        client.mount("https://", Pinned())
        client.headers.update(
            {"Host": host, "User-Agent": "Orqentra/1.0", "Accept-Encoding": "identity"}
        )

        def fetch(suffix, robots=False):
            with client.get(
                origin + suffix, allow_redirects=False, timeout=(4, 7), stream=True
            ) as r:
                if not robots and r.status_code in (301, 302, 303, 307, 308):
                    return None
                if robots and r.status_code == 404:
                    return ""
                if (
                    r.status_code != 200
                    or r.headers.get("Content-Encoding", "identity") != "identity"
                ):
                    raise ValueError("Access denied")
                if not robots and r.headers.get("Content-Type", "").split(";")[
                    0
                ] not in ("text/html", "text/plain", "text/markdown"):
                    raise ValueError("HTML, plain text or Markdown required")
                body = bytearray()
                for block in r.iter_content(16384):
                    body.extend(block)
                    if len(body) > 1500000:
                        raise ValueError("Page too large")
                return body.decode("utf-8", "replace")

        robots = RobotFileParser()
        robots.parse(fetch("/robots.txt", True).splitlines())
        if not robots.can_fetch("Orqentra", url):
            raise ValueError("Restricted")
        page = fetch(route)
        if page is None:
            return {"redirect": True}
        soup = BeautifulSoup(page, "html.parser")
    for el in soup.select("script,style,nav,footer,aside,form,noscript,iframe"):
        el.decompose()
    text = (soup.find("main") or soup.find("article") or soup).get_text(" ", strip=True)
    if not text:
        raise ValueError("Empty page")
    return dict(text=text[:100000])
