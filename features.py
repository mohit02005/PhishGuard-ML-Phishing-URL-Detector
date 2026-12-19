import ipaddress
import re
from urllib.parse import urlsplit


FEATURE_NAMES = [
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "fragment_length",
    "dots_in_hostname",
    "subdomain_count",
    "hyphens_in_hostname",
    "has_ip_address",
    "has_https",
    "has_at_symbol",
    "has_port",
    "has_punycode",
    "has_suspicious_keyword",
    "is_shortened_url",
    "digit_count",
    "digit_ratio",
    "special_character_count",
    "special_character_ratio",
    "equals_count",
    "ampersand_count",
    "percent_count",
    "double_slash_in_path",
]

SUSPICIOUS_KEYWORDS = {
    "login", "signin", "verify", "update",
    "secure", "account", "banking", "confirm",
    "password", "wallet", "auth", "support",
    "recovery", "payment", "credential",
}

SHORTENER_DOMAINS = {
    "bit.ly", "tinyurl.com", "t.co",
    "is.gd", "cutt.ly", "rb.gy",
    "shorturl.at",
}


def extract_features(url):
    """Extract lexical features from a URL without visiting the website."""

    if not isinstance(url, str) or not url.strip():
        raise ValueError("URL must be a non-empty string.")

    raw_url = url.strip()
    lower_url = raw_url.lower()

    # Add a temporary scheme when one is missing.
    parse_url = (
        raw_url
        if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw_url)
        else "http://" + raw_url
    )

    try:
        parsed = urlsplit(parse_url)
        hostname = (parsed.hostname or "").lower()
        path = parsed.path or ""
        query = parsed.query or ""
        fragment = parsed.fragment or ""
        port = parsed.port
    except ValueError:
        hostname = ""
        path = ""
        query = ""
        fragment = ""
        port = None

    digits = sum(char.isdigit() for char in raw_url)
    special_chars = sum(not char.isalnum() for char in raw_url)

    try:
        ipaddress.ip_address(hostname)
        has_ip = 1
    except ValueError:
        has_ip = 0

    hostname_parts = [part for part in hostname.split(".") if part]

    has_shortener = any(
        hostname == domain or hostname.endswith("." + domain)
        for domain in SHORTENER_DOMAINS
    )

    result = {
        "url_length": len(raw_url),
        "hostname_length": len(hostname),
        "path_length": len(path),
        "query_length": len(query),
        "fragment_length": len(fragment),
        "dots_in_hostname": hostname.count("."),
        "subdomain_count": max(0, len(hostname_parts) - 2),
        "hyphens_in_hostname": hostname.count("-"),
        "has_ip_address": has_ip,
        "has_https": int(parsed.scheme.lower() == "https"),
        "has_at_symbol": int("@" in raw_url),
        "has_port": int(port is not None),
        "has_punycode": int("xn--" in hostname),
        "has_suspicious_keyword": int(
            any(word in lower_url for word in SUSPICIOUS_KEYWORDS)
        ),
        "is_shortened_url": int(has_shortener),
        "digit_count": digits,
        "digit_ratio": digits / max(1, len(raw_url)),
        "special_character_count": special_chars,
        "special_character_ratio": special_chars / max(1, len(raw_url)),
        "equals_count": raw_url.count("="),
        "ampersand_count": raw_url.count("&"),
        "percent_count": raw_url.count("%"),
        "double_slash_in_path": int("//" in path),
    }

    return result


def extract_feature_matrix(urls):
    """Convert a collection of URLs into a feature matrix."""

    import pandas as pd

    return pd.DataFrame(
        [extract_features(url) for url in urls],
        columns=FEATURE_NAMES
    )
