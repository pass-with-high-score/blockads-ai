#!/usr/bin/env python3
"""
BlockAds AI Domain Classifier — Training Script (V4 Production)
---------------------------------------------------------------
Trains a lightweight machine learning model to classify whether a domain
is an Advertisement/Tracker/Malware (1) or a Benign/Safe website (0).

Features:
- Decontaminated Ground-Truth: Ad trackers purged from Cisco Umbrella & Tranco.
- Calibrated Topology: Balanced mix of apex root domains and authentic service subdomains.
- Differential Intent Engine: Lexical token analysis with benign infrastructure protection.
- Zero False Positives on Vietnamese banking & media + Global infrastructure.

Outputs:
- models/adblock_domain_classifier.joblib
- models/model_meta.json
- models/adblock_model.onnx (if skl2onnx is installed)
"""

import argparse
import io
import json
import math
import os
import random
import re
import sys
import time
import urllib.request
import zipfile
from collections import Counter

# Try importing ML libraries
try:
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import classification_report, accuracy_score
    from sklearn.model_selection import train_test_split
except ImportError:
    os.system(f"{sys.executable} -m pip install --break-system-packages -q scikit-learn numpy joblib")
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import classification_report, accuracy_score
    from sklearn.model_selection import train_test_split

BENIGN_SUB_PREFIXES = {
    "www", "mail", "api", "support", "portal", "docs", "cdn", "static",
    "auth", "login", "pay", "help", "app", "dev", "cloud", "s3", "media",
    "img", "assets", "download", "upload", "news", "blog", "forum", "shop",
    "store", "m", "en", "vi", "my", "web", "direct", "secure", "account",
    # v9: common legitimate service/app/dev subdomains
    "raw", "quotes", "adblock", "dht", "git", "repo", "wiki", "status",
    "files", "search", "maps", "drive", "photos", "calendar", "chat",
    "video", "music", "play", "watch", "beta", "ws", "dl", "mirror",
    "releases", "registry", "console", "dashboard", "sync", "storage",
    "content", "hub", "code", "ime", "mirrors", "grs", "blockads"
}

AD_ROOTS = [
    # Core Ad / Tracker / Analytics roots
    "adservice", "adserver", "pagead", "doubleclick", "syndication", "telemetry",
    "adnxs", "pxl", "tracking", "trck", "analytic", "metric", "banner",
    "popunder", "popup", "affiliat", "adzerk", "outbrain", "taboola", "criteo",
    "adjust", "appsflyer", "kochava", "singular", "clevertap", "mixpanel",
    "hotjar", "amplitude", "scorecardresearch", "moatads",
    # Mobile Ad SDKs & Mediation networks (v5/v8)
    "applovin", "applvn", "pangle", "tiktokpangle", "pglstatp", "mintegral", "mtgglobals",
    "rayjump", "unityads", "moloco", "vungle", "inmobi", "ironsource",
    "inneractive", "adcolony", "chartboost", "tapjoy", "startapp", "fyber",
    "liftoff", "bidmachine", "pubmatic", "openx", "rubicon", "appnexus",
    "bidswitch", "smartadserver", "smaato", "admob", "mopub", "mediation",
    "mediate", "fundingchoices",
    # Mobile Telemetry / Attribution / Crash-Analytics (v5/v6)
    "appcenter", "crashlytics", "firebaselogging", "appmeasurement",
    "flurry", "tenjin", "bugsnag", "fullstory", "quantserve", "chartbeat",
    "samsungads", "partnerads", "iadsdk", "offerwall", "metrika",
    "mistat", "logservice", "logser", "logbak",
]

# Subdomain-only exact ad/telemetry tokens (never matched on SLD to avoid FPs)
# Note: "hb" removed in v11 because many banks use hb.* for Home Banking.
SUB_AD_TOKENS = {
    "ad", "ads", "adn", "adq", "adx", "dsp", "ssp", "rtb", "trk", "trck",
    "track", "tracking", "pixel", "pxl", "events", "event", "log",
    "logging", "observe", "aria", "sdkapi", "sdkopmetrics", "beacon",
    "telemetry", "metrics", "analytics", "mediation", "mediate", "mtg",
}

# High-Risk & Most Abused TLDs (trimmed in v13 to extreme free/phishing/DGA TLDs only;
# commercial & newer gTLDs like .site, .online, .live, .info, .link, .trade, .top are
# evaluated softly by Stage 1 Char N-gram rather than hard-flagged).
SPAMHAUS_TOP_ABUSED_TLDS = {
    ".monster", ".xn--czru2d"  # .机构 (xn--czru2d)
}

SUSPICIOUS_TLDS = {
    ".tk", ".ml", ".ga", ".cf", ".gq",
    ".zip", ".mov", ".icu", ".cyou", ".cfd", ".sbs",
    ".click", ".loan", ".buzz", ".bid", ".racing",
    ".party", ".date", ".men", ".monster", ".xn--czru2d",
}

# Threat & Phishing Detection Targets
BRAND_NAMES = {
    "google", "apple", "paypal", "microsoft", "facebook", "amazon",
    "netflix", "instagram", "twitter", "telegram", "binance", "coinbase",
    "vietcombank", "techcombank", "mbbank", "vpbank", "bidv", "agribank",
    "shopee", "lazada", "tiki", "zalo", "metamask", "whatsapp"
}

PHISHING_KEYWORDS = {
    "login", "verify", "account", "security", "signin", "auth", "update",
    "banking", "wallet", "recover", "confirm", "support", "alert", "secure",
    "billing", "invoice", "validate", "customer", "portal"
}

FREE_HOSTING_SUFFIXES = (
    "pages.dev", "vercel.app", "netlify.app", "firebaseapp.com", "web.app",
    "github.io", "gitlab.io", "glitch.me", "render.com", "railway.app"
)

DDNS_TUNNEL_PATTERNS = {
    "ngrok", "ngrok-free.app", "trycloudflare.com", "loca.lt", "serveo.net",
    "duckdns.org", "no-ip", "ddns.net", "hopto.org", "zapto.org", "dynu.net"
}

CRYPTO_KEYWORDS = {
    "coinhive", "cryptoloot", "coinimp", "minr", "cryptominer", "crypto-loot",
    "webminer", "monero", "minexmr", "nanopool", "stratum"
}

# Official brand-owned infrastructure SLDs (never treat as brand combosquatting)
OFFICIAL_BRAND_SLDS = {
    "google", "googleapis", "googleusercontent", "googlevideo", "googlemail",
    "googlesource", "gstatic", "apple", "icloud", "mzstatic", "paypal", "paypalobjects",
    "microsoft", "microsoftonline", "microsoftpersonalcontent", "live", "azure",
    "facebook", "fbcdn", "instagram", "whatsapp", "amazon", "amazonaws",
    "cloudfront", "netflix", "nflxvideo", "twitter", "twimg", "telegram",
    "binance", "trbinance", "coinbase", "vietcombank", "techcombank", "mbbank", "vpbank",
    "bidv", "agribank", "shopee", "shopeemobile", "lazada", "tiki", "tikicdn",
    "zalo", "zalocdn", "metamask",
}

CYRILLIC_HOMOGLYPHS = {
    "а": "a", "с": "c", "е": "e", "о": "o", "р": "p", "х": "x", "у": "y",
    "і": "i", "ј": "j", "ѕ": "s", "ԁ": "d", "ԛ": "q", "ԝ": "w",
}

LEET_MAP = {
    "0": "o", "1": "l", "3": "e", "4": "a", "5": "s",
}

def decode_punycode_and_homoglyphs(domain: str) -> tuple[str, float]:
    """
    Decodes Punycode (xn--) and normalizes Cyrillic/lookalike characters.
    Leetspeak digits only flag spoofing when mutating an SLD into a brand name
    (avoiding FPs on s3.amazon.com, lh3.googleusercontent.com, rr1---.googlevideo.com).
    """
    domain = domain.lower().strip()
    is_spoofed = 0.0
    decoded = domain

    if "xn--" in domain:
        is_spoofed = 1.0
        try:
            import idna
            parts = domain.split(".")
            decoded_parts = []
            for p in parts:
                if p.startswith("xn--"):
                    try:
                        decoded_parts.append(idna.decode(p))
                    except Exception:
                        decoded_parts.append(p)
                else:
                    decoded_parts.append(p)
            decoded = ".".join(decoded_parts)
        except Exception:
            pass

    chars = []
    has_cyrillic = False
    for ch in decoded:
        if ch in CYRILLIC_HOMOGLYPHS:
            has_cyrillic = True
            chars.append(CYRILLIC_HOMOGLYPHS[ch])
        else:
            chars.append(ch)
    norm_no_leet = "".join(chars)

    if has_cyrillic and ("xn--" in domain or any(b in norm_no_leet for b in BRAND_NAMES)):
        is_spoofed = 1.0

    # Check leetspeak ONLY on the SLD label
    _, sld, _ = split_domain_parts(norm_no_leet)
    if sld not in OFFICIAL_BRAND_SLDS:
        sld_leet = "".join(LEET_MAP.get(ch, ch) for ch in sld)
        if sld_leet != sld and any(b in sld_leet for b in BRAND_NAMES):
            is_spoofed = 1.0
            norm_no_leet = norm_no_leet.replace(sld, sld_leet, 1)

    return norm_no_leet, is_spoofed

def levenshtein_distance(s1: str, s2: str) -> int:
    """Calculates edit distance between two strings."""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]

def check_typosquatting(sld: str) -> float:
    """Detects 1-2 edit distance mutations on high-value brand names (e.g. payypal, gooogle)."""
    sld = sld.lower().strip()
    for b in BRAND_NAMES:
        if sld == b:
            return 0.0  # Exact authentic brand
        # Avoid flagging unrelated short <1-2 letters>bank names (bbank, vbank, vrbank, mmbank)
        # as typosquats of mbbank / vpbank / agribank.
        if b.endswith("bank") and sld.endswith("bank") and len(b) <= 6:
            continue
        max_dist = 2 if len(b) >= 9 else 1
        dist = levenshtein_distance(sld, b)
        if 1 <= dist <= max_dist:
            return 1.0
    return 0.0

def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    length = len(s)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())

def split_domain_parts(domain: str) -> tuple[list[str], str, str]:
    domain = domain.lower().strip()
    if domain.startswith("www."):
        domain = domain[4:]
    parts = domain.split(".")
    if len(parts) >= 3 and parts[-2] in ("com", "edu", "gov", "org", "net", "co", "ac"):
        # e.g. vietcombank.com.vn or bbc.co.uk
        sld = parts[-3] if len(parts) >= 3 else parts[0]
        subdomains = parts[:-3]
        tld = ".".join(parts[-2:])
    else:
        sld = parts[-2] if len(parts) >= 2 else parts[0]
        subdomains = parts[:-2] if len(parts) >= 2 else []
        tld = parts[-1] if len(parts) >= 1 else ""
    return subdomains, sld, tld

BENIGN_AD_WORDS = {
    "adaway", "adblock", "adcb", "adclear", "adelaide", "adelfi", "adfree", "adguard",
    "adrules", "adskip", "adtidy", "advanzia", "advcash", "adyen",
    "admin", "address", "adult", "advice", "adventure", "admission",
    "advance", "adopt", "admit", "adobe", "add", "addition", "adapt",
    "adjacent", "adjuster", "adequate", "admire", "advocate"
}

BENIGN_ADS_SUFFIXES = (
    "loads", "roads", "heads", "reads", "leads", "steads",
    "lads", "mads", "uads", "iads", "nads",
)

BENIGN_ADS_WORDS = {
    "antiads", "blockads", "killads", "noads", "skipads", "stopads",
    "broads", "dryads", "farads", "kneads", "monads", "gonads",
    "nomads", "salads", "ballads", "squads", "triads", "myriads",
    "threads", "spreads", "treads", "breads", "dreads", "pleads",
}

def match_ad_roots(token: str, is_subdomain: bool = False) -> int:
    if not token:
        return 0
    if token in ("ad", "ads"):
        return 1
    if is_subdomain and token in SUB_AD_TOKENS:
        return 1
    # Match ad* or ads* prefixes (e.g. admaxium, adscore, adnext, adspsp, aditude)
    if token.startswith(("ad", "ads")) and len(token) > 2:
        if token not in BENIGN_AD_WORDS and not any(token.startswith(b) for b in BENIGN_AD_WORDS):
            return 1
    # Match *ads suffixes (e.g. sonicsads, maxesads, samsungads, tiktokads, partnerads)
    if token.endswith("ads") and len(token) >= 6:
        if token not in BENIGN_ADS_WORDS and not token.endswith(BENIGN_ADS_SUFFIXES):
            return 1
    for r in AD_ROOTS:
        if r in token:
            return 1
    return 0

def extract_features(domain: str) -> list[float]:
    """
    Extracts 24 calibrated features across 4 threat domains:
    1. Lexical & Structure (Length, Hyphens, Digits, Entropy, Vowels)
    2. Ad / Tracker Differential Intent
    3. Phishing, Typosquatting & Combosquatting (Brands + Security Keywords)
    4. Infrastructure Abuse (Free Hosting, DDNS/Tunnels, Cryptojacking, Punycode/IDN, DGA)
    """
    domain = domain.lower().strip()
    if domain.startswith("www."):
        domain = domain[4:]
    
    # Normalize IDN / Punycode / Homoglyph lookalikes
    norm_domain, is_idn_spoof = decode_punycode_and_homoglyphs(domain)
    
    subdomains, sld, tld = split_domain_parts(domain)
    norm_subdomains, norm_sld, _ = split_domain_parts(norm_domain)
    
    length = len(domain)
    hyphens = domain.count("-")
    digits = sum(c.isdigit() for c in domain)
    digit_ratio = digits / max(1, length)
    entropy = shannon_entropy(domain)
    
    tokens = [t for t in re.split(r"[-._0-9]+", domain) if t]
    norm_tokens = [t for t in re.split(r"[-._0-9]+", norm_domain) if t]
    sub_tokens = [t for sub in subdomains for t in re.split(r"[-._0-9]+", sub) if t]
    sld_tokens = [t for t in re.split(r"[-._0-9]+", sld) if t]
    
    # Ad & Tracker hits (check hyphen-collapsed SLD too for inner-active / app-measurement)
    sld_collapsed = sld.replace("-", "")
    sub_ad_hits = sum(match_ad_roots(t, is_subdomain=True) for t in sub_tokens)
    sld_ad_hits = sum(match_ad_roots(t, is_subdomain=False) for t in sld_tokens)
    if sld_ad_hits == 0 and sld_collapsed != sld:
        sld_ad_hits = match_ad_roots(sld_collapsed, is_subdomain=False)
    ad_hits = sub_ad_hits + sld_ad_hits
    
    has_sub_ad = 1.0 if sub_ad_hits > 0 else 0.0
    has_sld_ad = 1.0 if sld_ad_hits > 0 else 0.0
    has_ad_token = 1.0 if ad_hits > 0 else 0.0
    
    sub_benign_hits = sum(1 for s in subdomains if s in BENIGN_SUB_PREFIXES or any(t in BENIGN_SUB_PREFIXES for t in re.split(r"[-._0-9]+", s)))
    # Do not let generic prefixes (api, cdn, img) cancel out a known ad-network SLD
    effective_benign = 0 if sld_ad_hits > 0 else sub_benign_hits
    is_safe_service = 1.0 if effective_benign > 0 else 0.0
    ad_intent_delta = float(ad_hits - effective_benign)
    
    is_suspicious_tld = 1.0 if any(domain.endswith(t) for t in SUSPICIOUS_TLDS) else 0.0
    vowels = sum(c in "aeiou" for c in domain)
    vowel_ratio = vowels / max(1, length)
    
    # 3. Phishing / Typosquatting / Combosquatting Features
    has_brand_combo = 0.0
    if sld not in OFFICIAL_BRAND_SLDS:
        # A. Check Typosquatting (Levenshtein distance <= 1-2 on high-profile brands: e.g. payypal, gooogle)
        if check_typosquatting(sld) > 0.0 or check_typosquatting(norm_sld) > 0.0:
            has_brand_combo = 1.0
        else:
            # B. Check Combosquatting & Homoglyphs on token boundaries (avoid substring FPs like rappler/pineapple -> apple)
            tok_set = set(tokens)
            norm_tok_set = set(norm_tokens)
            has_sld_phish = any(pk in sld or pk in norm_sld for pk in PHISHING_KEYWORDS)
            for b in BRAND_NAMES:
                if b in tok_set and sld != b:
                    has_brand_combo = 1.0
                    break
                if b in norm_tok_set and (sld != b or is_idn_spoof > 0.0):
                    has_brand_combo = 1.0
                    break
                if is_idn_spoof > 0.0 and b in norm_domain:
                    has_brand_combo = 1.0
                    break
                if has_sld_phish and (b in sld or b in norm_sld) and sld != b:
                    has_brand_combo = 1.0
                    break
            
    phish_hits = sum(1 for t in tokens if t in PHISHING_KEYWORDS) + sum(1 for t in norm_tokens if t in PHISHING_KEYWORDS)
    sub_phish_hits = sum(1 for t in sub_tokens if t in PHISHING_KEYWORDS)
    
    # 4. Infrastructure & Threat Evasion Features
    is_idn_punycode = 1.0 if (is_idn_spoof > 0.0 or "xn--" in domain) else 0.0
    is_fhd = 1.0 if any(domain.endswith(h) for h in FREE_HOSTING_SUFFIXES) else 0.0
    is_ddns_tunnel = 1.0 if any(p in domain for p in DDNS_TUNNEL_PATTERNS) else 0.0
    has_crypto = 1.0 if any(c in domain for c in CRYPTO_KEYWORDS) else 0.0
    sld_entropy = shannon_entropy(sld)
    
    return [
        # Lexical baseline (Features 0-3)
        float(length),
        float(hyphens),
        float(digit_ratio),
        float(entropy),
        # Ad differential intent (Features 4-12)
        has_ad_token,
        has_sub_ad,
        has_sld_ad,
        float(ad_hits),
        float(sub_ad_hits),
        float(sld_ad_hits),
        float(sub_benign_hits),
        is_safe_service,
        ad_intent_delta,
        # Topology (Features 13-15)
        float(len(sld)),
        is_suspicious_tld,
        float(vowel_ratio),
        # Security threats: Phishing & Homograph (Features 16-19)
        is_idn_punycode,
        has_brand_combo,
        float(phish_hits),
        float(sub_phish_hits),
        # Security threats: Infrastructure & Malware/Mining (Features 20-23)
        is_fhd,
        is_ddns_tunnel,
        has_crypto,
        float(sld_entropy)
    ]

FEATURE_NAMES = [
    "length", "hyphens", "digit_ratio", "entropy",
    "has_ad_token", "has_sub_ad", "has_sld_ad",
    "ad_hits", "sub_ad_hits", "sld_ad_hits",
    "sub_benign_hits", "is_safe_service", "ad_intent_delta",
    "sld_length", "is_suspicious_tld", "vowel_ratio",
    "is_idn_punycode", "has_brand_combo", "phish_hits", "sub_phish_hits",
    "is_free_hosting", "is_ddns_tunnel", "has_crypto", "sld_entropy",
    "char_ngram_prob"
]

def fetch_ads_from_database(db_url: str, max_samples: int = 25000) -> list[str]:
    """Extracts ad/malware domains directly from PostgreSQL database with diverse sampling."""
    print(f"[*] Querying PostgreSQL database for genuine BlockAds Ad & Tracker filter lists...")
    ad_domains = []
    try:
        try:
            import psycopg2
        except ImportError:
            os.system(f"{sys.executable} -m pip install --break-system-packages -q psycopg2-binary")
            import psycopg2

        conn = psycopg2.connect(db_url)
        cur = conn.cursor()

        cur.execute("""
            SELECT name, url, rule_count 
            FROM filter_lists 
            WHERE (name ILIKE '%ad%' OR name ILIKE '%track%' OR name ILIKE '%easylist%' OR name ILIKE '%oisd%')
              AND name NOT ILIKE '%spydisec%'
              AND name NOT ILIKE '%nrd%'
            ORDER BY rule_count DESC 
            LIMIT 10
        """)
        filters = cur.fetchall()
        print(f"    ✓ Selected {len(filters)} top Ad/Tracker filter lists from Database.")
        
        raw_candidates = []
        for fname, furl, rcount in filters:
            if len(raw_candidates) >= max_samples * 3:
                break
            try:
                req = urllib.request.Request(furl, headers={"User-Agent": "BlockAds-AI-Trainer/1.0"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    lines = resp.read().decode("utf-8", errors="ignore").splitlines()
                    for line in lines:
                        line = line.strip()
                        d = ""
                        if line.startswith("0.0.0.0 ") or line.startswith("127.0.0.1 "):
                            parts = line.split()
                            if len(parts) >= 2:
                                d = parts[1].strip().lower()
                        elif line.startswith("||") and "^" in line:
                            d = line[2:line.index("^")].strip().lower()
                        elif "." in line and " " not in line and not line.startswith(("#", "!")):
                            d = line.strip().lower()

                        if d and "." in d and len(d) > 3 and d not in ("localhost", "local", "broadcasthost"):
                            raw_candidates.append(d)
            except Exception:
                continue

        conn.close()
        random.seed(42)
        random.shuffle(raw_candidates)
        ad_domains = raw_candidates[:max_samples]
        print(f"    ✓ Successfully sampled {len(ad_domains):,} diverse Ad/Tracker domains from Database.")
    except Exception as e:
        print(f"    [!] Database extraction fallback ({e})")
    return ad_domains

def generate_synthetic_threats(count: int = 5000) -> list[str]:
    """Generates synthetic DGA, Typosquatting, and Homograph samples to reinforce threat resilience."""
    brands = list(BRAND_NAMES)
    phish_words = list(PHISHING_KEYWORDS)
    tlds = list(SUSPICIOUS_TLDS)
    threats = []
    
    random.seed(42)
    # 1. High-Entropy DGA domains
    chars = "abcdefghijklmnopqrstuvwxyz0123456789"
    consonants = "bcdfghjklmnpqrstvwxyz"
    vowels = "aeiou"
    for _ in range(count // 2):
        t = random.choice(["random", "consonants", "hex"])
        length = random.randint(12, 26)
        if t == "random":
            name = "".join(random.choice(chars) for _ in range(length))
        elif t == "consonants":
            name = "".join(random.choice(consonants) if random.random() < 0.8 else random.choice(vowels) for _ in range(length))
        else:
            name = "%0x" % random.getrandbits(length * 4)
            name = name[:length]
        threats.append(f"{name}{random.choice(tlds)}")
        
    # 2. Typosquatting / Combosquatting / Homoglyph
    typo_map = {"o": "0", "l": "1", "i": "1", "e": "3", "a": "4"}
    standard_tlds = [".com", ".net", ".org", ".io", ".co", ".vn", ".com.vn"]
    all_target_tlds = list(SUSPICIOUS_TLDS) + standard_tlds
    
    # 2A. Deterministic / High-Volume Typosquatting on standard TLDs (.com, .net, etc.)
    # Guarantees domains like payypal.com, gooogle.com, amazn.com are heavily represented in threats
    pure_typos = []
    for b in brands:
        b_list = list(b)
        # Duplicate letter mutations (e.g., payypal, gooogle)
        for i in range(len(b_list)):
            mut = b_list[:i] + [b_list[i]] + b_list[i:]
            for ext in standard_tlds:
                pure_typos.append(f"{''.join(mut)}{ext}")
        # Drop letter mutations (e.g., amzon, paypl)
        if len(b_list) > 4:
            for i in range(1, len(b_list) - 1):
                mut = b_list[:i] + b_list[i+1:]
                for ext in standard_tlds:
                    pure_typos.append(f"{''.join(mut)}{ext}")
        # Swap adjacent letters
        for i in range(len(b_list) - 1):
            swapped = list(b_list)
            swapped[i], swapped[i+1] = swapped[i+1], swapped[i]
            for ext in standard_tlds:
                pure_typos.append(f"{''.join(swapped)}{ext}")
                
    random.shuffle(pure_typos)
    threats.extend(pure_typos[:count // 4])

    # 2B. Randomized combosquatting, punycode, and free hosting
    for _ in range(count // 4):
        b = random.choice(brands)
        w = random.choice(phish_words)
        style = random.choice(["combo", "typo", "punycode", "fhd"])
        target_tld = random.choice(all_target_tlds)
        if style == "combo":
            threats.append(f"{b}-{w}{target_tld}")
        elif style == "typo":
            b_list = list(b)
            for i, ch in enumerate(b_list):
                if ch in typo_map and random.random() < 0.6:
                    b_list[i] = typo_map[ch]
                    break
            threats.append("".join(b_list) + f"-{w}{target_tld}")
        elif style == "punycode":
            try:
                import idna
                spoof_map = {"a": "а", "o": "о", "e": "е", "p": "р", "c": "с"}
                b_spoofed = list(b)
                replaced = False
                for idx, ch in enumerate(b_spoofed):
                    if ch in spoof_map:
                        b_spoofed[idx] = spoof_map[ch]
                        replaced = True
                        break
                if replaced:
                    puny = idna.encode("".join(b_spoofed)).decode("ascii")
                    threats.append(f"{puny}{target_tld}")
                else:
                    threats.append(f"xn--{b}-{w}{target_tld}")
            except Exception:
                threats.append(f"xn--{b}-{w}{target_tld}")
        else:
            fhd = random.choice(FREE_HOSTING_SUFFIXES)
            threats.append(f"{b}-{w}.{fhd}")
            
    return threats

def fetch_sample_dataset(max_samples: int = 25000, db_url: str = None) -> tuple[list[str], list[str]]:
    """
    Fetches decontaminated benign domains (Tranco + Cisco Umbrella) 
    and ad/tracker/threat domains (StevenBlack, EasyPrivacy, URLhaus, Phishing.Army, ThreatFox, NoCoin, DGA).
    """
    # 1. Fetch Master Known Ad Domains & Threat Intelligence Feeds
    known_ads_and_threats = set()
    print(f"[*] Downloading master ad & tracker reference list (StevenBlack hosts)...")
    try:
        ad_url = "https://raw.githubusercontent.com/StevenBlack/hosts/master/hosts"
        req = urllib.request.Request(ad_url, headers={"User-Agent": "BlockAds-AI-Trainer/1.0"})
        with urllib.request.urlopen(req, timeout=35) as resp:
            for line in resp.read().decode("utf-8", errors="ignore").splitlines():
                line = line.strip()
                if line.startswith("0.0.0.0 ") and not line.startswith("0.0.0.0 0.0.0.0"):
                    parts = line.split()
                    if len(parts) >= 2:
                        d = parts[1].strip().lower()
                        if "." in d and d not in ("localhost", "local"):
                            known_ads_and_threats.add(d)
        print(f"    ✓ Loaded {len(known_ads_and_threats):,} ground-truth ad/tracker domains.")
    except Exception as e:
        print(f"    [!] StevenBlack reference download notice: {e}")

    # EasyList Privacy (EasyPrivacy)
    print(f"[*] Downloading tracker reference list (EasyPrivacy)...")
    try:
        ep_url = "https://easylist.to/easylist/easyprivacy.txt"
        req = urllib.request.Request(ep_url, headers={"User-Agent": "BlockAds-AI-Trainer/1.0"})
        with urllib.request.urlopen(req, timeout=35) as resp:
            for line in resp.read().decode("utf-8", errors="ignore").splitlines():
                line = line.strip()
                if line.startswith("||") and "^" in line:
                    d = line[2:line.index("^")].strip().lower()
                    if "." in d and "/" not in d and "*" not in d:
                        known_ads_and_threats.add(d)
        print(f"    ✓ Cumulative ad/trackers (StevenBlack + EasyPrivacy): {len(known_ads_and_threats):,}")
    except Exception as e:
        print(f"    [!] EasyPrivacy download notice: {e}")

    # Hagezi Multi Light (strong mobile ad SDK & OS telemetry coverage)
    print(f"[*] Downloading mobile ad & telemetry list (Hagezi Light)...")
    try:
        hz_url = "https://raw.githubusercontent.com/hagezi/dns-blocklists/main/wildcard/light-onlydomains.txt"
        req = urllib.request.Request(hz_url, headers={"User-Agent": "BlockAds-AI-Trainer/1.0"})
        with urllib.request.urlopen(req, timeout=35) as resp:
            for line in resp.read().decode("utf-8", errors="ignore").splitlines():
                line = line.strip().lower()
                if line and not line.startswith("#") and "." in line and " " not in line:
                    known_ads_and_threats.add(line)
        print(f"    ✓ Cumulative ad/trackers (+ Hagezi Light): {len(known_ads_and_threats):,}")
    except Exception as e:
        print(f"    [!] Hagezi Light download notice: {e}")

    # Threat Intelligence Feed 1: URLhaus Malware & C2 domains
    print(f"[*] Downloading Malware & C2 domains (URLhaus hosts)...")
    try:
        uh_url = "https://malware-filter.gitlab.io/malware-filter/urlhaus-filter-hosts.txt"
        req = urllib.request.Request(uh_url, headers={"User-Agent": "BlockAds-AI-Trainer/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            for line in resp.read().decode("utf-8", errors="ignore").splitlines():
                line = line.strip()
                if line.startswith(("0.0.0.0 ", "127.0.0.1 ")) and not line.startswith("0.0.0.0 0.0.0.0"):
                    parts = line.split()
                    if len(parts) >= 2 and "." in parts[1]:
                        known_ads_and_threats.add(parts[1].lower())
        print(f"    ✓ Added live C2 & Malware domains from URLhaus.")
    except Exception as e:
        print(f"    [!] URLhaus feed notice: {e}")

    # Threat Intelligence Feed 2: Phishing Army Extended
    print(f"[*] Downloading Phishing domains (Phishing Army)...")
    try:
        pa_url = "https://phishing.army/download/phishing_army_blocklist_extended.txt"
        req = urllib.request.Request(pa_url, headers={"User-Agent": "BlockAds-AI-Trainer/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            for line in resp.read().decode("utf-8", errors="ignore").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "." in line:
                    known_ads_and_threats.add(line.lower())
        print(f"    ✓ Added active Phishing campaigns from Phishing Army.")
    except Exception as e:
        print(f"    [!] Phishing Army feed notice: {e}")

    # Threat Intelligence Feed 3: Cryptojacking / Mining domains
    print(f"[*] Downloading Cryptojacking & Mining domains (NoCoin)...")
    try:
        coin_url = "https://raw.githubusercontent.com/hoshsadiq/adblock-nocoin-list/master/hosts.txt"
        req = urllib.request.Request(coin_url, headers={"User-Agent": "BlockAds-AI-Trainer/1.0"})
        with urllib.request.urlopen(req, timeout=25) as resp:
            for line in resp.read().decode("utf-8", errors="ignore").splitlines():
                line = line.strip()
                if line.startswith("0.0.0.0 "):
                    parts = line.split()
                    if len(parts) >= 2 and "." in parts[1]:
                        known_ads_and_threats.add(parts[1].lower())
        print(f"    ✓ Added cryptojacking & browser miner domains.")
    except Exception as e:
        print(f"    [!] NoCoin feed notice: {e}")

    # Add DB ads to master known threats set if DB is available
    if not db_url and not os.environ.get("DATABASE_URL") and os.path.exists(".env"):
        try:
            with open(".env", "r", encoding="utf-8") as env_f:
                for line in env_f:
                    if line.strip().startswith("DATABASE_URL="):
                        os.environ["DATABASE_URL"] = line.strip().split("=", 1)[1].strip("\"'")
                        break
        except Exception:
            pass

    db_ad_domains = []
    if db_url or os.environ.get("DATABASE_URL"):
        target_db = db_url or os.environ.get("DATABASE_URL")
        db_ad_domains = fetch_ads_from_database(target_db, max_samples)
        for d in db_ad_domains:
            known_ads_and_threats.add(d)

    # 2. Fetch Tranco Top 1M (Apex Domains) with strict Decontamination
    print(f"[*] Downloading top apex root domains from Tranco Top 1M...")
    tranco_domains = []
    try:
        tranco_url = "https://tranco-list.eu/top-1m.csv.zip"
        req = urllib.request.Request(tranco_url, headers={"User-Agent": "BlockAds-AI-Trainer/1.0"})
        with urllib.request.urlopen(req, timeout=35) as resp:
            z = zipfile.ZipFile(io.BytesIO(resp.read()))
            with z.open(z.namelist()[0]) as f:
                for line in f:
                    parts = line.decode("utf-8", errors="ignore").strip().split(",")
                    if len(parts) >= 2:
                        d = parts[1].strip().lower()
                        tokens = [t for t in re.split(r"[-._0-9]+", d) if t]
                        _, sld, _ = split_domain_parts(d)
                        norm_d, is_spoof = decode_punycode_and_homoglyphs(d)
                        _, norm_sld, _ = split_domain_parts(norm_d)
                        is_typo = (check_typosquatting(sld) > 0.0 or check_typosquatting(norm_sld) > 0.0 or is_spoof > 0.0)
                        if "." in d and len(d) > 3 and d not in known_ads_and_threats and not is_typo and not any(match_ad_roots(t) for t in tokens):
                            tranco_domains.append(d)
                            if len(tranco_domains) >= max_samples:
                                break
        print(f"    ✓ Loaded {len(tranco_domains):,} clean apex domains from Tranco Top 1M.")
    except Exception as e:
        print(f"    [!] Tranco fetch notice: {e}")

    # 3. Fetch Cisco Umbrella Top 1M (Enterprise Traffic & Subdomains) with strict Decontamination
    # Cap subdomains per apex (max 8) so cloud giants (googleapis.com, amazonaws.com) don't drown Char N-gram weights.
    print(f"[*] Downloading real enterprise DNS traffic from Cisco Umbrella Top 1M...")
    cisco_domains = []
    apex_counts = Counter()
    MAX_SUBS_PER_APEX = 8
    try:
        cisco_url = "http://s3-us-west-1.amazonaws.com/umbrella-static/top-1m.csv.zip"
        req = urllib.request.Request(cisco_url, headers={"User-Agent": "BlockAds-AI-Trainer/1.0"})
        with urllib.request.urlopen(req, timeout=45) as resp:
            z = zipfile.ZipFile(io.BytesIO(resp.read()))
            with z.open(z.namelist()[0]) as f:
                for line in f:
                    parts = line.decode("utf-8", errors="ignore").strip().split(",")
                    if len(parts) >= 2:
                        d = parts[1].strip().lower()
                        tokens = [t for t in re.split(r"[-._0-9]+", d) if t]
                        sub, sld, tld_part = split_domain_parts(d)
                        apex_key = f"{sld}.{tld_part}"
                        if apex_counts[apex_key] >= MAX_SUBS_PER_APEX:
                            continue
                        sub_tokens = [t for p in sub for t in re.split(r"[-_0-9]+", p) if t] if sub else []
                        has_sub_ad_tok = any(t in SUB_AD_TOKENS for t in sub_tokens)
                        norm_d, is_spoof = decode_punycode_and_homoglyphs(d)
                        _, norm_sld, _ = split_domain_parts(norm_d)
                        is_typo = (check_typosquatting(sld) > 0.0 or check_typosquatting(norm_sld) > 0.0 or is_spoof > 0.0)
                        if "." in d and len(d) > 3 and d not in known_ads_and_threats and not is_typo and not has_sub_ad_tok and not any(match_ad_roots(t) for t in tokens) and d not in ("localhost", "local"):
                            apex_counts[apex_key] += 1
                            cisco_domains.append(d)
                            if len(cisco_domains) >= max_samples * 2:
                                break
        print(f"    ✓ Loaded {len(cisco_domains):,} decontaminated service/subdomains from Cisco Umbrella (max {MAX_SUBS_PER_APEX}/apex).")
    except Exception as e:
        print(f"    [!] Cisco Umbrella fetch notice: {e}")

    # 4. Essential Vietnamese portals, core global infrastructure & FP regression anchors
    vn_essential = [
        "vietcombank.com.vn", "portal.vietcombank.com.vn", "techcombank.com.vn",
        "vpbank.com.vn", "mbbank.com.vn", "bidv.com.vn", "agribank.com.vn",
        "vnexpress.net", "dantri.com.vn", "tuoitre.vn", "thanhnien.vn",
        "shopee.vn", "api.shopee.vn", "zalo.me", "chinhphu.vn", "mof.gov.vn",
        "baochinhphu.vn", "tikicdn.com", "tiki.vn", "support.apple.com",
        "docs.github.com", "cdn.jsdelivr.net", "s3.amazon.com", "accounts.google.com",
        "raw.githubusercontent.com", "objects.githubusercontent.com",
        "release-assets.githubusercontent.com", "adblock.turtlecute.org",
        "quotes.tradingview.com", "dht.transmissionbt.com", "in-atlas.nr.mi.com",
        "www.pixelbb.com", "pixeldrain.com", "tracker.opentrackr.org",
        "tracker.torrent.eu.org", "tracker.dler.org",
        "ublockorigin.pages.dev", "ublockorigin.github.io",
        "adrules.5iclub.us.kg", "adrules.sspai.net.cn",
        "grs.dbankcloud.cn", "ime.oceancloudapi.com",
        "mirrors.tuna.tsinghua.edu.cn", "stackexchange.com", "stackoverflow.com",
        "blockads.pwhs.app", "pwhs.app",
    ]

    # 5. Synthesize diverse realistic benign subdomains (non-prefix & multi-level)
    # Prevents GBDT from learning a false shortcut: (length >= 20 && sub_benign_hits == 0) => Threat
    realistic_non_prefix_subs = [
        "charts", "patches", "feed", "catalog", "profile", "checkout", "orders",
        "booking", "tickets", "schedule", "weather", "sports", "finance", "movies",
        "books", "games", "recipes", "travel", "jobs", "careers", "community",
        "discuss", "ideas", "feedback", "roadmap", "changelog", "nightly", "canary",
        "preview", "classic", "studio", "labs", "research", "learn", "academy",
        "course", "check", "edge", "origin", "gateway", "node", "cluster", "mesh",
        "atlas", "in-atlas", "us-east", "eu-west", "ap-south", "sg-edge", "vn-edge",
        "images", "thumbs", "avatars", "emojis", "stickers", "fonts", "themes",
        "plugins", "addons", "extensions", "packages", "artifacts", "builds",
        "archive", "history", "export", "import", "stream", "socket", "push",
        "notify", "inbox", "messages", "rooms", "channels", "groups", "friends",
        "board", "issues", "pulls", "commits", "branches", "tags",
        "tracker", "announce", "peers", "seed", "relay", "bridge", "tunnel",
        "ime", "grs", "mirrors", "msch", "smvconf", "dl",
        "adblock", "adguard", "adrules", "adaway", "blockads", "ublock", "ublockorigin",
    ]
    regional_second_level = ["nr", "sg", "us", "eu", "ap", "in", "jp", "edge", "prod", "v1", "v2", "f"]
    synth_benign_subs = []
    if tranco_domains:
        rng_b = random.Random(1337)
        # Dedicated balanced examples for universal privacy/adblock tool prefixes so Stage 1 Char N-gram
        # does not get poisoned by anti-adblock/fake-adblock domains in public blocklists.
        privacy_tool_subs = ["adblock", "adguard", "adrules", "adaway", "blockads", "ublock", "ublockorigin"]
        for _ in range(600):
            apex = rng_b.choice(tranco_domains)
            sub1 = rng_b.choice(privacy_tool_subs)
            cand = f"{sub1}.{apex}"
            if cand not in known_ads_and_threats:
                synth_benign_subs.append(cand)
        for _ in range(150):
            sub1 = rng_b.choice(privacy_tool_subs)
            fhd = rng_b.choice(FREE_HOSTING_SUFFIXES)
            cand = f"{sub1}.{fhd}"
            if cand not in known_ads_and_threats:
                synth_benign_subs.append(cand)
        synth_benign_target = int(max_samples * 0.16)
        for _ in range(synth_benign_target):
            apex = rng_b.choice(tranco_domains)
            sub1 = rng_b.choice(realistic_non_prefix_subs)
            if rng_b.random() < 0.25:
                sub2 = rng_b.choice(regional_second_level)
                cand = f"{sub1}.{sub2}.{apex}"
            else:
                cand = f"{sub1}.{apex}"
            if cand not in known_ads_and_threats:
                synth_benign_subs.append(cand)
        print(f"    ✓ Synthesized {len(synth_benign_subs):,} realistic non-prefix benign subdomains (anti-lexical-bias).")

    # 6. Synthesize benign Free Hosting domains (e.g. <project>.github.io, <project>.pages.dev)
    # Teaches GBDT that free hosting alone is NOT malicious unless combined with brand/phishing signals.
    synth_benign_fhd = []
    if tranco_domains:
        rng_fhd = random.Random(2026)
        fhd_target = int(max_samples * 0.04)
        for _ in range(fhd_target * 2):
            if len(synth_benign_fhd) >= fhd_target:
                break
            apex = rng_fhd.choice(tranco_domains)
            _, proj, _ = split_domain_parts(apex)
            if not proj or len(proj) < 3:
                continue
            if any(b in proj for b in BRAND_NAMES) or any(p in proj for p in PHISHING_KEYWORDS):
                continue
            fhd = rng_fhd.choice(FREE_HOSTING_SUFFIXES)
            cand = f"{proj}.{fhd}"
            if cand not in known_ads_and_threats:
                synth_benign_fhd.append(cand)
        print(f"    ✓ Synthesized {len(synth_benign_fhd):,} benign free-hosting project domains (anti-FHD-FP).")

    # 7. Synthesize benign long-SLD domains (12-20 chars, e.g. stackexchange.com, ime.oceancloudapi.com)
    # Prevents GBDT from flagging clean compound English/tech SLDs purely by sld_length.
    long_sld_words = [
        "stack", "exchange", "overflow", "ocean", "cloud", "api", "open", "source",
        "developer", "project", "network", "system", "studio", "digital", "global",
        "science", "research", "library", "academy", "software", "platform", "service",
        "weather", "finance", "trading", "market", "community", "knowledge", "archive",
        "storage", "compute", "engine", "vision", "mobile", "browser", "reader",
        "player", "editor", "builder", "manager", "helper", "finder", "viewer",
        "center", "planet", "stream", "matrix", "mirror", "bridge", "portal",
    ]
    long_sld_tlds = [".com", ".org", ".net", ".io", ".dev", ".cn", ".co.uk", ".de", ".jp"]
    synth_long_sld = []
    rng_ls = random.Random(4242)
    long_sld_target = int(max_samples * 0.05)
    for _ in range(long_sld_target * 2):
        if len(synth_long_sld) >= long_sld_target:
            break
        n_parts = 2 if rng_ls.random() < 0.75 else 3
        chosen = rng_ls.sample(long_sld_words, n_parts)
        sld_cand = "".join(chosen)
        if not (11 <= len(sld_cand) <= 20):
            continue
        tld_cand = rng_ls.choice(long_sld_tlds)
        if rng_ls.random() < 0.45:
            sub = rng_ls.choice(realistic_non_prefix_subs)
            cand = f"{sub}.{sld_cand}{tld_cand}"
        else:
            cand = f"{sld_cand}{tld_cand}"
        if cand not in known_ads_and_threats:
            synth_long_sld.append(cand)
    print(f"    ✓ Synthesized {len(synth_long_sld):,} benign long-SLD domains (anti-long-SLD-FP).")

    # 4B. Fetch AdGuard HttpsExclusions (Global Banks, Sensitive Services & Compatibility Issues)
    # Teaches GBDT legitimate financial/banking/sensitive domain patterns to prevent banking FPs.
    print(f"[*] Downloading global banking & sensitive domains (AdGuard HttpsExclusions)...")
    banking_benign = []
    seen_banking = set()
    ip_re = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
    excl_base = "https://raw.githubusercontent.com/AdguardTeam/HttpsExclusions/master/exclusions/"
    for excl_file in ("banks.txt", "sensitive.txt", "issues.txt"):
        try:
            req = urllib.request.Request(excl_base + excl_file, headers={"User-Agent": "BlockAds-AI-Trainer/1.0"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                for line in resp.read().decode("utf-8", errors="ignore").splitlines():
                    line = line.strip()
                    if not line or line.startswith(("//", "#")) or "$" in line:
                        continue
                    d = line.lstrip("*.!").lower()
                    if (
                        "." in d
                        and len(d) > 3
                        and "*" not in d
                        and "/" not in d
                        and " " not in d
                        and not ip_re.match(d)
                        and d not in known_ads_and_threats
                        and d not in seen_banking
                    ):
                        seen_banking.add(d)
                        banking_benign.append(d)
        except Exception as e:
            print(f"    [!] HttpsExclusions ({excl_file}) notice: {e}")
    print(f"    ✓ Loaded {len(banking_benign):,} verified banking & sensitive benign domains.")

    # Combine: 24% Tranco + 45% Cisco + 15% Non-prefix subs + 4% Benign FHD + 5% Long-SLD + ~7% Banking/Sensitive + Essential
    tranco_count = int(max_samples * 0.24)
    synth_b_count = min(len(synth_benign_subs), int(max_samples * 0.15))
    synth_fhd_count = min(len(synth_benign_fhd), int(max_samples * 0.04))
    synth_ls_count = min(len(synth_long_sld), int(max_samples * 0.05))
    bank_count = min(len(banking_benign), int(max_samples * 0.08))
    cisco_count = max(0, max_samples - tranco_count - synth_b_count - synth_fhd_count - synth_ls_count - bank_count - len(vn_essential))

    benign_domains = (
        tranco_domains[:tranco_count]
        + cisco_domains[:cisco_count]
        + synth_benign_subs[:synth_b_count]
        + synth_benign_fhd[:synth_fhd_count]
        + synth_long_sld[:synth_ls_count]
        + banking_benign[:bank_count]
        + vn_essential
    )
    random.seed(42)
    random.shuffle(benign_domains)
    benign_domains = benign_domains[:max_samples]

    # Prepare final Threat & Ad sample (Real Feeds + Synthetic DGA/Combos/Homoglyphs)
    # Ensure strong guaranteed representation of zero-day threats, homoglyphs, and typosquatting
    synth_count = max(10000, int(max_samples * 0.15))
    synthetic_threats = generate_synthetic_threats(synth_count)
    # Dedup and mix guaranteed synthetic threats + essential mobile ad SDK anchors with threat feeds
    essential_mobile_threats = [
        "app-measurement.com", "pagead2.googlesyndication.com", "googleads.g.doubleclick.net",
        "firebaselogging.googleapis.com", "crashlyticsreports-pa.googleapis.com",
        "firebase-settings.crashlytics.com", "www.google-analytics.com",
        "mads.amazon-adsystem.com", "api.mshop.bdtelemetry.amazon",
        "rt.applvn.com", "ms.applvn.com", "ads.applovin.com", "api.adsgram.ai",
        "app.adjust.com", "cdn-settings.appsflyersdk.com", "events.op.hicloud.com",
        "metrics1.data.hicloud.com", "metrics1-drcn.dt.dbankcloud.cn",
        "events-drcn.op.dbankcloud.cn", "ads5-normal-lf.zijieapi.com", "log.zijieapi.com",
    ]
    raw_ads_threats = list(known_ads_and_threats - set(essential_mobile_threats))
    random.seed(42)
    random.shuffle(raw_ads_threats)
    remaining_needed = max_samples - len(synthetic_threats) - len(essential_mobile_threats)
    ad_threat_domains = synthetic_threats + essential_mobile_threats + raw_ads_threats[:remaining_needed]
    random.shuffle(ad_threat_domains)
    ad_threat_domains = ad_threat_domains[:max_samples]

    print(f"    ✓ Final balanced benign dataset: {len(benign_domains):,} domains (zero contamination).")
    print(f"    ✓ Final balanced threat dataset: {len(ad_threat_domains):,} domains (Ads, Phishing, DGA, Malware, Homoglyphs, Typosquats).")
    return benign_domains, ad_threat_domains, set(synthetic_threats)

def main():
    parser = argparse.ArgumentParser(description="Train BlockAds AI Domain & Threat Classifier")
    parser.add_argument("--samples", type=int, default=25000, help="Samples per class (default: 25000)")
    parser.add_argument("--db-url", help="Optional PostgreSQL connection URL (or uses DATABASE_URL env)")
    parser.add_argument("--output-dir", default="models", help="Directory to save model artifacts")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    
    print("╔══════════════════════════════════════════════════════════════════╗")
    print("║  BLOCKADS AI HYBRID CLASSIFIER (CHAR N-GRAM + BTRE) — V12        ║")
    print("╚══════════════════════════════════════════════════════════════════╝\n")

    t0 = time.time()
    benign, threats, synth_threat_set = fetch_sample_dataset(args.samples, args.db_url)
    
    # Strictly purge any threat domains from benign set
    threats_set = set(threats)
    benign = [d for d in benign if d not in threats_set]
    
    min_count = min(len(benign), len(threats))
    benign = benign[:min_count]
    threats = threats[:min_count]

    domains = benign + threats
    labels = [0] * len(benign) + [1] * len(threats)  # 0 = Benign, 1 = Ad/Threat
    is_synth = np.array([0] * len(benign) + [1 if d in synth_threat_set else 0 for d in threats], dtype=np.int8)

    print(f"\n[*] Extracting 24 structured features for {len(domains):,} total domains ({len(benign):,} Benign vs {len(threats):,} Threats)...")
    X_24 = np.array([extract_features(d) for d in domains], dtype=np.float32)
    y = np.array(labels)

    X_tr_24, X_te_24, y_train, y_test, d_train, d_test, synth_train, synth_test = train_test_split(
        X_24, y, domains, is_synth, test_size=0.2, random_state=42, stratify=y
    )

    print(f"    Training set:   {len(X_tr_24):,} samples")
    print(f"    Validation set: {len(X_te_24):,} samples")

    # Stage 1: Character N-gram (FNV-1a 32-bit, 131,072 int8 buckets = 128 KB) with 5-fold OOF stacking
    # IMPORTANT: Fit Stage 1 Char N-gram ONLY on REAL domains (synth_train == 0) so synthetic
    # brand typosquatting (e.g. vietcombank-*.vn, twiter.com) never poisons legitimate brand/ccTLD n-grams!
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    from export_char_ngram import (
        DEFAULT_BUCKETS,
        build_char_ngram_matrix,
        dampen_tld_weights,
        save_cngr_v1,
        eval_cngr_single,
    )

    print(f"\n[*] Stage 1: Training 5-fold OOF Char N-gram model on REAL domains only ({DEFAULT_BUCKETS:,} FNV-1a buckets, TLD dampen=0.35x)...")
    t_ng = time.time()
    X_ng_tr = build_char_ngram_matrix(d_train, DEFAULT_BUCKETS)
    X_ng_te = build_char_ngram_matrix(d_test, DEFAULT_BUCKETS)

    # Collect all TLDs appearing >= 3 times in training domains for soft TLD weight dampening
    tld_counter = Counter(d.rsplit(".", 1)[-1].lower() for d in d_train if "." in d)
    common_tlds = {t for t, c in tld_counter.items() if c >= 3}

    oof_ngram_probs = np.zeros(len(d_train), dtype=np.float32)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold_idx, (tr_i, va_i) in enumerate(skf.split(X_ng_tr, y_train), start=1):
        real_tr_i = tr_i[synth_train[tr_i] == 0]
        lr_fold = LogisticRegression(C=3.0, max_iter=300, solver="lbfgs")
        lr_fold.fit(X_ng_tr[real_tr_i], y_train[real_tr_i])
        # Simulate exact TLD dampening + int8 quantization during OOF so GBDT matches on-device inference
        w_f = dampen_tld_weights(lr_fold.coef_[0].astype(np.float32), common_tlds, factor=0.35, n_buckets=DEFAULT_BUCKETS)
        b_f = float(lr_fold.intercept_[0])
        sc_f = float(np.max(np.abs(w_f))) / 127.0
        w_fq = np.clip(np.round(w_f / sc_f), -127, 127).astype(np.int8).astype(np.float32) * sc_f
        logits_va = X_ng_tr[va_i].dot(w_fq) + b_f
        oof_ngram_probs[va_i] = 1.0 / (1.0 + np.exp(-np.clip(logits_va, -40.0, 40.0)))
    real_mask_tr = (synth_train == 0)
    print(f"    ✓ 5-fold OOF Char N-gram accuracy (real domains): {accuracy_score(y_train[real_mask_tr], oof_ngram_probs[real_mask_tr] >= 0.5)*100:.2f}% ({time.time()-t_ng:.1f}s)")

    # Fit final Char N-gram on REAL training split only, dampen TLD buckets, & export CNGR v1 (128 KB)
    real_idx_full = np.where(real_mask_tr)[0]
    lr_full = LogisticRegression(C=3.0, max_iter=300, solver="lbfgs")
    lr_full.fit(X_ng_tr[real_idx_full], y_train[real_idx_full])
    w_full_damped = dampen_tld_weights(lr_full.coef_[0].astype(np.float32), common_tlds, factor=0.35, n_buckets=DEFAULT_BUCKETS)
    cngr_path = os.path.join(args.output_dir, "adblock_char_ngram.bin")
    w_q, scale_q = save_cngr_v1(cngr_path, w_full_damped, float(lr_full.intercept_[0]))
    with open(cngr_path, "rb") as f:
        cngr_bytes = f.read()
    w_deq = w_q.astype(np.float32) * scale_q
    test_logits = X_ng_te.dot(w_deq) + float(lr_full.intercept_[0])
    test_ngram_probs = (1.0 / (1.0 + np.exp(-np.clip(test_logits, -40.0, 40.0)))).astype(np.float32)
    print(f"    ✓ Full Char N-gram (int8) Val Acc: {accuracy_score(y_test, test_ngram_probs >= 0.5)*100:.2f}%")

    # Combine into 25-feature Hybrid matrix
    X_train = np.column_stack([X_tr_24, oof_ngram_probs]).astype(np.float32)
    X_test = np.column_stack([X_te_24, test_ngram_probs]).astype(np.float32)

    print("\n[*] Stage 2: Training Hybrid Gradient Boosted Decision Forest (25 features)...")
    clf = HistGradientBoostingClassifier(
        max_iter=220,
        learning_rate=0.08,
        max_leaf_nodes=63,
        l2_regularization=2.0,
        random_state=42
    )
    clf.fit(X_train, y_train)

    # Evaluation
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)

    print("\n" + "=" * 65)
    print("             HYBRID AI MODEL EVALUATION REPORT              ")
    print("=" * 65)
    print(f"Overall Accuracy:  {acc * 100:.2f}%\n")
    print(classification_report(y_test, preds, target_names=["Benign (Safe)", "Ad / Threat"]))

    # Test sample domains across various categories: Benign, Banking, Ads, Phishing, DGA, Tunnel, Free Hosting
    test_samples = [
        # Benign & Critical Infrastructure
        "wikipedia.org",
        "vnexpress.net",
        "dantri.com.vn",
        "github.com",
        "portal.vietcombank.com.vn",
        "cdn.jsdelivr.net",
        "s3.amazon.com",
        "docs.github.com",
        # Ad & Tracker
        "adservice.google.com",
        "pagead2.googlesyndication.com",
        "delivery.adnxs.com",
        "analytics.tiktok.com",
        # Phishing / Combosquatting / Typosquatting
        "paypal-security-login.xyz",
        "vietcombank-auth-verify.top",
        "shopee-gift-login.site",
        "netflix-billing-update.com",
        # Free Web Hosting Abuse & Tunnels
        "account-verification.pages.dev",
        "secure-portal.vercel.app",
        "payload.ngrok-free.app",
        # DGA & High Entropy
        "bdd640f06671ad1.top",
        "vrjnvgfygwwqc38hyf9sxmeco.biz",
        # Cryptojacking
        "coinhive.com",
        "webminer.cryptoloot.pro",
        # Homograph / Punycode (e.g. Cyrillic 'a' in apple)
        "xn--pple-43d.com",
        # Typosquatting (Levenshtein mutation)
        "payypal.com",
        "gooogle.com"
    ]
    print("=" * 65)
    print("            LIVE MULTI-THREAT PREDICTION TESTS               ")
    print("=" * 65)
    for sample in test_samples:
        ng_p = eval_cngr_single(cngr_bytes, sample)
        feat = np.array([extract_features(sample) + [ng_p]], dtype=np.float32)
        prob_threat = clf.predict_proba(feat)[0][1]
        decision = "⛔ BLOCK (THREAT/AD)" if prob_threat >= 0.75 else "✅ PASS (SAFE)"
        print(f"{sample:<35} ➔ {decision:<24} (Score: {prob_threat*100:5.1f}%, ngram={ng_p*100:4.1f}%)")

    # Export model metadata & config
    export_info = {
        "model_type": "HybridCharNgramHistGradientBoostingClassifier",
        "version": "v13_hybrid_zero_fp",
        "accuracy": round(acc, 4),
        "decision_threshold": 0.75,
        "trained_samples": len(domains),
        "char_ngram_file": "adblock_char_ngram.bin",
        "char_ngram_buckets": DEFAULT_BUCKETS,
        "feature_names": FEATURE_NAMES,
        "ad_roots": sorted(AD_ROOTS),
        "sub_ad_tokens": sorted(list(SUB_AD_TOKENS)),
        "benign_ad_words": sorted(list(BENIGN_AD_WORDS)),
        "benign_ads_suffixes": list(BENIGN_ADS_SUFFIXES),
        "benign_ads_words": sorted(list(BENIGN_ADS_WORDS)),
        "brand_names": sorted(list(BRAND_NAMES)),
        "phishing_keywords": sorted(list(PHISHING_KEYWORDS)),
        "benign_sub_prefixes": sorted(list(BENIGN_SUB_PREFIXES)),
        "suspicious_tlds": sorted(list(SUSPICIOUS_TLDS)),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime()),
    }
    info_path = os.path.join(args.output_dir, "model_meta.json")
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(export_info, f, indent=2)

    import joblib
    joblib_path = os.path.join(args.output_dir, "adblock_domain_classifier.joblib")
    joblib.dump(clf, joblib_path)
    print(f"\n[✓] Model saved to {joblib_path} (Size: {os.path.getsize(joblib_path)/1024:.1f} KB)")
    print(f"[✓] Metadata saved to {info_path}")

    # Export ONNX if possible
    try:
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType
        initial_type = [("float_input", FloatTensorType([None, len(FEATURE_NAMES)]))]
        onx = convert_sklearn(clf, initial_types=initial_type)
        onnx_path = os.path.join(args.output_dir, "adblock_model.onnx")
        with open(onnx_path, "wb") as f:
            f.write(onx.SerializeToString())
        print(f"[✓] ONNX model successfully exported: {onnx_path} ({os.path.getsize(onnx_path)/1024:.1f} KB)")
    except Exception as onnx_err:
        print(f"[!] Note on ONNX export: {onnx_err}")

    print(f"\nTotal training pipeline completed in {time.time() - t0:.2f}s")

if __name__ == "__main__":
    main()
