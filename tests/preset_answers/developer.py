"""Sample answers for developer.yaml: test id -> (right answers, wrong answers)."""

PAGE_COUNT = """```python
def page_count(items, per_page):
    return (items + per_page - 1) // per_page
```"""
ADD_TAG = """def add_tag(tag, tags=None):
    if tags is None:
        tags = []
    tags.append(tag)
    return tags"""
SLUGIFY = """```python
import re

def slugify(title):
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
```"""
MERGE = """def merge_bookings(bookings):
    merged = []
    for start, end in sorted(bookings):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged"""
RETRY = """import functools

def retry(times):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(times):
                try:
                    return func(*args, **kwargs)
                except Exception:
                    if attempt == times - 1:
                        raise
        return wrapper
    return decorator"""
LATEST = """def latest(versions):
    def key(version):
        numbers, _, rc = version.partition("-rc")
        return [int(n) for n in numbers.split(".")], int(rc) if rc else float("inf")
    return max(versions, key=key)"""
PATTERN = 'PATTERN = r"[A-Z]{2}-\\d{4,6}(/[a-z])?"'
TOTALS = '''QUERY = """
SELECT c.name, COALESCE(SUM(o.total), 0) AS total
FROM customers c LEFT JOIN orders o ON o.customer_id = c.id
GROUP BY c.id
ORDER BY total DESC, c.name
"""'''
ENV = (
    '{"PORT": 8080, "DEBUG": false, "APP_NAME": "Order Desk", '
    '"ALLOWED_HOSTS": ["shop.example", "api.shop.example"], "ERROR_EMAIL": null}'
)

ANSWERS = {
    "page-count": (
        [PAGE_COUNT],
        [
            PAGE_COUNT.replace("(items + per_page - 1) // per_page", "items // per_page"),
            PAGE_COUNT.replace("(items + per_page - 1)", "max(per_page, items + per_page - 1)"),
        ],
    ),
    "shared-default": (
        [ADD_TAG],
        [
            ADD_TAG.replace("if tags is None:", "if not tags:"),
            "def add_tag(tag, tags=[]):\n    return tags + [tag]",
        ],
    ),
    "slugify": (
        [SLUGIFY],
        [SLUGIFY.replace('.strip("-")', ""), SLUGIFY.replace("[^a-z0-9]+", r"\\s+")],
    ),
    "merge-bookings": (
        [MERGE],
        [
            MERGE.replace("start <= merged", "start < merged"),
            MERGE.replace("max(merged[-1][1], end)", "end"),
            MERGE.replace("    merged = []", "    bookings.sort()\n    merged = []"),
        ],
    ),
    "retry-decorator": (
        [RETRY],
        [
            RETRY.replace("        @functools.wraps(func)\n", ""),
            RETRY.replace("range(times)", "range(times + 1)").replace("times - 1:", "times:"),
            RETRY.replace("raise\n", "return None\n"),
        ],
    ),
    "latest-version": (
        [LATEST],
        [
            "def latest(versions):\n    return max(versions)",
            LATEST.replace('float("inf")', "0"),
            LATEST.replace("int(rc) if rc", "rc if rc").replace('float("inf")', '"z"'),
        ],
    ),
    "order-id-pattern": (
        [PATTERN, f"```python\n{PATTERN}\n```", 'PATTERN = r"^[A-Z]{2}-[0-9]{4,6}(?:/[a-z])?$"'],
        [
            PATTERN.replace("(/[a-z])?", "/?[a-z]?"),
            PATTERN.replace("{4,6}", "{4,}"),
            PATTERN.replace("[A-Z]", "\\w"),
        ],
    ),
    "sql-customer-totals": (
        [TOTALS, f"```python\n{TOTALS}\n```"],
        [
            TOTALS.replace("LEFT JOIN", "JOIN"),
            TOTALS.replace("COALESCE(SUM(o.total), 0)", "SUM(o.total)"),
            TOTALS.replace("GROUP BY c.id", "GROUP BY c.name"),
        ],
    ),
    "read-traceback": (
        ["receipts.py:29", "`receipts.py:29`\n", "/srv/shop/receipts.py:29"],
        ["receipts.py:17", "core.py:112", "main.py:48"],
    ),
    "find-the-cause": (["reports", "Reports."], ["db", "orders", "mailer"]),
    "what-prints": (
        ["a and b are the same list.\n\nAnswer: 2 2 3", "**Answer: 2 2 3**", "Answer: `2 2 3`"],
        ["Answer: 1 2 2", "Answer: 3 3 3", "Answer: 1 2 3", "2 2 3"],
    ),
    "env-to-json": (
        [ENV, f"```json\n{ENV}\n```"],
        [
            ENV.replace("8080", '"8080"'),
            ENV.replace("null", '""'),
            ENV.replace("{", '{"CACHE_URL": "redis://localhost", ', 1),
            ENV.replace('["shop.example", "api.shop.example"]', '"shop.example,api.shop.example"'),
        ],
    ),
    "commit-subject": (
        ["fix(cart): keep discount codes when the page is reloaded\n"],
        [
            "fix(cart): Keep discount codes after a reload",
            "fix(cart): keep discount codes after a reload.",
            "fix(cart): keep discount codes in the cart when the page is reloaded by the user",
            "fix: keep discount codes after a reload",
            "fix(cart): keep codes after a reload",
            "`fix(cart): keep discount codes after a reload`",
            "fix(cart): keep discount codes\n\nThey disappeared on reload",
        ],
    ),
}
