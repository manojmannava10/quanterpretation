"""Sample answers for starter.yaml: test id -> (right answers, wrong answers)."""

PALINDROME = """```python
def is_palindrome(text):
    s = [c.lower() for c in text if c.isalnum()]
    return s == s[::-1]
```"""
SECOND_LARGEST = """```python
def second_largest(numbers):
    unique = sorted(set(numbers))
    return unique[-2] if len(unique) > 1 else None
```"""
TOP_WORDS = """```python
from collections import Counter

def top_words(text, n):
    counts = Counter(text.lower().split())
    return sorted(counts, key=lambda w: (-counts[w], w))[:n]
```"""
PARSE_DURATION = """```python
import re

def parse_duration(text):
    m = re.fullmatch(r"(?:(\\d+)h)?(?:(\\d+)m)?(?:(\\d+)s)?", text)
    if not text or not m:
        raise ValueError(text)
    h, mins, s = (int(g or 0) for g in m.groups())
    return h * 3600 + mins * 60 + s
```"""
SCHEDULE = (
    '[{"title": "Stand-up", "start": "09:00", "minutes": 15}, '
    '{"title": "Interview", "start": "10:00", "minutes": 60}, '
    '{"title": "Budget call", "start": "14:15", "minutes": 90}]'
)
CONTACT = '{"name": "Hana Sato", "company": "Northwind", "email": "hana.sato@northwind.example"}'
TICKET = '{"product": "Atlas", "version": null, "urgent": false, "error_codes": ["E41", "E07"]}'

ANSWERS = {
    "find-due-date": (["2026-04-17", " 2026-04-17.\n"], ["2026-04-14", "It's due 2026-04-17"]),
    "find-agreed-rate": (["65", "$65.00\n"], ["68", "62", "650", "65 or 68"]),
    "find-attendees": (
        ["Dev, Lena, Tess", "dev,lena,tess."],
        ["Tess, Lena, Dev", "Dev, Lena, Omar", "Dev, Lena, Omar, Tess", "Dev, Lena"],
    ),
    "contact-json": (
        [CONTACT, f"Here you go:\n```json\n{CONTACT}\n```"],
        [CONTACT.replace("Northwind", "Sales"), "Hana Sato, Northwind"],
    ),
    "ticket-json": (
        [TICKET, TICKET.replace('"Atlas"', '"Atlas printer"')],
        [
            TICKET.replace("null", '"unknown"'),
            TICKET.replace("false", "true"),
            TICKET.replace('"E41", "E07"', '"E41"'),
            TICKET.replace('"version": null, ', ""),
        ],
    ),
    "schedule-json": (
        [SCHEDULE, f"```json\n{SCHEDULE}\n```"],
        [SCHEDULE.replace("10:00", "16:00"), SCHEDULE.replace("90", '"90"'), "[]"],
    ),
    "palindrome": ([PALINDROME], [PALINDROME.replace(" if c.isalnum()", "")]),
    "fix-the-bug": ([SECOND_LARGEST], [SECOND_LARGEST.replace("set(numbers)", "numbers")]),
    "top-words": ([TOP_WORDS], [TOP_WORDS.replace("(-counts[w], w)", "-counts[w]")]),
    "parse-duration": (
        [PARSE_DURATION],
        [PARSE_DURATION.replace("not text or ", ""), PARSE_DURATION.replace("fullmatch", "match")],
    ),
    "mug-profit": (
        ["192 + 40 - 120 - 25 = 87\nAnswer: 87", "**Answer: $87.00**\n", "answer: 87."],
        ["Answer: 112", "Answer: 870", "87", "Answer: 87\nWait, Answer: 90"],
    ),
    "race-order": (
        ["Dee, Cal, Eli, Ava, Ben\nAnswer: Eli", "**Answer:** Eli"],
        ["Answer: Ava", "Eli"],
    ),
    "weekday-ahead": (["100 = 14 x 7 + 2\nAnswer: Friday"], ["Answer: Thursday"]),
    "three-bullets": (
        ["- Fix leaks\n- Take short showers\n- Run full loads", "- a\n\n- b\n\n- c\n"],
        [
            "- a\n- b",
            "- a\n- b\n- c\n- d",
            "Tips:\n- a\n- b\n- c",
            "- a\n- b\n- c\nHope it helps",
            "- a\n- Reuse Water\n- c",
        ],
    ),
    "first-letters": (
        ["The rabbit ate its nuts.", '"Tom\'s red ants invade Norway!"\n'],
        ["The rabbit ate nuts.", "The rabbit ate its nice nuts.", "The big ant is nice."],
    ),
}
