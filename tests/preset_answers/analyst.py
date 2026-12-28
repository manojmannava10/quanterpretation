"""Sample answers for analyst.yaml: test id -> (right answers, wrong answers)."""

MONTHLY = '''QUERY = """
SELECT strftime('%Y-%m', sold_on) AS month, SUM(amount)
FROM sales WHERE refunded = 0
GROUP BY month ORDER BY month
"""'''
STATUS = '''QUERY = """
SELECT customer, status FROM status_changes s
WHERE changed_at = (SELECT MAX(changed_at) FROM status_changes WHERE customer = s.customer)
ORDER BY customer
"""'''
NEVER_SOLD = '''QUERY = """
SELECT name FROM products p
WHERE NOT EXISTS (
    SELECT 1 FROM sales s WHERE s.product_id = p.id AND s.sold_on LIKE '2026-%'
)
ORDER BY name
"""'''
NOT_IN = '''QUERY = """
SELECT name FROM products
WHERE id NOT IN (SELECT product_id FROM sales WHERE sold_on >= '2026-01-01')
ORDER BY name
"""'''
REGIONS = """```python
import csv
import io

def sum_by_region(text):
    totals = {}
    for row in csv.DictReader(io.StringIO(text)):
        if row["amount"]:
            amount = float(row["amount"].replace(",", ""))
            totals[row["region"]] = totals.get(row["region"], 0) + amount
    return totals
```"""
ROLLING = """def rolling_average(values, window):
    result = []
    for i in range(len(values)):
        part = values[max(0, i - window + 1) : i + 1]
        result.append(sum(part) / len(part))
    return result"""
ROWS = (
    '[{"city": "Berlin", "amount": 1200.50, "date": "2026-04-03"}, '
    '{"city": "Paris", "amount": 980, "date": "2026-04-12"}, '
    '{"city": "Rome", "amount": 2050, "date": "2026-03-30"}]'
)

ANSWERS = {
    "sql-monthly-sales": (
        [MONTHLY, f"```python\n{MONTHLY}\n```"],
        [
            MONTHLY.replace("WHERE refunded = 0", ""),
            MONTHLY.replace("refunded = 0", "refunded = 1"),
            MONTHLY.replace("ORDER BY month", "ORDER BY month DESC"),
        ],
    ),
    "sql-latest-status": (
        [STATUS],
        [
            STATUS.replace("MAX(", "MIN("),
            'QUERY = "SELECT customer, MAX(status) FROM status_changes GROUP BY customer"',
            STATUS.replace("customer, status FROM", "customer, status, changed_at FROM"),
        ],
    ),
    "sql-never-sold": (
        [NEVER_SOLD, NOT_IN.replace("WHERE sold_on", "WHERE product_id IS NOT NULL AND sold_on")],
        [NOT_IN, NEVER_SOLD.replace(" AND s.sold_on LIKE '2026-%'", "")],
    ),
    "sum-by-region": (
        [REGIONS],
        [
            REGIONS.replace('.replace(",", "")', ""),
            REGIONS.replace('if row["amount"]', "if True"),
        ],
    ),
    "rolling-average": (
        [ROLLING],
        [
            ROLLING.replace("/ len(part)", "/ window"),
            ROLLING.replace("i - window + 1", "i - window"),
            ROLLING.replace("range(len(values))", "range(window - 1, len(values))"),
        ],
    ),
    "count-late-orders": (
        ["Orders 1, 5 and 8.\nAnswer: 3", "**Answer:** 3"],
        ["Answer: 4", "Answer: 5", "Answer: 13"],
    ),
    "fastest-growth": (["Answer: Rug", "**Answer: Rug**"], ["Answer: Chair", "Answer: Desk"]),
    "wrong-total": (["Answer: D", "Answer: Row D."], ["Answer: C", "Answer: B"]),
    "clean-rows": (
        [ROWS, f"```json\n{ROWS}\n```"],
        [
            ROWS.replace("1200.50", "1.2005"),
            ROWS.replace("2026-04-03", "2026-03-04"),
            ROWS.replace("Paris", "paris"),
            ROWS.replace("2050", "2.05"),
            ROWS[:-1] + ', {"city": "Total", "amount": 4230.5, "date": null}]',
        ],
    ),
    "percent-change": (["Answer: 25%", "Answer: 25.0%"], ["Answer: 20%", "Answer: 125%"]),
    "median": (["3, 5, 9, 14, 17, 22\nAnswer: 11.5"], ["Answer: 11.67", "Answer: 14", "Answer: 9"]),
    "overall-rate": (["60 of 1000\nAnswer: 6%", "Answer: 6"], ["Answer: 7.5%", "Answer: 15%"]),
    "supported-claim": (
        ["Answer: D", "**Answer: D**", "Answer: D: Both months were higher."],
        ["Answer: A", "Answer: B", "Answer: C"],
    ),
    "headline-number": (
        [
            "Sign-ups rose 25% in April, to 600.",
            "Sign-ups increased by 25 percent from 480 in March to 600 in April.",
        ],
        [
            "Sign-ups rose 20% in April, to 600.",
            "Sign-ups rose 25% in April.",
            "Sign-ups rose 25%. April had 600.",
            "Sign-ups rose 125% in April, to 600.",
        ],
    ),
}
