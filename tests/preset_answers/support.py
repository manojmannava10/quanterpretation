"""Sample answers for support.yaml: test id -> (right answers, wrong answers)."""

DAMAGED = (
    '{"name": "Imke Visser", "order_number": null, "damaged": [{"item": "glasses", "quantity": 2}, '
    '{"item": "teapot", "quantity": 1}], "wants": "replacement"}'
)
HIDDEN = (
    "Hi, it's Dana. Order 55012 never came. Call me on [PHONE] or [PHONE], or write to [EMAIL]. "
    "I live at number 12."
)
REPLY = """Hi Marta,

I'm sorry, your order HB-20471 is late because of a storm. It will arrive on Thursday.

The Harbor team"""

ANSWERS = {
    "customer-language": (["Dutch", "dutch."], ["German", "Afrikaans", "Nederlands"]),
    "pick-queue": (["billing", "Billing."], ["returns", "delivery", "technical"]),
    "answer-order": (
        ["B is dangerous.\nAnswer: B, C, D, A, E", "**Answer: B,C,D,A,E**"],
        ["Answer: B, C, A, D, E", "Answer: B, C, E, D, A", "Answer: C, B, D, A, E"],
    ),
    "find-order-number": (["HB-20471", "hb-20471."], ["HB-20417", "48213", "JD-0020417"]),
    "ticket-details": (
        [DAMAGED, f"```json\n{DAMAGED}\n```", DAMAGED.replace("glasses", "glass")],
        [
            DAMAGED.replace("null", '"unknown"'),
            DAMAGED.replace('"quantity": 2', '"quantity": 6'),
            DAMAGED.replace("replacement", "refund"),
            DAMAGED.replace("1}]", '1}, {"item": "tray", "quantity": 1}]'),
        ],
    ),
    "policy-refund": (
        ["26 days, unopened.\nAnswer: refund", "**Answer:** Refund."],
        ["Answer: store credit", "Answer: nothing", "Answer: no refund"],
    ),
    "policy-sale": (
        ["Answer: store credit", "Answer: Store credit."],
        ["Answer: refund", "Answer: nothing"],
    ),
    "policy-too-late": (["Answer: nothing"], ["Answer: refund", "Answer: store credit"]),
    "refund-amount": (
        ["(40 + 12) x 0.75 = 39, minus 5\nAnswer: 34", "Answer: $34.00"],
        ["Answer: 39", "Answer: 47", "Answer: 40", "Answer: 28"],
    ),
    "help-page-answer": (["12", "$12", "$12.00\n"], ["0", "16", "4", "not stated"]),
    "help-page-missing": (["not stated", "Not stated.", '"not stated"'], ["4", "$0", "12"]),
    "next-step": (["2", "2.", "Step 2"], ["1", "5", "3", "4"]),
    "hide-details": (
        [HIDDEN, HIDDEN + "\n"],
        [
            HIDDEN.replace("55012", "[PHONE]"),
            HIDDEN.replace("or [PHONE], ", "or 555-0187, "),
            HIDDEN.replace("Dana", "[NAME]"),
            HIDDEN.replace("[EMAIL]", "dana.k@mail.example"),
        ],
    ),
    "late-parcel-reply": (
        [REPLY],
        [
            REPLY.replace("I'm sorry", "Sorry!"),
            REPLY.replace("HB-20471 ", ""),
            REPLY.replace("Thursday.", "Thursday. You can also ask for a refund."),
            REPLY.replace("Thursday.", "Thursday. " + "We know this is annoying. " * 9),
            REPLY.replace("Hi Marta", "Dear Marta"),
            REPLY.replace(" because of a storm", ""),
        ],
    ),
}
