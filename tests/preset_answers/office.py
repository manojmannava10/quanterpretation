"""Sample answers for office.yaml: test id -> (right answers, wrong answers)."""

ACTIONS = (
    '{"contract": {"owner": "Priya", "due": "2026-03-06"}, '
    '"venue": {"owner": "Priya", "due": "2026-03-04"}, '
    '"agenda": {"owner": "Lena", "due": null}}'
)
INVOICE = (
    '{"number": "2026/0318", "date": "2026-03-12", "due_date": "2026-04-11", "amount_due": 338.00}'
)
MEETING = '{"with": "Karim", "date": "2026-05-05", "start": "15:30", "place": "Cafe Luna"}'
CONTACTS = """name,company,phone
Rosa Diaz,"Baker & Sons, Ltd.",555-0110
Ed Moss,,555-0199"""
NAMES = "Liam Byrne\nMei Chen\nSara Lund\nNgozi Okafor"
LETTER = "Dear Dr Novak,\nYour appointment is on 3 June at 14:30 in room 2B."
NOTICE = "Fire drill in the main building on 14 May at 10:15. Please walk to the car park and wait."

ANSWERS = {
    "action-items": (
        [ACTIONS, f"```json\n{ACTIONS}\n```"],
        [
            ACTIONS.replace('"Priya", "due": "2026-03-04"', '"Tom", "due": "2026-03-04"'),
            ACTIONS.replace("2026-03-06", "2026-03-07"),
            ACTIONS.replace("null", '"no rush"'),
        ],
    ),
    "invoice-details": (
        [
            INVOICE,
            f"```json\n{INVOICE}\n```",
            INVOICE.replace("2026/0318", "Invoice 2026/0318"),
        ],
        [
            INVOICE.replace("338.00", "438.00"),
            INVOICE.replace("2026-04-11", "2026-04-12"),
            INVOICE.replace("2026/0318", "77120"),
            INVOICE.replace("338.00", '"338.00"'),
        ],
    ),
    "contacts-csv": (
        [CONTACTS, f"```csv\n{CONTACTS}\n```\n", CONTACTS.replace("Ltd.", "Ltd")],
        [
            CONTACTS.replace('"', ""),
            CONTACTS.replace("Moss,,", "Moss,"),
            CONTACTS.replace("Moss,,", "Moss,himself,"),
            CONTACTS.replace("name,company,phone\n", ""),
        ],
    ),
    "tidy-names": (
        [NAMES, NAMES + "\n"],
        [
            NAMES + "\nLiam Byrne",
            NAMES.replace("Sara Lund", "Sara LUND"),
            "Liam Byrne\nMei Chen\nNgozi Okafor\nSara Lund",
            "Byrne, Liam\nChen, Mei\nLund, Sara\nOkafor, Ngozi",
        ],
    ),
    "sort-files": (
        ["Answer: B, D, C, E, A", "**Answer: B,D,C,E,A**"],
        ["Answer: B, C, E, A, D", "Answer: D, C, E, A, B", "Answer: B, D, C, A, E"],
    ),
    "meeting-details": (
        [MEETING, f"```json\n{MEETING}\n```"],
        [MEETING.replace("15:30", "03:30"), MEETING.replace("2026-05-05", "5 May 2026")],
    ),
    "final-room": (["Cedar", "cedar."], ["Birch", "Aspen"]),
    "free-hour": (
        ["Everyone is free from 14:00 to 15:00.\nAnswer: 14:00"],
        ["Answer: 11:00", "Answer: 16:00", "Answer: 12:30"],
    ),
    "time-zones": (
        ["15:30 in London, 00:30 the next day in Tokyo.\nAnswer: 00:30", "Answer: 0:30"],
        ["Answer: 24:30", "Answer: 19:30", "Answer: 12:30", "Answer: 15:30"],
    ),
    "expense-claim": (
        ["120 + 30 + 18 + 12\nAnswer: 180", "Answer: $180.00"],
        ["Answer: 186", "Answer: 194", "Answer: 195", "Answer: 209"],
    ),
    "leave-days": (
        ["18 - 4 - 1.5\nAnswer: 12.5", "Answer: 12.5 days"],
        ["Answer: 11.5", "Answer: 18.5", "Answer: 11", "Answer: 12"],
    ),
    "fill-template": (
        [LETTER, LETTER.replace("Dr ", "Dr. ").replace("room", "Room")],
        [
            LETTER.replace("Dr Novak", "Dr Eva Novak"),
            LETTER.replace("14:30", "13:00"),
            LETTER.replace("Dr Novak", "Mrs Novak"),
            f"Here's the text:\n{LETTER}",
        ],
    ),
    "short-notice": (
        [NOTICE, NOTICE.replace("14 May", "May 14")],
        [
            NOTICE.replace(" at 10:15", ""),
            NOTICE.replace("on 14 May ", "soon "),
            NOTICE + " Stay there until somebody tells you that you can go back inside.",
        ],
    ),
    "subject-line": (
        ["Kitchen closed this Friday", "Office kitchen closed on Friday\n"],
        [
            "Kitchen closed",
            "Kitchen closed this Friday!",
            "Kitchen Closure: Friday",
            "The office kitchen will be closed this Friday",
            "Friday",
        ],
    ),
}
