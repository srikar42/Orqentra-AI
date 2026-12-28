from agents.analysis import clean_comparison_dates

HITS = [
    {"text": "Launch on 19 March."},
    {"text": "Launches on 12 March."},
    {"text": "The budget increased."},
]
TABLE = """| Metric / Area | pilot.txt | update.pdf |
|---|---|---|
| Launch Date | 12 March [2] | 19 March [1] |
| Budget | INR 90,000 [2] | INR 95,000 [3] |
"""
EMPTY = "| Original / Revised Date | Not specified [2] | Not specified [1, 3] |"


def test_redundant_row():
    assert clean_comparison_dates(TABLE + EMPTY, HITS) == TABLE


def test_real_missing_dates_and_distinct_fields():
    for text in (
        TABLE.replace("19 March", "Not specified") + EMPTY,
        TABLE + EMPTY.replace("Original / Revised Date", "Approval date"),
        TABLE + EMPTY.replace("Not specified [2]", "11 March [2]"),
        TABLE + "\n" + EMPTY,
        TABLE.replace("12 March", "14 March") + EMPTY,
    ):
        assert clean_comparison_dates(text, HITS) == text
