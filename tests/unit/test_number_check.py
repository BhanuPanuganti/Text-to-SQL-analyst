"""Number check: every number in the prose must be a correct rounding of a fact."""

from __future__ import annotations

import pytest

from sql_analyst.analysis.number_check import check_numbers, extract_numbers

FACTS = [293015.62, 1131875.85, 25.887, 70.58, 800.0, 2404.0, -278.0]
TEXTS = ["order_count went from 800 in 2017-01 to 2,404 in 2017-04"]


def _ok(prose: str, question: str = "") -> bool:
    return check_numbers(prose, FACTS, TEXTS, question).passed


@pytest.mark.parametrize(
    "prose",
    [
        "Watches led with 293,015.62 in revenue.",
        "Watches led with R$293,015.62.",
        "Watches led with about 293,016.",
        "Watches led with roughly 293k.",
        "Total revenue was 1.13 million.",
        "Total revenue was about 1.1 million.",
        "Watches took 25.9% of the total.",
        "Watches took 26% of the total.",
        "The top three took 70.6 percent.",
        "Orders fell by 278 in April.",  # magnitude of a negative fact
        "Orders went from 800 in 2017-01 to 2,404 in 2017-04.",  # labels from facts
        "The top 3 categories ...",  # small ranks are allowed
        "No numbers at all.",
    ],
)
def test_supported_numbers_pass(prose: str) -> None:
    result = check_numbers(prose, FACTS, TEXTS)
    assert result.passed, result.unsupported


@pytest.mark.parametrize(
    ("prose", "bad"),
    [
        ("Watches led with 300,000 in revenue.", "300,000"),
        ("Watches led with roughly 300k.", "300k"),  # 7k off at 1k precision
        ("Watches led with 293,015.00.", "293,015.00"),  # wrong at the precision written
        ("Watches took 27.5% of the total.", "27.5%"),
        ("Revenue grew 15% year over year.", "15%"),  # invented computation
        ("Peak was in 2017-11.", "2017-11"),  # a period the facts never mention
        ("There were 42 categories.", "42"),
    ],
)
def test_unsupported_numbers_fail(prose: str, bad: str) -> None:
    result = check_numbers(prose, FACTS, TEXTS)
    assert not result.passed
    assert bad in result.unsupported


def test_numbers_from_the_question_are_allowed() -> None:
    assert _ok("In 2018 the top 5 were ...", question="Top 5 categories in 2018")
    assert not _ok("In 2018 the top 5 were ...")


def test_extract_handles_formats() -> None:
    nums, dates = extract_numbers("R$1,234.5, 12%, 3k, 2.5 million, -4 and 2018-Q2 / 2017-01-31")
    assert [n.value for n in nums] == [1234.5, 12.0, 3000.0, 2500000.0, -4.0]
    assert [n.is_percent for n in nums] == [False, True, False, False, False]
    assert dates == ["2018-Q2", "2017-01-31"]


def test_words_containing_digits_are_not_numbers() -> None:
    nums, _ = extract_numbers("Q2 results for gpt-oss-120b and MP3 files")
    assert nums == [] or all(n.text != "2" for n in nums)


def test_check_counts_what_it_checked() -> None:
    result = check_numbers("800 and 2,404 in 2017-01", FACTS, TEXTS)
    assert result.checked == 3 and result.passed
