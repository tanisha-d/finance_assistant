import re
from datetime import date

import pytest
from langchain_core.runnables import RunnableLambda

from rag.agent import build_agent
from rag.calc import calculate, income_tax, monthly_repayment, numbers_in, parse_calculation

TODAY = date(2026, 12, 10)

TABLE = """Tax rates – Australian resident > Australian resident tax rates 2020 to 2027
Resident tax rates 2026–27
Taxable income: 0 – $18,200 | Tax on this income: Nil
Taxable income: $18,201 – $45,000 | Tax on this income: 15c for each $1 over $18,200
Taxable income: $45,001 – $135,000 | Tax on this income: $4,020 plus 30c for each $1 over $45,000
Taxable income: $135,001 – $190,000 | Tax on this income: $31,020 plus 37c for each $1 over $135,000
Taxable income: $190,001 and over | Tax on this income: $51,370 plus 45c for each $1 over $190,000"""

PAGES = [
    ("tax-rates-australian-residents", 3, TABLE),
    ("tax-rates-australian-residents", 4, "The above rates do not include the Medicare levy of 2%."),
    ("salary-sacrificing-super", 1, "These concessional contributions are taxed in the super fund at a rate of 15%."),
    ("salary-sacrificing-super", 2, "when your income for Division 293 purposes is more than $250,000."),
    ("x/concessional-contributions-cap", 1, "From 1 July 2026, the concessional contributions cap is $32,500.\n"
                                            "From 1 July 2024 to 30 June 2026, the cap was $30,000."),
]


def find(url_part, pattern):
    return [(text, {"url": f"https://ato/{url}", "chunk_index": i, "source": "ATO", "title": "T",
                    "section": "", "effective_fy": "2026-27"})
            for url, i, text in PAGES if url_part in f"https://ato/{url}" and re.search(pattern, text)]


def run(kind, **inputs):
    return calculate("q", kind, {k: float(v) for k, v in inputs.items()}, find, TODAY)


def test_numbers_in_reads_shorthand():
    assert numbers_in("$10k at a $95k income, 0.25% on $1.2 million over 10 months") == {
        10000, 95000, 0.25, 1200000, 10}


def test_inputs_must_come_from_the_question():
    q = "If I salary sacrifice $10k at a $95k income, how much tax do I save?"
    plan = '{"calculation": "salary_sacrifice", "inputs": {"income": 95000, "amount": 10000}}'
    assert parse_calculation(plan, q) == ("salary_sacrifice", {"income": 95000, "amount": 10000})
    invented = '{"calculation": "salary_sacrifice", "inputs": {"income": 90000, "amount": 10000}}'
    assert parse_calculation(invented, q) is None
    assumed = '{"calculation": "repayment_change", "inputs": {"loan": 700000, "rate_rise": 0.25, "rate": 6.5}}'
    assert parse_calculation(assumed, "0.25% rise on a $700k loan?")[1] == {"loan": 700000, "rate_rise": 0.25}
    for reply in ('{"queries": ["a"]}', '{"calculation": "lmi", "inputs": {}}', "nonsense", '{"calculation": []}'):
        assert parse_calculation(reply, q) is None, reply


def test_tax_arithmetic_at_bracket_edges():
    brackets = [(18200, 0, 0.15), (45000, 4020, 0.30), (135000, 31020, 0.37)]
    assert income_tax(18200, brackets) == 0
    assert income_tax(45000, brackets) == pytest.approx(4020)
    assert income_tax(95000, brackets) == pytest.approx(19020)


def test_marginal_rate_adds_the_medicare_levy_and_cites_both():
    a = run("marginal_rate", income=95000)
    assert a.status == "answered"
    for part in ("30% [1]", "2% [2]", "32%", "$19,020", "$1,900", "$20,920", "2026-27"):
        assert part in a.text, part
    assert len(a.cited) == 2


def test_salary_sacrifice_saving_includes_levy_and_contributions_tax():
    a = run("salary_sacrifice", income=95000, amount=10000)
    # tax falls by $3,200 (30% + 2% of $10,000); super takes $1,500
    assert "$3,200" in a.text and "$1,500" in a.text and "about $1,700" in a.text
    assert "Division 293" not in a.text and "over that cap" not in a.text
    assert all(f"[{s.number}]" in a.text for s in a.cited)       # no unused sources listed
    big = run("salary_sacrifice", income=300000, amount=40000)
    assert "Division 293" in big.text and "over that cap" in big.text


def test_cap_room_uses_this_years_cap():
    assert "**$20,500 remaining**" in run("cap_room", contributed=12000).text
    assert "**$7,500 over the cap**" in run("cap_room", contributed=40000).text


def test_missing_rate_means_no_answer():
    a = calculate("q", "cap_room", {"contributed": 1000.0}, find, date(2027, 8, 1))   # no 2027-28 figure yet
    assert a.status == "not_found" and a.problems


def test_repayments_and_fees_state_their_assumptions():
    assert monthly_repayment(700000, 0.06, 30) == pytest.approx(4196.85, abs=0.01)
    loan = run("repayment_change", loan=700000, rate_rise=0.25)
    assert "$113 a month" in loan.text and "starting rate and loan term are assumed" in loan.text
    given = run("repayment_change", loan=700000, rate_rise=0.25, rate=5.5, years=25)
    assert "assumed" not in given.text
    fees = run("fee_difference", fee_a=1.2, fee_b=0.6, years=10)
    assert "$5,112" in fees.text and "assumptions" in fees.text


def test_agent_routes_a_calculation_without_asking_the_model_to_write():
    calls = []

    def llm(prompt):
        calls.append(prompt)
        return '{"calculation": "cap_room", "inputs": {"contributed": 12000}}'

    def no_search(q, k):
        raise AssertionError("a calculation should not search")

    agent = build_agent(no_search, RunnableLambda(llm), find, TODAY)
    a = agent.invoke("How much cap is left if I have contributed $12k?")
    assert "$20,500" in a.text and len(calls) == 1
    assert a.queries == ["calculation: cap_room(contributed=12000)"]
