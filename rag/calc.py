"""
The calculator path. All arithmetic is here, in Python, never in the model.

The model only chooses a calculation and copies the numbers out of the question
(and any number that is not in the question is rejected). Tax rates, the Medicare
levy and the contributions cap are read from the indexed ATO pages; if the page
no longer says it in a form this code understands, the answer is "not found"
rather than a remembered figure. The answer text is written by this code.

    find_fn(url_part, pattern) -> [(document, metadata)] of current, non-example
    chunks from matching URLs whose text matches the regex.
"""

from __future__ import annotations

import json
import re
from datetime import date

from rag.chain import NOT_FOUND, Answer, Source
from rag.config import ASSUMED_BALANCE, ASSUMED_LOAN_RATE, ASSUMED_LOAN_YEARS, ASSUMED_RETURN
from rag.fy import fy_label

# calculation -> (inputs it needs, inputs it can also use)
CALCULATIONS = {
    "marginal_rate": (("income",), ()),
    "salary_sacrifice": (("income", "amount"), ()),
    "cap_room": (("contributed",), ()),
    "repayment_change": (("loan", "rate_rise"), ("rate", "years")),
    "fee_difference": (("fee_a", "fee_b", "years"), ("balance",)),
}

TAX_URL = "tax-rates-australian-residents"
SACRIFICE_URL = "salary-sacrificing-super"
CAP_URL = "/concessional-contributions-cap"       # the slash excludes "non-concessional-..."


class MissingRate(LookupError):
    """A rate the calculation needs was not found in the indexed pages."""


# --- reading the plan ------------------------------------------------------------

def numbers_in(text: str) -> set[float]:
    """Numbers as written, with "95k" read as 95000 and "1.2 million" as 1200000."""
    scale = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6}
    found = set()
    for number, suffix in re.findall(r"(\d+(?:,\d{3})*(?:\.\d+)?)(?:\s?(k|m|thousand|million)\b)?", text, re.I):
        found.add(round(float(number.replace(",", "")) * scale.get(suffix.lower(), 1), 4))
    return found


def parse_calculation(reply: str, question: str) -> tuple[str, dict] | None:
    """(calculation, inputs) if the plan names one and every input it needs is in the question."""
    match = re.search(r"\{.*\}", reply, re.S)
    try:
        plan = json.loads(match.group(0)) if match else {}
        kind = plan.get("calculation")
        required, optional = CALCULATIONS[kind]
        given = plan.get("inputs") or {}
        stated = numbers_in(question)
        inputs = {name: float(given[name]) for name in required + optional
                  if given.get(name) is not None and round(float(given[name]), 4) in stated}
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    if any(name not in inputs or inputs[name] <= 0 for name in required):
        return None
    if kind == "salary_sacrifice" and inputs["amount"] > inputs["income"]:
        return None
    return kind, inputs


# --- reading rates from the pages ------------------------------------------------

class Rates:
    """Looks figures up in the indexed pages and remembers which chunks were used."""

    def __init__(self, find_fn, today: date):
        self.find_fn = find_fn
        self.fy = fy_label(today)
        self.sources: list[Source] = []

    def _find(self, url_part: str, pattern: str) -> tuple[str, dict, re.Match]:
        hits = sorted(self.find_fn(url_part, pattern), key=lambda h: h[1].get("chunk_index", 0))
        if not hits:
            raise MissingRate(pattern)
        doc, meta = hits[0]
        return doc, meta, re.search(pattern, doc)

    def cite(self, doc: str, meta: dict) -> str:
        for s in self.sources:
            if s.text == doc:
                return f"[{s.number}]"
        self.sources.append(Source(len(self.sources) + 1, doc, meta, None))
        return f"[{len(self.sources)}]"

    def tax_table(self) -> tuple[list[tuple[float, float, float]], str, float, str]:
        """(brackets as (threshold, tax up to it, rate), citation, Medicare levy rate, citation)."""
        year = self.fy.replace("-", "[-–]")
        doc, meta, _ = self._find(TAX_URL, rf"Resident tax rates {year}")
        brackets = [(_money(over), _money(base or "0"), float(cents) / 100) for base, cents, over in
                    re.findall(r"(?:\$([\d,]+) plus )?([\d.]+)c for each \$1 over \$([\d,]+)", doc)]
        if len(brackets) < 3:
            raise MissingRate("tax brackets")
        after = meta.get("chunk_index", 0)          # each year's table has its own levy note below it
        pattern = r"(?:don't|don’t|do not) include the Medicare levy of ([\d.]+)%"
        notes = sorted((h for h in self.find_fn(TAX_URL, pattern) if h[1].get("chunk_index", 0) >= after),
                       key=lambda h: h[1].get("chunk_index", 0))
        if not notes:
            raise MissingRate("Medicare levy")
        levy = float(re.search(pattern, notes[0][0]).group(1)) / 100
        return sorted(brackets), self.cite(doc, meta), levy, self.cite(*notes[0])

    def concessional_cap(self) -> tuple[float, str]:
        doc, meta, m = self._find(
            CAP_URL, rf"From 1 July {self.fy[:4]}, the concessional contributions cap is \$([\d,]+)")
        return _money(m.group(1)), self.cite(doc, meta)

    def contributions_tax(self) -> tuple[float, str]:
        doc, meta, m = self._find(SACRIFICE_URL, r"taxed in the super fund at a rate of ([\d.]+)%")
        return float(m.group(1)) / 100, self.cite(doc, meta)

    def division_293_threshold(self) -> tuple[float, str, dict]:
        """Returned uncited: it is only mentioned when the income is over it."""
        doc, meta, m = self._find(SACRIFICE_URL, r"Division 293 purposes is more than \$([\d,]+)")
        return _money(m.group(1)), doc, meta


def _money(text: str) -> float:
    return float(text.replace(",", ""))


# --- the arithmetic --------------------------------------------------------------

def income_tax(income: float, brackets) -> float:
    """Tax before the Medicare levy and any offsets."""
    for threshold, base, rate in reversed(brackets):
        if income > threshold:
            return base + rate * (income - threshold)
    return 0.0


def marginal(income: float, brackets) -> float:
    return next((rate for threshold, _, rate in reversed(brackets) if income > threshold), 0.0)


def monthly_repayment(loan: float, annual_rate: float, years: float) -> float:
    """Principal and interest, repaid monthly. Rates as fractions."""
    r, n = annual_rate / 12, round(years * 12)
    return loan / n if r == 0 else loan * r / (1 - (1 + r) ** -n)


def balance_after(start: float, annual_return: float, fee: float, years: float) -> float:
    return start * (1 + annual_return - fee) ** years


# --- answers ---------------------------------------------------------------------

def _d(amount: float) -> str:
    return f"${amount:,.0f}"


def _p(rate: float) -> str:
    return f"{round(rate * 100, 4):g}%"


_TAX_LIMITS = ("This assumes you are an Australian resident for the full year and pay the full Medicare levy. "
               "It leaves out tax offsets and the Medicare levy surcharge.")


def _marginal_rate(inputs, rates: Rates) -> str:
    income = inputs["income"]
    brackets, table, levy, note = rates.tax_table()
    rate, tax = marginal(income, brackets), income_tax(income, brackets)
    return (
        f"For a taxable income of {_d(income)} in {rates.fy}:\n\n"
        f"- Marginal income tax rate: {_p(rate)} {table}\n"
        f"- Medicare levy, charged on top: {_p(levy)} {note}\n"
        f"- Combined rate on each extra dollar: {_p(rate + levy)}\n\n"
        f"Estimated tax for the year: {_d(tax)} income tax plus {_d(levy * income)} Medicare levy, "
        f"{_d(tax + levy * income)} in total. {_TAX_LIMITS}")


def _salary_sacrifice(inputs, rates: Rates) -> str:
    income, amount = inputs["income"], inputs["amount"]
    brackets, table, levy, note = rates.tax_table()
    super_rate, super_cite = rates.contributions_tax()
    cap, cap_cite = rates.concessional_cap()
    limit, limit_doc, limit_meta = rates.division_293_threshold()

    def total(x):
        return income_tax(x, brackets) + levy * x

    less_tax = total(income) - total(income - amount)
    super_tax = super_rate * amount
    text = (
        f"Estimate for salary sacrificing {_d(amount)} from a taxable income of {_d(income)} in {rates.fy}:\n\n"
        f"- Income tax and Medicare levy without it: {_d(total(income))} {table} {note}\n"
        f"- With it (taxable income {_d(income - amount)}): {_d(total(income - amount))}\n"
        f"- Reduction in your tax: {_d(less_tax)}\n"
        f"- Tax paid inside super on the contribution, at {_p(super_rate)}: {_d(super_tax)} {super_cite}\n"
        f"- **Net tax saving: about {_d(less_tax - super_tax)}**\n\n"
        f"The money goes into your super, so you can't spend it now. It counts towards the concessional "
        f"contributions cap of {_d(cap)} {cap_cite}, which also includes your employer's contributions.")
    if amount > cap:
        text += f" {_d(amount)} is over that cap, so this estimate does not apply to the excess."
    if income > limit:
        text += f" Above {_d(limit)}, Division 293 tax may also apply {rates.cite(limit_doc, limit_meta)}; it is not included here."
    return f"{text} {_TAX_LIMITS}"


def _cap_room(inputs, rates: Rates) -> str:
    done = inputs["contributed"]
    cap, cite = rates.concessional_cap()
    left = cap - done
    result = (f"**{_d(left)} remaining**" if left >= 0 else f"**{_d(-left)} over the cap**")
    return (
        f"The concessional contributions cap for {rates.fy} is {_d(cap)} {cite}. "
        f"{_d(cap)} minus {_d(done)} already contributed leaves {result}.\n\n"
        f"The cap includes your employer's contributions as well as salary sacrifice and contributions you "
        f"claim a deduction for, so check that your {_d(done)} covers all of them. Unused cap from earlier "
        f"years may raise your limit if you are eligible.")


def _repayment_change(inputs, rates: Rates) -> str:
    loan, rise = inputs["loan"], inputs["rate_rise"] / 100
    start = inputs["rate"] / 100 if "rate" in inputs else ASSUMED_LOAN_RATE
    years = inputs.get("years", ASSUMED_LOAN_YEARS)
    before, after = monthly_repayment(loan, start, years), monthly_repayment(loan, start + rise, years)
    assumed = [name for name, key in (("starting rate", "rate"), ("loan term", "years")) if key not in inputs]
    note = f" The {' and '.join(assumed)} {'are' if len(assumed) > 1 else 'is'} assumed." if assumed else ""
    return (
        f"On a {_d(loan)} loan over {years:g} years, a {_p(rise)} rise from {_p(start)} to {_p(start + rise)} "
        f"adds **about {_d(after - before)} a month** ({_d(before)} to {_d(after)}).{note}\n\n"
        f"This is the standard principal-and-interest repayment formula, not a figure from a document. "
        f"It leaves out fees, and your lender may not pass on the same change.")


def _fee_difference(inputs, rates: Rates) -> str:
    low, high = sorted((inputs["fee_a"] / 100, inputs["fee_b"] / 100))
    years = inputs["years"]
    start = inputs.get("balance", ASSUMED_BALANCE)
    a, b = (balance_after(start, ASSUMED_RETURN, fee, years) for fee in (low, high))
    return (
        f"Starting with {_d(start)} and earning {_p(ASSUMED_RETURN)} a year before fees, after {years:g} years:\n\n"
        f"- At a {_p(low)} fee: about {_d(a)}\n"
        f"- At a {_p(high)} fee: about {_d(b)}\n"
        f"- **Difference: about {_d(a - b)}**\n\n"
        f"The {'return' if 'balance' in inputs else 'starting balance and return'} are assumptions. This is a "
        f"compound-growth calculation, not a figure from a document, and leaves out new contributions, "
        f"flat-dollar fees and tax. Actual returns vary.")


_ANSWERS = {"marginal_rate": _marginal_rate, "salary_sacrifice": _salary_sacrifice, "cap_room": _cap_room,
            "repayment_change": _repayment_change, "fee_difference": _fee_difference}


def calculate(question: str, kind: str, inputs: dict, find_fn, today: date | None = None) -> Answer:
    rates = Rates(find_fn, today or date.today())
    try:
        text = _ANSWERS[kind](inputs, rates)
    except MissingRate as ex:
        return Answer(question, NOT_FOUND, "not_found", problems=[f"rate not found in the indexed pages: {ex}"])
    return Answer(question, text, "answered", cited=rates.sources, retrieved=rates.sources)
