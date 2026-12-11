"""The model proposes figures; only what the passages print gets through."""

from app.rag.context import EvidencePool
from app.rag.retriever import Passage
from app.tools.llm_figures import merge_figures, normalize_period, verify_llm_figures

REVIEW = ("Review Q3 2025\nRevenue amounted to USD 14.2bn (USD 15.8bn), down by 9.9% year-on-year. "
          "Ocean's EBITDA dropped to USD 1.8bn (USD 4.0bn).")
SEGMENT = ("Financial review 9M 2025\nEBITDA increased by 22% or USD 225m to USD 1.3bn (USD 1.0bn), "
           "and the EBITDA margin improved by 1.9 percentage points to 11.4% (9.5%).")
NINE_MONTHS = ("Financial review 9M 2025\nRevenue decreased by USD 231m to USD 40.7bn (USD 40.9bn) "
               "in the first nine months of 2025")
TABLE = "Amounts in USD million Q3 2025 Q3 2024\nRevenue 14,206 15,762\nEBITDA margin 18. 9% 30. 4%"
AMADEUS = ("Net financial debt stood at €2,219.9 million at September 30, 2025 "
           "(equal to 0.90 times last-twelve-month EBITDA).")

DOCS = {"m": {"id": "m", "entity": "Maersk"}, "a": {"id": "a", "entity": "Amadeus"}}


def _pool():
    pool = EvidencePool()
    pool.add(Passage("m:p5:c0", "m", "maersk.pdf", 5, 0, REVIEW, 1.0), "Q1")    # E1
    pool.add(Passage("m:p12:c0", "m", "maersk.pdf", 12, 0, SEGMENT, 1.0), "Q1")  # E2
    pool.add(Passage("m:p15:c0", "m", "maersk.pdf", 15, 0, TABLE, 1.0), "Q1")    # E3
    pool.add(Passage("a:p2:c0", "a", "amadeus.pdf", 2, 0, AMADEUS, 1.0), "Q1")   # E4
    return pool


def _pool_with_nine_months():
    """The real 9M sentence, added as E5 by the tests that quote it."""
    pool = _pool()
    pool.add(Passage("m:p6:c0", "m", "maersk.pdf", 6, 0, NINE_MONTHS, 1.0), "Q1")  # E5
    return pool


def fig(**kw):
    base = {"evidence_id": "E1", "metric": "revenue", "period": "Q3 2025", "segment": None,
            "quote": "Revenue amounted to USD 14.2bn (USD 15.8bn), down by 9.9% year-on-year.",
            "as_written": "USD 14.2bn", "is_comparative": False, "is_change": False, "is_forecast": False}
    return {**base, **kw}


def check(*items):
    return verify_llm_figures(list(items), _pool(), DOCS)


def test_value_and_unit_are_computed_by_agentops_not_the_model():
    accepted, rejected = check(fig(value=999))  # the model's own "value" is ignored
    assert not rejected
    f = accepted[0]
    assert (f["value"], f["unit"], f["period"], f["entity"], f["page_number"]) == \
        (14200.0, "USD million", "Q3 2025", "Maersk", 5)
    assert f["source"] == "llm"


def test_invented_quote_or_number_is_rejected():
    _, rejected = check(fig(quote="Revenue amounted to USD 14.2bn, a record for all segments in every region."),
                        fig(as_written="USD 15.2bn"),
                        fig(evidence_id="E99"), fig(metric="happiness"))
    assert [r["reason"] for r in rejected] == [
        "quote is not in the cited passage", "number as written is not in the quote",
        "unknown evidence id", "unknown metric 'happiness'"]


def test_period_must_be_written_in_the_passage():
    accepted, _ = check(fig(evidence_id="E2", metric="ebitda_margin", as_written="11.4%",
                            quote="the EBITDA margin improved by 1.9 percentage points to 11.4% (9.5%).",
                            period="Q3 2025"))
    assert accepted[0]["period"] is None  # the section says 9M 2025, so "Q3 2025" is not kept
    assert "not written in the passage" in accepted[0]["period_note"]
    accepted, _ = check(fig(evidence_id="E2", metric="ebitda_margin", as_written="11.4%",
                            quote="the EBITDA margin improved by 1.9 percentage points to 11.4% (9.5%).",
                            period="9M 2025", segment="Logistics & Services"))
    assert accepted[0]["period"] == "9M 2025" and accepted[0]["is_segment"]


def _both_numbers(flag: bool):
    """The two real sentences, each with its current value and the prior one in brackets."""
    nine_months = NINE_MONTHS.split("\n")[1]
    return verify_llm_figures(
        [fig(as_written=w, is_comparative=flag) for w in ("USD 14.2bn", "USD 15.8bn")]
        + [fig(evidence_id="E5", period="9M 2025", quote=nine_months, as_written=w,
               is_comparative=flag) for w in ("USD 40.7bn", "USD 40.9bn")],
        _pool_with_nine_months(), DOCS)


def test_bracketed_prior_value_is_a_comparative_even_if_the_model_says_otherwise():
    accepted, rejected = _both_numbers(flag=False)
    assert not rejected
    assert [(f["value"], f["is_comparative"]) for f in accepted] == [
        (14200.0, False), (15800.0, True), (40700.0, False), (40900.0, True)]


def test_the_current_value_of_such_a_sentence_is_not_a_comparative_either():
    """The model marks every number of "USD 14.2bn (USD 15.8bn)" as a comparative, the current
    one included, and a comparative is left out of the comparisons. Only the text decides."""
    accepted, rejected = _both_numbers(flag=True)
    assert not rejected
    assert [(f["value"], f["is_comparative"]) for f in accepted] == [
        (14200.0, False), (15800.0, True), (40700.0, False), (40900.0, True)]


def test_table_cell_takes_the_unit_the_table_states():
    accepted, rejected = check(
        fig(evidence_id="E3", quote="Revenue 14,206 15,762", as_written="14,206", unit_context="USD million"),
        fig(evidence_id="E3", metric="ebitda_margin", quote="EBITDA margin 18.9% 30.4%", as_written="18.9%"),
        fig(evidence_id="E3", quote="Revenue 14,206 15,762", as_written="14,206", unit_context=None),
    )
    assert [(f["value"], f["unit"]) for f in accepted] == [(14206.0, "USD million"), (18.9, "%")]
    assert rejected[0]["reason"].startswith("currency or scale")


def test_dates_and_leverage():
    accepted, _ = check(
        fig(evidence_id="E4", metric="net_debt", quote=AMADEUS[:90], as_written="€2,219.9 million",
            period="30 Sep 2025"),
        fig(evidence_id="E4", metric="leverage", quote="(equal to 0.90 times last-twelve-month EBITDA)",
            as_written="0.90 times", period="30 Sep 2025"),
    )
    assert [(f["metric"], f["value"], f["unit"], f["period"]) for f in accepted] == [
        ("net_debt", 2219.9, "EUR million", "30 Sep 2025"), ("leverage", 0.9, "x", "30 Sep 2025")]


def test_normalize_period_forms():
    assert normalize_period("first nine months of 2025", "In the first nine months of 2025 ...") == "9M 2025"
    assert normalize_period("2025", "Revenue in 2025 ...") == "2025"
    assert normalize_period("2024", "Revenue in 2025 ...") is None
    assert normalize_period(None, "x") is None


def test_pattern_figures_are_kept_unless_the_model_reported_the_same_value():
    def f(metric, value, **kw):
        return {"document_id": "m", "metric": metric, "value": value, "unit": "USD million", **kw}
    llm = [f("revenue", 14200.0, source="llm", period="Q3 2025")]
    pattern = [f("revenue", 14200.0, period=None), f("revenue", 40700.0, period="2025"), f("ebitda", 2700.0)]
    assert [(x["metric"], x["value"], x["source"]) for x in merge_figures(llm, pattern)] == [
        ("revenue", 14200.0, "llm"), ("revenue", 40700.0, "pattern"), ("ebitda", 2700.0, "pattern")]


def test_a_passage_without_a_period_takes_the_heading_above_it():
    passage = "EBITDA declined by USD 837m to USD 7.7bn (USD 8.5bn), driven by the weaker Ocean results."
    above = "Review 9M 2025\nA.P. Moller - Maersk reports lower overall results year-on-year."
    assert normalize_period("9M 2025", passage, above) == "9M 2025"
    assert normalize_period("Q3 2025", passage, above) is None
    # the passage's own label wins over the heading above it
    assert normalize_period("Q3 2025", "Review Q3 2025\n" + passage, above) == "Q3 2025"



def test_a_tidied_quote_is_accepted_only_when_the_number_is_printed_in_the_passage():
    tidy = fig(evidence_id="E4", metric="leverage", as_written="0.90 times", period="30 Sep 2025",
               quote="Net financial debt stood at €2,219.9 million at September 30, 2025 "
                     "(equal to 0.90 times last-twelve-month EBITDA).")  # the PDF prints "twelvemonth"
    accepted, rejected = check(tidy)
    assert not rejected and accepted[0]["value"] == 0.9
    assert accepted[0]["sentence"].startswith("Net financial debt stood at")  # the passage's own text
    _, rejected = check({**tidy, "as_written": "0.95 times",
                         "quote": tidy["quote"].replace("0.90", "0.95")})
    assert rejected[0]["reason"] == "quote is not in the cited passage"


def test_pdf_spacing_before_punctuation_is_ignored():
    pool = _pool()
    pool.add(Passage("a:p2:c1", "a", "amadeus.pdf", 2, 1,
                     "Net financial debt was €2,219.9 million at September 30, 2025 "
                     "(0.90 times last-twelve-month EBITDA) .", 1.0), "Q1")  # E5
    accepted, rejected = verify_llm_figures([fig(
        evidence_id="E5", metric="leverage", as_written="0.90 times", period="30 Sep 2025",
        quote="(0.90 times last-twelve-month EBITDA).")], pool, DOCS)
    assert not rejected and accepted[0]["period"] == "30 Sep 2025"


def test_nine_month_periods_are_never_turned_into_the_full_year():
    passage = "Highlights for the nine months ended September 30, 2025: Group revenue was €4,895.3 million."
    assert normalize_period("9M 2025", passage) == "9M 2025"
    assert normalize_period("Jan-Sep 2025", passage) == "9M 2025"   # same period, AgentOps' form
    assert normalize_period("2025", passage) is None                # nine months are not the year
    assert normalize_period("Q3 2025", passage) is None
    assert normalize_period("2025", "Revenue in 2025 reached EUR 412.6 million.") == "2025"


def test_heading_at_the_foot_of_the_previous_page_governs_the_next_page(tmp_path):
    import io

    from app.core.config import Settings
    from app.services.container import build_container
    from app.tools.llm_figures import preceding_text_lookup
    from tests.conftest import make_pdf

    container = build_container(Settings(storage_dir=tmp_path / "s", app_env="test", llm_provider="demo"))
    try:
        pdf = make_pdf(tmp_path / "release.pdf", [
            "Press release. Amadeus reports its results. Highlights for the nine months ended September 2025:",
            "Group revenue increased 6.4%, to EUR 4,895.3 million, up 8.0% at constant currency."])
        doc = container.documents.save_upload(io.BytesIO(pdf.read_bytes()), "release.pdf")
        container.documents.wait(doc["id"])
        pool = EvidencePool()
        for passage in container.retriever.search("Group revenue", document_ids=[doc["id"]], top_k=1):
            pool.add(passage, "Q1")
        ev = pool.all()[0]
        assert ev.passage.page_number == 2
        above = preceding_text_lookup(container.db)(ev)
        assert normalize_period("9M 2025", ev.passage.text, above) == "9M 2025"
        assert normalize_period("2025", ev.passage.text, above) is None
    finally:
        container.shutdown()


def test_change_or_level_is_read_from_the_text_not_the_model_flag():
    from app.tools.llm_figures import _is_change
    q = "Revenue amounted to USD 14.2bn (USD 15.8bn), down by 9.9% year-on-year."
    assert not _is_change(q, "USD 14.2bn") and _is_change(q, "9.9%")
    q = "Revenue decreased by USD 231m to USD 40.7bn (USD 40.9bn) in the first nine months of 2025."
    assert _is_change(q, "USD 231m") and not _is_change(q, "USD 40.7bn")
    q = "EBITDA increased by 22% or USD 225m to USD 1.3bn (USD 1.0bn)."
    assert _is_change(q, "USD 225m") and not _is_change(q, "USD 1.3bn")
    accepted, _ = check(fig(is_change=True))  # the model's flag is ignored
    assert accepted[0]["is_change"] is False


def test_a_date_on_revenue_becomes_the_passage_period_or_none():
    passage = ("As a result, in the first nine months of 2025, Group revenue increased by 6.4% to "
               "€4,895.3 million. Net financial debt stood at €2,219.9 million at September 30, 2025.")
    pool = _pool()
    pool.add(Passage("a:p2:c2", "a", "amadeus.pdf", 2, 2, passage, 1.0), "Q1")  # E5
    accepted, _ = verify_llm_figures([
        fig(evidence_id="E5", quote=passage.split(". ")[0], as_written="€4,895.3 million", period="30 Sep 2025"),
        fig(evidence_id="E5", metric="net_debt", quote=passage.split(". ")[1], as_written="€2,219.9 million",
            period="30 Sep 2025")], pool, DOCS)
    assert [(f["metric"], f["period"]) for f in accepted] == [("revenue", "9M 2025"), ("net_debt", "30 Sep 2025")]


def test_a_number_labelled_another_figure_is_not_the_metric_the_model_filed_it_under():
    """Real reports print "Adjusted EBIT amounted to EUR 1,470.6 million": not an EBITDA."""
    passage = ("Adjusted EBIT amounted to €1,470.6 million, increasing 8.7% at constant currency. "
               "Ocean delivered an EBIT of USD 1.5bn (USD 3.1bn).")
    pool = _pool()
    pool.add(Passage("a:p2:c3", "a", "amadeus.pdf", 2, 3, passage, 1.0), "Q1")  # E5
    accepted, rejected = verify_llm_figures([
        fig(evidence_id="E5", metric="ebitda", as_written="€1,470.6 million", period=None,
            quote="Adjusted EBIT amounted to €1,470.6 million, increasing 8.7% at constant currency."),
        fig(evidence_id="E5", metric="ebitda", as_written="USD 1.5bn", period=None,
            quote="Ocean delivered an EBIT of USD 1.5bn (USD 3.1bn)."),
    ], pool, DOCS)
    assert not accepted
    assert [r["reason"] for r in rejected] == [
        "the quote reads this number as 'ebit', not as the EBITDA"] * 2


def test_the_place_of_a_number_in_a_list_of_figures_names_it():
    """"an EBITDA and EBIT of USD 2.7bn and USD 1.3bn, respectively": the second is the EBIT."""
    quote = "delivered an EBITDA and EBIT of USD 2.7bn and USD 1.3bn, respectively."
    pool = _pool()
    pool.add(Passage("m:p3:c0", "m", "maersk.pdf", 3, 0, "Highlights Q3 2025\n" + quote, 1.0), "Q1")
    accepted, rejected = verify_llm_figures([
        fig(evidence_id="E5", metric="ebitda", as_written="USD 2.7bn", quote=quote, period="Q3 2025"),
        fig(evidence_id="E5", metric="ebitda", as_written="USD 1.3bn", quote=quote, period="Q3 2025"),
    ], pool, DOCS)
    assert [(f["metric"], f["value"], f["period"]) for f in accepted] == [("ebitda", 2700.0, "Q3 2025")]
    assert rejected[0]["reason"] == "the quote reads this number as 'ebit', not as the EBITDA"


def test_a_table_row_that_names_no_figure_cannot_say_which_column_a_number_is():
    """"Ocean 26,659 27,486 5,133 ...": the model read 27,486 (2024 revenue) as an EBITDA."""
    row = ("Revenue EBITDA EBIT CAPEX 2025 2024 2025 2024 2025 2024 2025 2024\n"
           "Ocean 26,659 27,486 5,133 6,365 1,539 3,143 3,029 1,464\n"
           "Highlights 9M\nUSD million")
    pool = _pool()
    pool.add(Passage("m:p6:c0", "m", "maersk.pdf", 6, 0, row, 1.0), "Q1")  # E5
    accepted, rejected = verify_llm_figures([
        fig(evidence_id="E5", metric="ebitda", as_written="27,486", unit_context="USD million",
            period="9M 2025", segment="Ocean",
            quote="Ocean 26,659 27,486 5,133 6,365 1,539 3,143 3,029 1,464"),
        fig(evidence_id="E5", metric="revenue", as_written="26,659", unit_context="USD million",
            period="9M 2025", segment="Ocean",
            quote="Ocean 26,659 27,486 5,133 6,365 1,539 3,143 3,029 1,464"),
    ], pool, DOCS)
    assert not accepted
    assert [r["reason"] for r in rejected] == [
        "the quote names no figure, so it does not say which number is the EBITDA",
        "the quote names no figure, so it does not say which number is the Revenue"]
    # A single cell copied next to its row name says no more than the whole row.
    _, rejected = verify_llm_figures([fig(
        evidence_id="E5", metric="ebitda", as_written="26,659", unit_context="USD million",
        period="9M 2025", subject="Ocean", quote="Ocean 26,659")], pool, DOCS)
    assert rejected[0]["reason"] == "the quote names no figure, so it does not say which number is the EBITDA"
    # A row that does name the figure is read as before.
    labelled = "Revenue 14,206 15,762 40,657 40,888 55,482"
    pool.add(Passage("m:p4:c0", "m", "maersk.pdf", 4, 0,
                     "Highlights Q3\nUSD million\n" + labelled, 1.0), "Q1")  # E6
    accepted, rejected = verify_llm_figures([fig(
        evidence_id="E6", metric="revenue", as_written="14,206", unit_context="USD million",
        period="Q3 2025", quote=labelled)], pool, DOCS)
    assert not rejected and accepted[0]["value"] == 14206.0


def test_a_period_named_in_passing_is_not_the_period_of_the_figures_around_it():
    """Page 10 of an interim report: a "Financial review 9M 2025" section whose sentences
    mention "Q2 and Q3 2025" in passing. The revenue below it is a nine-month figure."""
    above = "Key initiatives in Q3\n\nOcean continues to prioritise strong customer outcomes.\n\n" \
            "Financial review 9M 2025\n\n"
    passage = ("Ocean delivered an EBIT of USD 1.5bn (USD 3.1bn), while operating in a volatile "
               "geopolitical environment. The result was driven by the substantial decline in freight "
               "rates, partially offset by the strong volume performance in Q2 and Q3 2025.\n\n"
               "Revenue decreased by USD 827m to USD 26.7bn (USD 27.5bn) and was impacted by the 15% "
               "decline in freight rates.")
    quote = "Revenue decreased by USD 827m to USD 26.7bn (USD 27.5bn)"
    assert normalize_period("Q3 2025", passage, above, quote) is None
    assert normalize_period("9M 2025", passage, above, quote) == "9M 2025"
    # A heading inside the passage still governs what follows it.
    assert normalize_period("Q3 2025", "Review Q3 2025\n" + passage, above, quote) == "Q3 2025"


def test_an_adjusted_or_underlying_measure_is_not_the_reported_figure():
    """"Adjusted profit increased 8.2%, to EUR 1,108.9 million" is not the profit of 1,088.2,
    and "The underlying profit was USD 2.7bn" is not the profit for the period."""
    amadeus = ("Profit increased 10.1%, to €1,088.2 million. Adjusted profit increased 8.2%, "
               "to €1,108.9 million.")
    maersk = "The underlying profit was USD 2.7bn (USD 3.9bn), reflecting the lower EBIT."
    pool = _pool()
    pool.add(Passage("a:p2:c4", "a", "amadeus.pdf", 2, 4, amadeus, 1.0), "Q1")   # E5
    pool.add(Passage("m:p6:c1", "m", "maersk.pdf", 6, 1, maersk, 1.0), "Q1")     # E6
    accepted, rejected = verify_llm_figures([
        fig(evidence_id="E5", metric="net_income", as_written="€1,088.2 million", period=None,
            quote="Profit increased 10.1%, to €1,088.2 million."),
        fig(evidence_id="E5", metric="net_income", as_written="€1,108.9 million", period=None,
            quote="Adjusted profit increased 8.2%, to €1,108.9 million."),
        fig(evidence_id="E6", metric="net_income", as_written="USD 2.7bn", period=None,
            quote="The underlying profit was USD 2.7bn (USD 3.9bn)"),
    ], pool, DOCS)
    assert [(f["metric"], f["value"]) for f in accepted] == [("net_income", 1088.2)]
    assert [r["reason"] for r in rejected] == [
        "the quote reads this number as an adjusted measure, not as the figure the report states",
        "the quote reads this number as an underlying measure, not as the figure the report states"]


def test_a_segment_figure_is_never_stored_as_the_whole_company_s():
    """The model read the Ocean column of a segment note, and the Ocean section's revenue, as
    the group's. A part named by the model must be named in the quote, and stays a segment."""
    note = ("Note 1 Segment information\nOcean Logistics & Services Terminals Consolidated total\n"
            "9M 2025\nTotal revenue 26,659 11,139 3,986 40,657\nUSD million")
    section = "Financial review 9M 2025\n\nRevenue decreased by USD 827m to USD 26.7bn (USD 27.5bn)."
    pool = _pool()
    pool.add(Passage("m:p19:c0", "m", "maersk.pdf", 19, 0, note, 1.0), "Q1")    # E5
    pool.add(Passage("m:p10:c0", "m", "maersk.pdf", 10, 0, section, 1.0), "Q1")  # E6
    accepted, rejected = verify_llm_figures([
        fig(evidence_id="E5", metric="revenue", as_written="26,659", unit_context="USD million",
            period="9M 2025", subject="Ocean", quote="Total revenue 26,659 11,139 3,986 40,657"),
        fig(evidence_id="E6", metric="revenue", as_written="USD 26.7bn", period="9M 2025",
            subject="Ocean", quote="Revenue decreased by USD 827m to USD 26.7bn (USD 27.5bn)."),
        fig(evidence_id="E1", metric="ebitda", as_written="USD 1.8bn", period="Q3 2025",
            subject="Ocean", quote="Ocean's EBITDA dropped to USD 1.8bn (USD 4.0bn)."),
    ], pool, DOCS)
    assert [r["reason"] for r in rejected] == ["the quote does not say it is about 'Ocean'"] * 2
    assert [(f["value"], f["is_segment"]) for f in accepted] == [(1800.0, True)]


def test_the_company_itself_is_not_read_as_one_of_its_segments():
    from app.tools.llm_figures import _subject_is_a_part
    assert not _subject_is_a_part("Group", "Maersk")
    assert not _subject_is_a_part("A.P. Moller - Maersk consolidated", "Maersk")
    assert not _subject_is_a_part("A.P. Moller - Maersk", "Maersk")   # the company's full name
    assert not _subject_is_a_part("Maersk", "Maersk")
    assert not _subject_is_a_part("", "Maersk")                      # no subject: nothing claimed
    assert _subject_is_a_part("Ocean", "Maersk")
    assert _subject_is_a_part("Managed by Maersk", "Maersk")         # a brand, not the company
    assert _subject_is_a_part("Logistics & Services", "Maersk")
    accepted, _ = check(fig(subject="Group"))                        # a group subject is kept
    assert accepted[0]["is_segment"] is False


def test_brackets_holding_another_kind_of_quantity_are_not_a_comparative():
    """The report writes this ratio two ways, and the brackets hold a ratio of the debt, not
    the debt a year earlier. Either way, the 0.90x is the figure of the day."""
    other = ("Net financial debt was €2,219.9 million at September 30, 2025 "
             "(0.90 times last-twelve-month EBITDA).")
    pool = _pool()
    pool.add(Passage("a:p2:c1", "a", "amadeus.pdf", 2, 1, other, 1.0), "Q1")  # E5
    for evidence_id, quote in (("E4", AMADEUS), ("E5", other)):
        accepted, rejected = verify_llm_figures(
            [fig(evidence_id=evidence_id, metric="leverage", as_written="0.90 times",
                 quote=quote, period="September 30, 2025")], pool, DOCS)
        assert not rejected, quote
        assert [(f["value"], f["is_comparative"]) for f in accepted] == [(0.9, False)], quote
