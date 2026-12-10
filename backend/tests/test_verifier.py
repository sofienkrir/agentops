from app.rag.context import EvidencePool
from app.rag.retriever import Passage
from app.schemas.research import Finding
from app.tools.registry import ToolResult
from app.verification.verifier import EvidenceVerifier, filter_unsupported_sentences


def _pool():
    pool = EvidencePool()
    pool.add(Passage("d1:p1:c0", "d1", "annual.pdf", 1, 0,
                     "Revenue reached EUR 412.6 million in 2025, compared with EUR 389.1 million in 2024. "
                     "The three largest customers accounted for 38% of revenue in 2025.", 1.0), "Q1")
    pool.add(Passage("d2:p2:c1", "d2", "note.pdf", 2, 1,
                     "Liquidity risk is elevated because the EUR 120 million term loan matures in March 2027.",
                     0.9), "Q1")
    return pool


CALC = ToolResult("T1", "calculate", {"operation": "percent_change", "values": [389.1, 412.6]}, True,
                  {"operation": "percent_change", "values": [389.1, 412.6], "result": 6.0396,
                   "formula": "(new - old) / |old| x 100", "label": "revenue"}, None, 0.1)


def verify(statement, evidence_ids, kind="fact", tools=None, context=None):
    verifier = EvidenceVerifier(_pool(), [CALC], context)
    return verifier.verify(Finding(statement=statement, evidence_ids=evidence_ids, kind=kind,
                                   tool_result_ids=tools or []))


def test_supported_fact_is_verified_with_quote():
    result = verify("Revenue reached EUR 412.6 million in 2025.", ["E1"])
    assert result.status == "verified"
    assert result.citations[0].page_number == 1
    assert "412.6" in result.citations[0].quote


def test_wrong_number_is_caught():
    result = verify("Revenue reached EUR 450.0 million in 2025.", ["E1"])
    assert result.status == "unsupported"  # an invented number is never accepted
    assert any("450" in issue for issue in result.issues)


def test_claim_unrelated_to_its_citation_is_unsupported():
    result = verify("The company plans to acquire a Spanish airline next year.", ["E2"])
    assert result.status == "unsupported"


def test_fabricated_citation_ids_are_removed():
    result = verify("Revenue reached EUR 412.6 million in 2025.", ["E1", "E99"])
    assert result.evidence_ids == ["E1"]
    assert any("E99" in issue for issue in result.issues)
    only_fake = verify("Revenue reached EUR 412.6 million in 2025.", ["E42"])
    assert only_fake.status == "unsupported" and not only_fake.citations


def test_analysis_needs_a_successful_tool_and_matching_numbers():
    ok = verify("Revenue increased by 6.04% from 2024 to 2025.", ["E1"], kind="analysis", tools=["T1"])
    assert ok.status == "verified"
    no_tool = verify("Revenue increased by 6.04% from 2024 to 2025.", ["E1"], kind="analysis")
    assert no_tool.status == "unsupported"
    wrong = verify("Revenue increased by 9.5% from 2024 to 2025.", ["E1"], kind="analysis", tools=["T1"])
    assert wrong.status == "unsupported"


def test_document_metadata_supports_organisation_names():
    without = verify("Kestrel Freight Group: the largest customers accounted for 38% in 2025.", ["E1"])
    with_ctx = verify("Kestrel Freight Group: the largest customers accounted for 38% in 2025.", ["E1"],
                      context={"d1": "annual.pdf Kestrel Freight Group"})
    assert with_ctx.support_score > without.support_score
    assert with_ctx.status == "verified"


def test_verify_all_summary():
    verifier = EvidenceVerifier(_pool(), [CALC])
    findings = [Finding(statement="Revenue reached EUR 412.6 million in 2025.", evidence_ids=["E1"]),
                Finding(statement="Profits tripled to EUR 900 million.", evidence_ids=["E7"])]
    results, summary = verifier.verify_all(findings)
    data = summary.to_dict()
    assert data["verified"] == 1 and data["unsupported"] == 1
    assert data["invalid_citations_removed"] == 1
    assert data["citation_coverage"] == 0.5


def test_narrative_sentences_with_unverified_numbers_are_dropped():
    text = "Revenue reached 412.6 million. Profit tripled to 900 million. Risks remain."
    kept, dropped = filter_unsupported_sentences(text, [412.6])
    assert "900" not in kept and "Risks remain." in kept
    assert dropped == ["Profit tripled to 900 million."]


def test_abbreviations_and_number_words_match():
    from app.verification.verifier import support_score

    score, missing = support_score(
        "The report states revenue of €21,450 million for the first nine months of 2025.",
        "Sustained revenue growth to €21,450M in 9M 2025.")
    assert score >= 0.6, missing
    score, _ = support_score("EBITDA of EUR 2.3 billion.", "EBITDA of €2.3bn.")
    assert score == 1.0


def test_figure_from_a_multi_period_table_needs_a_period():
    from app.verification.verifier import EvidenceVerifier

    table = "Key figures 9M 2025 In EUR M 9M 2024 9M 2025 Revenue 20,980 21,450 EBITDA margin 15.2% 15.7%"
    pool = EvidencePool()
    pool.add(Passage("d9:p2:c0", "d9", "release.pdf", 2, 0, table, 1.0), "Q1")
    ambiguous = EvidenceVerifier(pool, []).verify(
        Finding(statement="The reported EBITDA margin is 15.2%.", evidence_ids=["E1"]))
    assert ambiguous.status == "partially_supported"
    assert any("Period unclear" in i for i in ambiguous.issues)
    clear = EvidenceVerifier(pool, []).verify(
        Finding(statement="The EBITDA margin was 15.7% in 9M 2025.", evidence_ids=["E1"]))
    assert clear.status == "verified", clear.issues



def test_abbreviated_month_in_a_dated_figure():
    from app.verification.verifier import support_score

    score, missing = support_score("EBITDA was EUR 4,936 million at 30 Sep 2024.",
                                   "EBITDA rose compared with €4,936M at September 30, 2024.")
    assert "sep" not in missing and score == 1.0, missing


def test_table_columns_combined_and_split_headers():
    from app.verification.verifier import table_columns, table_periods_of

    combined = "In EUR M 9M 2024 9M 2025 Variation Revenue 20,980 21,450 +2.2% EBITDA margin 15.0% 15.5% +50bps"
    assert table_columns(combined) == ["9M 2024", "9M 2025"]
    assert table_periods_of(20980, combined) == ["9M 2024"]
    assert table_periods_of(15.5, combined) == ["9M 2025"]
    split = ("Q3 Q3 9M 9M 12M Q3 Q3 9M 9M 12M Note 2025 2024 2025 2024 2024 2025 2024 2025 2024 2024 "
             "1 Revenue 10,100 11,200 30,300 30,400 41,500 Profit for the period 800 2,100 2,000 3,000 4,400")
    assert table_periods_of(30300, split) == ["9M 2025"]
    assert table_periods_of(800, split) == ["Q3 2025"]


def test_value_from_the_wrong_table_column_is_rejected():
    table = "Key figures In EUR M 9M 2024 9M 2025 Variation Revenue 20,980 21,450 +2.2% EBITDA 3,150 3,310 +5%"
    pool = EvidencePool()
    pool.add(Passage("d9:p2:c0", "d9", "release.pdf", 2, 0, table, 1.0), "Q1")
    wrong = EvidenceVerifier(pool, []).verify(
        Finding(statement="Revenue for 9M 2025 was EUR 20,980 million.", evidence_ids=["E1"]))
    assert wrong.status == "unsupported"
    assert any("Column mismatch" in i and "9M 2024" in i for i in wrong.issues)
    right = EvidenceVerifier(pool, []).verify(
        Finding(statement="Revenue for 9M 2025 was EUR 21,450 million.", evidence_ids=["E1"]))
    assert right.status == "verified", right.issues


def _section_pool():
    pool = EvidencePool()
    pool.add(Passage("d1:p12:c0", "d1", "interim.pdf", 12, 0,
                     "Financial review 9M 2025\nEBITDA increased by 22% to USD 1.3bn (USD 1.0bn), and the "
                     "EBITDA margin improved by 1.9 percentage points to 11.4% (9.5%).", 1.0), "Q1")
    pool.add(Passage("d1:p5:c0", "d1", "interim.pdf", 5, 0,
                     "Review Q3 2025\nRevenue amounted to USD 14.2bn (USD 15.8bn), down by 9.9% "
                     "year-on-year.", 1.0), "Q1")
    return pool


def test_claim_period_must_match_the_section_period():
    verifier = EvidenceVerifier(_section_pool(), [])
    wrong = verifier.verify(Finding(statement="EBITDA margin for Q3 2025 was 11.4%.", evidence_ids=["E1"]))
    assert wrong.status == "partially_supported"
    assert any("Period mismatch" in i and "9M 2025" in i for i in wrong.issues)
    right = verifier.verify(Finding(statement="Revenue for Q3 2025 was USD 14.2bn.", evidence_ids=["E2"]))
    assert right.status == "verified"
    nine = verifier.verify(Finding(statement="The EBITDA margin for 9M 2025 was 11.4%.", evidence_ids=["E1"]))
    assert nine.status == "verified"


def test_multi_document_findings_name_their_company_and_repeats_are_dropped():
    from app.schemas.research import Citation, VerifiedFinding
    from app.verification.verifier import label_and_dedupe

    def vf(fid, statement, doc, status="verified"):
        return VerifiedFinding(id=fid, statement=statement, evidence_ids=["E1"], status=status,
                               support_score=1.0,
                               citations=[Citation(evidence_id="E1", document_id=doc, filename=f"{doc}.pdf",
                                                   page_number=1, chunk_id="c", quote="q")])

    docs = [{"id": "a", "filename": "a.pdf", "entity": "Amadeus"},
            {"id": "m", "filename": "m.pdf", "entity": "Maersk"}]
    out = label_and_dedupe([
        vf("F1", "Net financial debt at 30 Sep 2025 was EUR 2,219.9 million.", "a"),
        vf("F2", "Amadeus: net debt was EUR 2,219.9 million at 30 Sep 2025.", "a"),
        vf("F3", "Revenue for Q3 2025 was USD 14.2 billion.", "m"),
        vf("F4", "Revenue was EUR 1 million.", "m", status="unsupported"),
    ], docs)
    assert [f.statement for f in out] == [
        "Amadeus: Net financial debt at 30 Sep 2025 was EUR 2,219.9 million.",  # F2 repeats it
        "Maersk: Revenue for Q3 2025 was USD 14.2 billion.",
        "Revenue was EUR 1 million.",  # a rejected claim stays as the model drafted it
    ]
    single = label_and_dedupe([vf("F3", "Revenue for Q3 2025 was USD 14.2 billion.", "m")], docs[1:])
    assert single[0].statement == "Revenue for Q3 2025 was USD 14.2 billion."


def test_summary_sentences_with_figures_must_name_a_company():
    from app.verification.verifier import unnamed_figure_sentences
    text = ("Maersk reported revenue of USD 14.2 billion for Q3 2025. Net financial debt was "
            "EUR 2,219.9 million. Both documents cover 2025.")
    kept, dropped = unnamed_figure_sentences(text, ["Maersk", "Amadeus"])
    assert dropped == ["Net financial debt was EUR 2,219.9 million."]
    assert "Both documents cover 2025." in kept


def test_percent_written_out_matches_the_sign():
    verifier = EvidenceVerifier(_section_pool(), [])
    result = verifier.verify(Finding(statement="The EBITDA margin for 9M 2025 was 11.4 percent.",
                                     evidence_ids=["E1"]))
    assert result.status == "verified"


def test_summary_sentences_claiming_absence_are_removed():
    from app.verification.verifier import absence_sentences
    text = ("Maersk reported revenue of USD 14.2 billion for Q3 2025. The report does not provide net "
            "financial debt for Maersk, nor does it provide revenue for Amadeus.")
    kept, dropped = absence_sentences(text)
    assert kept == "Maersk reported revenue of USD 14.2 billion for Q3 2025."
    assert len(dropped) == 1
    kept, dropped = absence_sentences("For Amadeus, only net debt is disclosed, leaving other metrics absent.")
    assert kept == "" and dropped


def test_provide_only_counts_as_an_absence_claim():
    from app.verification.verifier import absence_sentences
    kept, dropped = absence_sentences("The available verified data provide only the net debt figure for Amadeus.")
    assert kept == "" and dropped
