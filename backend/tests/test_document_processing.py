import pymupdf
import pytest

from app.document_processing.chunking import chunk_document, chunk_page
from app.document_processing.cleaning import clean_page, clean_pages, find_repeated_lines
from app.document_processing.extractor import ExtractionError, extract_pdf
from tests.conftest import make_pdf


def test_cleaning_removes_headers_page_numbers_and_hyphenation():
    pages = [
        f"ACME Corp - Confidential\nIn region {i} revenue grew because of strong finan-\ncial demand in Q{i}."
        f"\nPage {i} of 3"
        for i in range(1, 4)
    ]
    repeated = find_repeated_lines(pages)
    assert "ACME Corp - Confidential" in repeated
    cleaned = clean_pages(pages)
    assert all("Confidential" not in p and "Page" not in p for p in cleaned)
    assert "financial demand" in cleaned[0]


def test_clean_page_reflows_lines_but_keeps_paragraphs_and_bullets():
    text = "First line of a\nparagraph.\n\n- bullet one\n- bullet two"
    assert clean_page(text) == "First line of a paragraph.\n\n- bullet one\n- bullet two"


def test_chunks_never_cross_pages_and_have_stable_ids():
    pages = [(1, "Sentence one is here. " * 60), (2, "Another page entirely. " * 10)]
    chunks = chunk_document("doc1", pages, chunk_size=300, overlap=60)
    assert {c.page_number for c in chunks} == {1, 2}
    assert all(len(c.text) <= 300 for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert chunks[0].id == "doc1:p1:c0"
    page2 = [c for c in chunks if c.page_number == 2]
    assert all("Sentence one" not in c.text for c in page2)


def test_chunk_overlap_repeats_text_between_neighbours():
    text = " ".join(f"Sentence number {i} ends here." for i in range(40))
    chunks = chunk_page("d", 1, text, chunk_size=200, overlap=80)
    assert len(chunks) > 2
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert b.char_start < a.char_end  # overlapping windows
        assert b.char_start > a.char_start  # but always moving forward


def test_extract_pdf_keeps_page_numbers(tmp_path):
    path = make_pdf(tmp_path / "t.pdf", ["Alpha page text", "Beta page text", "Gamma page text"])
    doc = extract_pdf(path)
    assert doc.page_count == 3
    assert [p.page_number for p in doc.pages] == [1, 2, 3]
    assert "Beta" in doc.pages[1].text


def test_extract_pdf_rejects_textless_and_encrypted_and_corrupt(tmp_path):
    blank = pymupdf.open()
    blank.new_page()
    blank.save(tmp_path / "blank.pdf")
    with pytest.raises(ExtractionError, match="No extractable text"):
        extract_pdf(tmp_path / "blank.pdf")

    enc = pymupdf.open()
    enc.new_page().insert_text((72, 72), "secret")
    enc.save(tmp_path / "enc.pdf", encryption=pymupdf.PDF_ENCRYPT_AES_256,
             owner_pw="o", user_pw="u")
    with pytest.raises(ExtractionError, match="password"):
        extract_pdf(tmp_path / "enc.pdf")

    (tmp_path / "bad.pdf").write_bytes(b"%PDF-1.4 this is not really a pdf")
    with pytest.raises(ExtractionError):
        extract_pdf(tmp_path / "bad.pdf")


def test_extract_pdf_enforces_page_limit(tmp_path):
    path = make_pdf(tmp_path / "long.pdf", ["x"] * 5)
    with pytest.raises(ExtractionError, match="limit"):
        extract_pdf(path, max_pages=3)


def test_two_column_page_is_read_column_by_column(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=400)
    page.insert_textbox(pymupdf.Rect(40, 40, 560, 70), "Quarterly review spanning the whole page width.")
    page.insert_textbox(pymupdf.Rect(40, 90, 280, 200),
                        "Left column first line.\nLeft column second line.")
    page.insert_textbox(pymupdf.Rect(320, 90, 560, 200),
                        "Right column first line.\nRight column second line.")
    path = tmp_path / "columns.pdf"
    doc.save(path)
    text = extract_pdf(path).pages[0].text
    order = [text.index(s) for s in ("Quarterly review", "Left column first", "Left column second",
                                     "Right column first", "Right column second")]
    assert order == sorted(order)
    assert "Left column first line. Right" not in text.replace("\n", " ")


def test_short_title_line_is_not_glued_to_the_paragraph():
    text = ("Financial review 9M 2025\nRevenue decreased by USD 827m to USD 26.7bn, mainly driven by\n"
            "lower freight rates in the East-West network over the period.")
    cleaned = clean_page(text)
    assert cleaned.splitlines()[0] == "Financial review 9M 2025"
    assert "driven by lower freight rates" in cleaned


def test_table_of_contents_leaders_and_web_chrome_are_not_indexed():
    from app.document_processing.chunking import chunk_document
    page = ("Notes . . . . . . . . . . . . . . . . 18\nManagement's statement . . . . . . . . . . 23\n"
            "© Amadeus IT Group SA\nRevenue grew by 6.4% to EUR 4,895.3 million in the first nine months.")
    cleaned = clean_page(page)
    assert ". . . ." not in cleaned and "©" not in cleaned
    assert "Revenue grew by 6.4%" in cleaned
    chunks = chunk_document("d", [(1, "Trust Center"), (2, cleaned)])
    assert [c.page_number for c in chunks] == [2]
