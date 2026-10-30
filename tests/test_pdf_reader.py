import pytest

from voicerag.pdf_reader import NoExtractableTextError, PDFReadError, read_pdf


def test_extracts_text_with_page_numbers(make_pdf):
    path = make_pdf("doc.pdf", ["Alpha on page one.", "", "Gamma on page three."])
    doc = read_pdf(path)
    assert doc.name == "doc.pdf"
    assert doc.page_count == 3
    assert [p.page for p in doc.pages] == [1, 3]  # blank page 2 skipped, numbers preserved
    assert "Alpha" in doc.pages[0].text


def test_hash_is_content_based(make_pdf, tmp_path):
    a = make_pdf("a.pdf", ["same content"])
    b = tmp_path / "b.pdf"
    b.write_bytes(a.read_bytes())
    assert read_pdf(a).doc_hash == read_pdf(b).doc_hash


def test_missing_file():
    with pytest.raises(PDFReadError, match="not found"):
        read_pdf("nope.pdf")


def test_wrong_extension(tmp_path):
    f = tmp_path / "notes.txt"
    f.write_text("hello")
    with pytest.raises(PDFReadError, match="Not a .pdf"):
        read_pdf(f)


def test_fake_pdf_with_pdf_extension(tmp_path):
    f = tmp_path / "fake.pdf"
    f.write_text("this is not a pdf")
    with pytest.raises(PDFReadError, match="not a PDF"):
        read_pdf(f)


def test_empty_file(tmp_path):
    f = tmp_path / "empty.pdf"
    f.write_bytes(b"")
    with pytest.raises(PDFReadError, match="empty"):
        read_pdf(f)


def test_truncated_pdf(make_pdf):
    path = make_pdf("ok.pdf", ["some text"])
    path.write_bytes(path.read_bytes()[:150])  # keeps the %PDF header, breaks the rest
    with pytest.raises(PDFReadError):
        read_pdf(path)


def test_size_limit(make_pdf):
    path = make_pdf("big.pdf", ["text"])
    with pytest.raises(PDFReadError, match="exceeds"):
        read_pdf(path, max_mb=0)


def test_pdf_without_text_layer(make_pdf):
    path = make_pdf("scan.pdf", ["", ""])  # stands in for a scanned, image-only PDF
    with pytest.raises(NoExtractableTextError):
        read_pdf(path)
