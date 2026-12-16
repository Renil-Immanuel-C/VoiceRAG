import os
import subprocess

import pymupdf
import pytest

from voicerag import pdf_reader
from voicerag.pdf_reader import NoExtractableTextError, PDFReadError, read_pdf, read_pdf_bytes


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


# ---- hostile files -----------------------------------------------------------------
def test_page_limit(make_pdf):
    with pytest.raises(PDFReadError, match="more than 2 pages"):
        read_pdf(make_pdf("long.pdf", ["a", "b", "c"]), max_pages=2)


def test_password_protected(tmp_path):
    doc = pymupdf.open()
    doc.new_page().insert_text((50, 50), "secret")
    path = tmp_path / "locked.pdf"
    doc.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="x", owner_pw="y")
    with pytest.raises(PDFReadError, match="password-protected"):
        read_pdf(path)


def test_slow_pdf_is_stopped(make_pdf, monkeypatch, tmp_path):
    worker = tmp_path / "worker.py"
    worker.write_text("import time; time.sleep(60)")
    monkeypatch.setattr(pdf_reader, "_WORKER", worker)
    with pytest.raises(PDFReadError, match="longer than 1 seconds"):
        read_pdf(make_pdf("slow.pdf", ["x"]), timeout_s=1)


def test_parser_crash_does_not_affect_the_app(make_pdf, monkeypatch, tmp_path):
    worker = tmp_path / "worker.py"
    worker.write_text("import os; os._exit(139)")
    monkeypatch.setattr(pdf_reader, "_WORKER", worker)
    with pytest.raises(PDFReadError, match="corrupt"):
        read_pdf(make_pdf("crash.pdf", ["x"]))


def test_random_bytes_after_a_pdf_header():
    with pytest.raises(PDFReadError):
        read_pdf_bytes("junk.pdf", b"%PDF-1.7\n" + os.urandom(20_000))


def test_parser_process_never_receives_api_keys(make_pdf, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "secret")
    seen = {}
    real = subprocess.run
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: (seen.update(k["env"]), real(*a, **k))[1])
    read_pdf(make_pdf("a.pdf", ["text"]))
    assert seen and not any("KEY" in name.upper() or "TOKEN" in name.upper() for name in seen)


def test_reading_leaves_no_files_behind(make_pdf, monkeypatch, tmp_path):
    data = make_pdf("a.pdf", ["text"]).read_bytes()
    empty = tmp_path / "work"
    empty.mkdir()
    monkeypatch.chdir(empty)
    read_pdf_bytes("a.pdf", data)
    assert list(empty.iterdir()) == []
