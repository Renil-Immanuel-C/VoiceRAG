from voicerag.uploads import delete_upload, safe_filename, save_upload


def test_safe_filename_blocks_path_tricks():
    assert safe_filename("../../etc/passwd") == "passwd.pdf"
    assert safe_filename("C:\\Users\\x\\report.pdf") == "report.pdf"
    assert safe_filename("my<>file?.PDF") == "my__file_.PDF"
    assert safe_filename("") == "document.pdf"


def test_same_name_different_content_does_not_collide(tmp_path):
    a = save_upload("doc.pdf", b"AAA", tmp_path)
    b = save_upload("doc.pdf", b"BBB", tmp_path)
    assert a != b and a.read_bytes() == b"AAA" and b.read_bytes() == b"BBB"


def test_delete_upload_removes_only_that_folder(tmp_path):
    a = save_upload("a.pdf", b"AAA", tmp_path)
    b = save_upload("b.pdf", b"BBB", tmp_path)
    import hashlib

    delete_upload(hashlib.sha256(b"AAA").hexdigest(), tmp_path)
    assert not a.exists() and b.exists()
