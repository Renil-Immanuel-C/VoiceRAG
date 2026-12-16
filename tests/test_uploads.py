from voicerag.uploads import safe_filename


def test_safe_filename_blocks_path_tricks():
    assert safe_filename("../../etc/passwd") == "passwd.pdf"
    assert safe_filename("C:\\Users\\x\\report.pdf") == "report.pdf"
    assert safe_filename("my<>file?.PDF") == "my__file_.PDF"
    assert safe_filename("") == "document.pdf"


def test_safe_filename_keeps_other_alphabets_and_limits_length():
    assert safe_filename("日本語.pdf") == "日本語.pdf"
    assert len(safe_filename("x" * 500 + ".pdf")) <= 154
