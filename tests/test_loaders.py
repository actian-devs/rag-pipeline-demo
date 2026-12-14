"""Tests for the loading stage."""

from pathlib import Path
import pytest

from loaders import _detect_mime, _route, load

# Unknown extension to force the magic-byte path.
UNKNOWN = ".q9z"


@pytest.mark.parametrize("header,expected", [
    (b"%PDF-1.7 trailing", "application/pdf"),
    (b"\x89PNG\r\n\x1a\n----", "image/png"),
    (b"\xff\xd8\xff\xe0jfif", "image/jpeg"),
    (b"\x00\x00\x00\x18ftypmp42", "video/mp4"),
    (b"\x00\x01\x02\x03random!!", "application/octet-stream"),
])
def test_detect_mime_sniffs_magic_bytes(tmp_path, header, expected):
    f = tmp_path / f"file{UNKNOWN}"
    f.write_bytes(header)
    assert _detect_mime(f) == expected


@pytest.mark.parametrize("mime,name", [
    ("text/plain", "text"),
    ("text/markdown", "text"),
    ("application/pdf", "pdf"),
    ("image/png", "image"),
    ("audio/mpeg", "audio"),
    ("video/mp4", "video"),
    ("application/octet-stream", None),
])
def test_route(mime, name):
    assert _route(mime) == name


def test_load_single_text_file_metadata_contract(tmp_path):
    f = tmp_path / "doc.txt"
    f.write_text("hello world")
    (d,) = list(load(f))
    assert d.page_content == "hello world"
    assert d.metadata == {
        "context_id": str(f.resolve()),
        "rel_path": "doc.txt",
        "title": "doc.txt",
        "source": str(f),
        "mime_type": "text/plain",
        "modality": "text",
    }


def test_context_id_does_not_depend_on_the_source_root(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("B")
    (from_parent,) = load(tmp_path)
    (from_sub,) = load(tmp_path / "sub")
    assert from_parent.metadata["context_id"] == from_sub.metadata["context_id"]
    assert from_parent.metadata["rel_path"] == str(Path("sub/b.txt"))


def test_load_image_is_reference_only(tmp_path):
    from PIL import Image
    p = tmp_path / "pic.png"
    Image.new("RGB", (4, 3)).save(p)
    (d,) = list(load(p))
    assert d.metadata["modality"] == "image"
    assert d.page_content == ""
    assert d.metadata["ref"] == str(p)


def test_load_pdf_text_layer_becomes_a_text_doc(tmp_path):
    fitz = pytest.importorskip("fitz")
    p = tmp_path / "doc.pdf"
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "Hello PDF")
    doc.save(str(p))
    doc.close()
    (page,) = list(load(p))
    assert page.metadata["modality"] == "text"
    assert page.metadata["source_modality"] == "pdf"
    assert page.metadata["ref"] == str(p)
    assert "Hello PDF" in page.page_content


def test_load_pdf_scanned_page_stays_for_the_extractor(tmp_path):
    fitz = pytest.importorskip("fitz")
    p = tmp_path / "scan.pdf"
    doc = fitz.open()
    doc.new_page()
    doc.save(str(p))
    doc.close()
    (page,) = list(load(p))
    assert page.metadata["modality"] == "pdf"
    assert page.page_content == ""


@pytest.mark.parametrize("name,language", [
    ("a.ts", "typescript"),   # MIME guesses video/mp2t
    ("a.go", "go"),           # MIME guesses nothing
    ("a.py", "python"),
])
def test_code_files_route_by_extension(tmp_path, name, language):
    (tmp_path / name).write_text("x = 1\n")
    (doc,) = load(tmp_path)
    assert doc.metadata["modality"] == "code"
    assert doc.metadata["language"] == language


def test_skipped_paths_are_not_loaded(tmp_path):
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "a.js").write_text("x")
    (tmp_path / "uv.lock").write_text("x")
    (tmp_path / "keep.py").write_text("x = 1")
    assert [d.metadata["rel_path"] for d in load(tmp_path)] == ["keep.py"]


def test_source_under_a_skipped_dir_name_still_loads(tmp_path):
    (tmp_path / "build").mkdir()
    (tmp_path / "build" / "a.txt").write_text("A")
    assert len(list(load(tmp_path / "build"))) == 1


def _git_repo(tmp_path):
    import subprocess
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    return tmp_path


def test_gitignored_paths_are_skipped(tmp_path):
    root = _git_repo(tmp_path)
    (root / ".gitignore").write_text("secret.py\nbuilt/\n")
    (root / "built").mkdir()
    (root / "built" / "out.py").write_text("x = 1")
    (root / "secret.py").write_text("key = 1")
    (root / "keep.py").write_text("y = 2")

    reasons = []
    loaded = [d.metadata["rel_path"] for d in load(root, on_skip=lambda p, r: reasons.append(r))]
    assert loaded == ["keep.py"]
    assert any("ignored by .gitignore" in r for r in reasons)
    # The override has to reach everything the ignore file hid (.gitignore itself
    # stays out: no routable MIME).
    assert len(list(load(root, use_gitignore=False))) == 3


def test_undecodable_file_is_skipped_not_raised(tmp_path):
    (tmp_path / "good.py").write_text("x = 1")
    (tmp_path / "bad.py").write_bytes(b"x = '\xe2\x28\xa1'")

    skipped = []
    loaded = [d.metadata["rel_path"]
              for d in load(tmp_path, on_skip=lambda p, r: skipped.append((p.name, r)))]
    assert loaded == ["good.py"]
    assert skipped == [("bad.py", "not valid UTF-8")]


def test_broken_files_are_skipped_not_raised(tmp_path):
    (tmp_path / "bad.pdf").write_bytes(b"%PDF-1.7 truncated garbage")
    (tmp_path / "bad.png").write_bytes(b"\x89PNG\r\n\x1a\nnot-a-real-image")
    (tmp_path / "good.txt").write_text("ok")

    skipped = []
    loaded = [d.metadata["rel_path"]
              for d in load(tmp_path, on_skip=lambda p, r: skipped.append(p.name))]
    assert loaded == ["good.txt"]
    assert sorted(skipped) == ["bad.pdf", "bad.png"]


@pytest.mark.parametrize("name", ["app.log", "voice.m4a"])
def test_mime_routing_ignores_host_tables(name):
    # Both are unknown to Python's built-in table and only routed via our overrides.
    assert _route(_detect_mime(Path(name))) is not None


def test_uploads_are_content_addressed_and_stay_inside_the_upload_dir(tmp_path):
    from loaders import save_upload

    first = save_upload(b"same bytes", "notes.txt", tmp_path)
    assert save_upload(b"same bytes", "notes.txt", tmp_path) == first   # re-upload replaces
    assert save_upload(b"other bytes", "notes.txt", tmp_path) != first  # no collision
    sneaky = save_upload(b"x", "../../etc/evil.txt", tmp_path)
    assert sneaky.parent.parent == tmp_path and sneaky.name == "evil.txt"
