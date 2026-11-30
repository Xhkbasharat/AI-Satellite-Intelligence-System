
import pytest

from src.file_utils import (
    ensure_directory,
    is_supported_image,
    generate_unique_filename,
    list_files,
    get_file_size_mb,
)


def test_ensure_directory(tmp_path):
    directory = tmp_path / "new_folder"

    result = ensure_directory(directory)

    assert directory.exists()
    assert directory.is_dir()
    assert result == directory


def test_supported_image_extensions():
    assert is_supported_image("image.png")
    assert is_supported_image("image.jpg")
    assert is_supported_image("image.tiff")
    assert not is_supported_image("document.pdf")


def test_generate_unique_filename():
    first = generate_unique_filename("satellite.png")
    second = generate_unique_filename("satellite.png")

    assert first.endswith(".png")
    assert second.endswith(".png")
    assert first != second


def test_generate_unique_filename_rejects_invalid_extension():
    with pytest.raises(ValueError):
        generate_unique_filename("document.pdf")


def test_list_files(tmp_path):
    (tmp_path / "image.png").write_bytes(b"sample")
    (tmp_path / "notes.txt").write_text("sample")

    result = list_files(tmp_path, extensions={".png"})

    assert len(result) == 1
    assert result[0].name == "image.png"


def test_get_file_size_mb(tmp_path):
    file_path = tmp_path / "sample.bin"
    file_path.write_bytes(b"1234567890")

    size = get_file_size_mb(file_path)

    assert size > 0


def test_get_file_size_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        get_file_size_mb(tmp_path / "missing.bin")
