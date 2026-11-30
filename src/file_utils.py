
from pathlib import Path
import uuid


SUPPORTED_IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
}


def ensure_directory(directory):
    """Create a directory if it does not exist."""

    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)

    return path


def is_supported_image(filename):
    """Check whether a filename has a supported image extension."""

    return Path(filename).suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS


def generate_unique_filename(filename):
    """Generate a unique filename while preserving its extension."""

    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError("Unsupported image file extension.")

    return f"{uuid.uuid4().hex}{extension}"


def list_files(directory, extensions=None):
    """List files in a directory, optionally filtering by extension."""

    path = Path(directory)

    if not path.exists():
        return []

    files = [
        file for file in path.iterdir()
        if file.is_file()
    ]

    if extensions is not None:
        allowed = {ext.lower() for ext in extensions}

        files = [
            file for file in files
            if file.suffix.lower() in allowed
        ]

    return sorted(files)


def get_file_size_mb(filepath):
    """Return file size in megabytes."""

    path = Path(filepath)

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    return path.stat().st_size / (1024 * 1024)
