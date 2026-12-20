"""Keep generated outputs outside STMLS source files."""

from pathlib import Path


def validate_output_path(path: str | Path) -> Path:
    """Protect the source checkout or, for an installed copy, the package itself."""
    output = Path(path).expanduser().resolve()
    package = Path(__file__).resolve().parent
    root = package
    if package.parent.name == "src" and (package.parent.parent / "pyproject.toml").is_file():
        root = package.parent.parent
    if output.is_relative_to(root):
        raise ValueError("Choose an output location outside the STMLS source directory")
    return output
