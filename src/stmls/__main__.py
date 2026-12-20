"""Allow `python -m stmls` without running inference on import."""
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
