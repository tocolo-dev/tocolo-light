"""Independent raw counts on unseen math, API fragments and emoji sequences."""

from boundary_labels import OUT
from language_benchmark import verify
from machine_pins import TEST, pinned

DIR = OUT / "confirm"
PINNED = pinned(TEST)

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    DIR.mkdir(exist_ok=True)
    verify(TEST, PINNED, DIR)
