"""Run coordination detection pipeline."""
from __future__ import annotations

from _bootstrap import bootstrap_src

bootstrap_src()

from actors.cluster import detect_coordination


def main() -> None:
    _ = detect_coordination()


if __name__ == "__main__":
    main()
