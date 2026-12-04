"""Train TGN model."""
from __future__ import annotations

import argparse

from _bootstrap import bootstrap_src

bootstrap_src()

from ml.temporal.tgn import train_tgn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint-dir", default=None)
    ap.add_argument("--output-path", default=None)
    ap.add_argument("--only-events", nargs="*", default=None,
                    help="held-out event names, e.g. --only-events sydneysiege")
    ap.add_argument("--time-windows", nargs="*", type=int, default=None)
    ap.add_argument("--count-windows", nargs="*", type=int, default=None)
    ap.add_argument("--no-heartbeat", action="store_true")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--no-baseline-features", action="store_true")
    a = ap.parse_args()
    train_tgn(
        output_path=a.output_path,
        checkpoint_dir=a.checkpoint_dir,
        only_splits=a.only_events,
        time_windows=a.time_windows,
        count_windows=a.count_windows,
        heartbeat=not a.no_heartbeat,
        epochs=a.epochs,
        use_baseline_features=not a.no_baseline_features,
    )


if __name__ == "__main__":
    main()
