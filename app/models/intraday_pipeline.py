import subprocess
import sys


STEPS = [
    (
        "TRAIN MODEL",
        "app.models.intraday_target_model",
    ),
    (
        "BACKTEST",
        "app.models.intraday_backtest",
    ),
    (
        "CONFIDENCE TEST",
        "app.models.intraday_confidence_test",
    ),
]


def run_step(name, module):

    print()
    print("#" * 70)
    print(f"# {name}")
    print("#" * 70)
    print()

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            module,
        ]
    )

    if result.returncode != 0:

        print()
        print(
            f"FAILED: {name}"
        )

        return False

    print()
    print(
        f"COMPLETED: {name}"
    )

    return True


def main():

    print()
    print("=" * 70)
    print("TRADING AI - INTRADAY PIPELINE")
    print("=" * 70)

    for name, module in STEPS:

        if not run_step(
            name,
            module
        ):

            print()
            print(
                "PIPELINE STOPPED."
            )

            return

    print()
    print("=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)

    print()
    print(
        "To generate the latest signal:"
    )

    print()

    print(
        "python -m "
        "app.models.intraday_live_predictor"
    )


if __name__ == "__main__":
    main()