import subprocess
import sys


SCRIPTS = [
    (
        "TRAIN MODEL",
        "app.models.hdfcbank_intraday_target_model",
    ),
    (
        "BACKTEST",
        "app.models.hdfcbank_intraday_backtest",
    ),
    (
        "COST TEST",
        "app.models.hdfcbank_intraday_cost_test",
    ),
]


def run_step(name, module):

    print()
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

    for name, module in SCRIPTS:

        success = run_step(
            name,
            module,
        )

        if not success:

            print()
            print(
                "Pipeline stopped because "
                "one step failed."
            )

            return

    print()
    print("=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)

    print()
    print(
        "Next: run the live predictor:"
    )

    print()
    print(
        "python -m "
        "app.models.hdfcbank_intraday_live_predictor"
    )


if __name__ == "__main__":
    main()