"""Select one compiled tile per shape on seed 501. Score only on seed 502."""

from statistics import median
from report import read_results


def ratio(rows, candidate, reference):
    return median(row[candidate] / row[reference] for row in rows.values())


def main():
    tuning = read_results("tiles-501.csv")
    validation = read_results("tiles-502.csv")
    ref = "tile-32-32-1-0"
    for shape, rows in tuning.items():
        selected = min(rows[0], key=lambda name: ratio(rows, name, ref))
        test = validation[shape]
        if rows[0].keys() != test[0].keys() or len(rows[0]) != 16:
            raise ValueError("Incomplete search grid")
        _, m, n, stages, mask = selected.split("-")
        base = f"tile-{m}-{n}"
        print(
            shape,
            selected,
            "vs default",
            round(ratio(test, selected, ref), 5),
            "vs default tile with matched stages and layout",
            round(ratio(test, selected, f"tile-32-32-{stages}-{mask}"), 5),
            "swizzled/plain",
            round(ratio(test, base + f"-{stages}-3", base + f"-{stages}-0"), 5),
            "double/single",
            round(ratio(test, base + f"-2-{mask}", base + f"-1-{mask}"), 5),
        )


def evaluate_pipeline():
    train = read_results("pipeline-503.csv")
    test = read_results("pipeline-504.csv")
    ref = "tile-32-32-2-3"
    for shape, rows in train.items():
        for mode in ("list", "net"):
            candidates = [
                key for key in rows[0] if key.startswith(f"tile-32-32-{mode}-")
            ]
            choice = min(candidates, key=lambda key: ratio(rows, key, ref))
            print(shape, choice, "vs ptxas", round(ratio(test[shape], choice, ref), 5))


if __name__ == "__main__":
    main()
    evaluate_pipeline()
