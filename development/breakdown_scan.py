import argparse
import sys

import numpy as np
import pandas as pd

from mj_etc import ETC


DISPLAY_COLUMN_MAP = {
    "mag": "source_mag_ab",
    "target_snr": "target_snr_dimless",
    "status": "solve_status",
    "nearest_time_s": "nearest_time_s",
    "nearest_snr": "nearest_snr_dimless",
    "solve_time_s": "solve_time_s",
    "roundtrip_snr": "roundtrip_snr_dimless",
    "roundtrip_abs_error": "roundtrip_snr_abs_error_dimless",
    "classification": "result_classification",
    "is_breakdown": "is_breakdown_flag",
}


def display_result_table(result):
    """
    Return a copy of result with explicit, unit-aware column labels.
    """
    return result.rename(columns=DISPLAY_COLUMN_MAP)


def run_case(etc, mag, target_snr, tol=1.5):
    solve_time = etc.time_for_snr(target_snr, mag=mag, verbose=False)
    solve = etc.last_time_solve or {}

    row = {
        "mag": mag,
        "target_snr": target_snr,
        "status": solve.get("status", "unknown"),
        "nearest_time_s": solve.get("nearest_time_s"),
        "nearest_snr": solve.get("nearest_snr"),
        "solve_time_s": None,
        "roundtrip_snr": None,
        "roundtrip_abs_error": None,
        "classification": "unknown",
        "is_breakdown": False,
    }

    if solve_time is None:
        row["classification"] = "no_solution"
        row["is_breakdown"] = True
        return row

    solve_time_s = float(solve_time.value)
    row["solve_time_s"] = solve_time_s

    recovered_snr = etc.snr_for_time(solve_time, mag=mag)
    recovered_val = float(recovered_snr.value)
    abs_error = abs(recovered_val - target_snr)

    row["roundtrip_snr"] = recovered_val
    row["roundtrip_abs_error"] = abs_error

    # below_min_time_grid is expected for bright targets and indicates boundary-limited cases.
    status = row["status"]
    if status == "below_min_time_grid":
        row["classification"] = "boundary_limited_bright"
    elif status == "solved_interpolated":
        row["classification"] = "solved"
    else:
        row["classification"] = "solver_warning"

    if status in {"non_finite_snr", "nearest_non_monotonic"}:
        row["is_breakdown"] = True
    elif status != "below_min_time_grid" and abs_error > tol:
        row["is_breakdown"] = True

    return row


def run_breakdown_scan(
    detector="MOA",
    bandpass="moaR",
    telescope="1.8m",
    moon_phase="dark",
    magnitudes=None,
    snr_targets=None,
):
    if magnitudes is None:
        magnitudes = [8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28]
    if snr_targets is None:
        snr_targets = [5, 20, 50, 100, 200]

    etc = ETC(bandpass, detector, telescope, moon_phase=moon_phase)

    rows = []
    for mag in magnitudes:
        for snr in snr_targets:
            rows.append(run_case(etc, mag=mag, target_snr=snr))

    result = pd.DataFrame(rows)
    return result.sort_values(["mag", "target_snr"]).reset_index(drop=True)


def print_summary(result):
    counts = result["status"].value_counts(dropna=False)
    print("\nStatus counts:")
    print(counts.to_string())

    total = len(result)
    n_break = int(result["is_breakdown"].sum())
    print("\nBreakdowns: {} / {}".format(n_break, total))

    if n_break:
        print("\nBreakdown rows:")
        cols = [
            "mag",
            "target_snr",
            "status",
            "classification",
            "solve_time_s",
            "roundtrip_snr",
            "roundtrip_abs_error",
        ]
        print(result.loc[result["is_breakdown"], cols].to_string(index=False))


def print_run_metadata(args, n_cases):
    print("Run configuration:")
    print("  detector: {}".format(args.detector))
    print("  bandpass: {}".format(args.bandpass))
    print("  telescope: {}".format(args.telescope))
    print("  moon_phase: {}".format(args.moon_phase))
    print("  case_count: {}".format(n_cases))


def print_output_legend():
    print("\nOutput legend:")
    print("  source_mag_ab: source magnitude in AB mag")
    print("  *_time_s: exposure time in seconds")
    print("  *_snr_dimless: signal-to-noise ratio (dimensionless)")
    print("  roundtrip_snr_abs_error_dimless: |roundtrip_snr - target_snr|")
    print("  solve_status values:")
    print("    solved_interpolated: target SNR solved inside sampled time range")
    print("    below_min_time_grid: target SNR already met at minimum sampled time")
    print("    above_max_time_grid: target SNR not reached by maximum sampled time")
    print("    nearest_non_monotonic: fallback nearest-point solve due to non-monotonic trace")
    print("    non_finite_snr: non-finite SNR encountered during solve")
    print("  result_classification values:")
    print("    solved: normal solve")
    print("    boundary_limited_bright: bright-source lower-boundary case")
    print("    no_solution: no valid solve in sampled range")
    print("    solver_warning: solved with warning status")
    print("  is_breakdown_flag: True if case is considered a failure for regression gating")


def parse_args():
    parser = argparse.ArgumentParser(description="Run ETC breakdown scan and emit CI-friendly output.")
    parser.add_argument("--detector", default="MOA", help="Detector name")
    parser.add_argument("--bandpass", default="moaR", help="Bandpass/filter name")
    parser.add_argument("--telescope", default="1.8m", help="Telescope name")
    parser.add_argument("--moon-phase", default="dark", choices=["bright", "grey", "dark"], help="Moon phase")
    parser.add_argument("--output-csv", default=None, help="Optional path to write full scan results as CSV")
    parser.add_argument(
        "--max-breakdown-fraction",
        type=float,
        default=None,
        help="Fail with exit code 1 if breakdown_fraction exceeds this threshold (0 to 1)",
    )
    parser.add_argument(
        "--max-breakdown-count",
        type=int,
        default=None,
        help="Fail with exit code 1 if breakdown count exceeds this threshold",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    result = run_breakdown_scan(
        detector=args.detector,
        bandpass=args.bandpass,
        telescope=args.telescope,
        moon_phase=args.moon_phase,
    )
    display_result = display_result_table(result)
    pd.set_option("display.max_rows", 200)
    pd.set_option("display.width", 140)

    print_run_metadata(args, len(result))
    print_output_legend()
    print("\nPer-case results:")
    print(display_result.to_string(index=False))
    print_summary(result)

    if args.output_csv:
        display_result.to_csv(args.output_csv, index=False)
        print("\nWrote scan CSV: {}".format(args.output_csv))

    n_break = int(result["is_breakdown"].sum())
    total = int(len(result))
    frac_break = 0.0 if total == 0 else (n_break / total)

    fail_fraction = (
        args.max_breakdown_fraction is not None
        and frac_break > args.max_breakdown_fraction
    )
    fail_count = (
        args.max_breakdown_count is not None
        and n_break > args.max_breakdown_count
    )

    if fail_fraction or fail_count:
        print(
            "\nCI FAIL: breakdown_count={} breakdown_fraction={:.4f}".format(
                n_break, frac_break
            )
        )
        sys.exit(1)

    print(
        "\nCI PASS: breakdown_count={} breakdown_fraction={:.4f}".format(
            n_break, frac_break
        )
    )


if __name__ == "__main__":
    main()
