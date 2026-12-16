"""Compare S1-S3 against V0, with an optional integration run on back_v1."""
import argparse
import csv
import hashlib
import json
import statistics
import struct
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIZES = {"small": (1280, 720), "medium": (1920, 1080), "large": (3840, 2160)}
SITES = ["site1_outdoor", "site2_indoor", "site3_building_outdoor",
         "site4_challenging_glass", "synthetic"]
METRICS = ["stage1_ms", "stage2_ms", "stage3_ms", "front_wall_ms", "front_min_ms",
           "kernel_ms", "h2d_ms", "d2h_ms", "e2e_ms", "e2e_min_ms"]


def features(path):
    data = path.read_bytes()
    magic, n, width, height = struct.unpack_from("<4siii", data)
    if magic != b"FEAT" or n < 0 or len(data) != 16 + n * 60:
        raise ValueError(f"Malformed feature dump {path}")
    records = {}
    for i in range(n):
        x, y, lx, ly, score, angle, level = struct.unpack_from("<6fi", data, 16 + 28 * i)
        start = 16 + n * 28 + 32 * i
        records[level, x, y] = (lx, ly, score, angle, data[start:start + 32])
    if len(records) != n:
        raise ValueError("Duplicate keypoint at the same level and coordinates")
    return records


def run_pair(exe, folder, version, back, runs, tmp):
    image = tmp / "panorama.jpg"
    prefix = tmp / "points"
    command = [str(exe), str(folder / "left.jpg"), str(folder / "right.jpg"), str(image),
               "--front", str(version), "--version", str(back), "--runs", str(runs),
               "--dump-features", str(prefix)]
    result = subprocess.run(command, check=True, stdout=subprocess.PIPE)
    line = next(line for line in result.stdout.splitlines() if line.startswith(b"RESULT_JSON:"))
    info = json.loads(line.split(b":", 1)[1])
    if info["front_version"] != version or info["back_version"] != back or info["runs"] != runs:
        raise ValueError("Unexpected benchmark configuration")
    info["jpeg_sha256"] = hashlib.sha256(image.read_bytes()).hexdigest()
    return info, [features(tmp / f"points_{side}.feat") for side in "AB"]


def compare(ref, trial):
    baseline, expected = ref
    info, actual = trial
    matched = desc_same = metadata_same = 0
    for a, b in zip(expected, actual):
        for key in a.keys() & b.keys():
            matched += 1
            desc_same += a[key][-1] == b[key][-1]
            metadata_same += a[key][:-1] == b[key][:-1]
    total = sum(map(len, expected))
    count = sum(map(len, actual))
    same_result = all(info[k] == baseline[k] for k in
                      ("success", "good_matches", "inliers", "H", "out_width", "out_height"))
    return dict(reference_points=total, test_points=count, matched_points=matched,
                identical_descriptors=desc_same, identical_metadata=metadata_same,
                same_geometry=same_result, same_jpeg=info["jpeg_sha256"] == baseline["jpeg_sha256"])


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=ROOT / "build/stitch")
    parser.add_argument("--dataset", type=Path, default=ROOT / "Group12_Dataset/dataset")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--integrated", action="store_true",
                        help="Use back_v1 for front V1..V3, keeping the reference entirely on CPU")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--sites", nargs="+", choices=SITES, default=SITES)
    args = parser.parse_args()
    if args.runs < 5:
        parser.error("Choose at least 5 timed runs")
    rows = []
    if args.output is None:
        args.output = ROOT / "profiling" / ("integrated" if args.integrated else "front")
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        for size, shape in SIZES.items():
            for site in args.sites:
                directory = args.dataset / ("synthetic" if site == "synthetic" else f"prepared/{site}") / size
                for version in range(4):
                    back = 1 if args.integrated and version > 0 else 0
                    trial = run_pair(args.exe.resolve(), directory, version, back, args.runs, Path(temp))
                    info = trial[0]
                    if any((info["width_"+s], info["height_"+s]) != shape for s in "ab"):
                        raise ValueError(f"Wrong image size in {directory}")
                    if version == 0:
                        ref = trial
                    check = compare(ref, trial)
                    row = dict(site=site, size=size, **info, **check)
                    rows.append(row)
                    print(size, site, f"V{version}", f"{info['front_wall_ms']:.3f} ms",
                          f"{check['identical_descriptors']}/{check['reference_points']} descriptors",
                          f"geometry={check['same_geometry']} JPEG={check['same_jpeg']}", flush=True)
                write_csv(args.output / "pairs.csv", rows)
    summary = []
    for size in SIZES:
        # Use the same three standard scenes at each size. Hard and synthetic
        # cases remain available in pairs.csv for verification.
        for version in range(4):
            subset = [row for row in rows if row["size"] == size and row["site"] in SITES[:3]
                      and row["front_version"] == version]
            if not subset:
                continue
            mean = {k: statistics.mean(row[k] for row in subset) for k in METRICS}
            if version == 0:
                first = mean
                previous = mean
            speed = {}
            for col in ("front_wall_ms", "e2e_ms"):
                speed[col + "_vs_v0"] = round(first[col] / mean[col], 4)
                speed[col + "_vs_prev"] = round(previous[col] / mean[col], 4)
            summary.append(dict(size=size, front=version, back=subset[0]["back_version"], sites=len(subset),
                                **{k: round(v, 4) for k, v in mean.items()}, **speed))
            previous = mean
    if summary:
        write_csv(args.output / "summary.csv", summary)
    if any(row["matched_points"] != row["reference_points"] or
           row["test_points"] != row["reference_points"] or
           row["identical_descriptors"] != row["reference_points"] or
           not row["same_geometry"] or not row["same_jpeg"] for row in rows):
        raise SystemExit("Differences from V0 detected. Inspect pairs.csv.")


if __name__ == "__main__":
    main()
