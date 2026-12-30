"""Locate channel-level changes in exported BatchNorm statistics."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

__version__ = "0.1.0"


def num(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("expected finite number")
    return float(value)


def integer(value, lo, hi):
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise ValueError(f"expected integer between {lo} and {hi}")
    return value


def rows(data, key):
    value = data[key]
    if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
        raise ValueError(f"{key} must be a list of objects")
    return value


def report(ok, summary, details):
    return {"schema_version": 1, "ok": bool(ok), "summary": summary, "details": details}


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


PROJECT = "BufferShiftLens"
TAGLINE = "Locate channel-level changes in exported BatchNorm statistics."


def _output_policy(data):
    if "output_check" not in data:
        return None
    policy = data["output_check"]
    if not isinstance(policy, dict) or policy.keys() != {"radius", "max_shift"}:
        raise ValueError("output_check requires radius and max_shift")
    radius, limit = num(policy["radius"]), num(policy["max_shift"])
    if radius < 0 or limit < 0:
        raise ValueError("output_check limits must be nonnegative")
    return radius, limit


def _scaled_difference(left, right, std):
    delta = abs(left - right)
    if math.isfinite(delta):
        return delta / std
    # Opposite signs can overflow on subtraction even when the z-score is finite.
    return abs(left) / std + abs(right) / std


def _peak_shift(left, right, variance_delta, before, after, radius):
    """For |z| <= radius the drift is affine in reference-normalized z."""
    std = math.sqrt(after)
    offset = _scaled_difference(left, right, std)
    # Rationalize sqrt(before)/std - 1. Common epsilon cancels in the
    # numerator, and dividing in stages avoids overflowing the denominator.
    slope = abs(variance_delta) / (math.sqrt(before) + std) / std
    return num(offset + radius * slope)


def analyze(data, base_dir):
    ref = data["reference"]
    cur = data["current"]
    eps = num(data.get("epsilon", 1e-5))
    ml = num(data["mean_limit"])
    rl = num(data["ratio_limit"])
    if (
        not isinstance(ref, dict)
        or not isinstance(cur, dict)
        or not ref
        or eps <= 0
        or ml < 0
        or rl < 1
    ):
        raise ValueError("invalid policy")
    policy = _output_policy(data)
    missing = sorted(ref.keys() - cur.keys())
    extra = sorted(cur.keys() - ref.keys())
    out = []
    bad = 0
    channels = 0
    for name in sorted(ref.keys() & cur.keys()):
        a = ref[name]
        b = cur[name]
        vectors = [x[f] for x in (a, b) for f in ("mean", "var")]
        if (
            any(not isinstance(v, list) for v in vectors)
            or not vectors[0]
            or len({len(v) for v in vectors}) != 1
        ):
            raise ValueError("invalid channel vectors")
        detail = []
        for i, (m, v, n, w) in enumerate(zip(*vectors, strict=True)):
            m, v, n, w = map(num, (m, v, n, w))
            if min(v, w) < 0:
                raise ValueError("negative variance")
            before, after = num(v + eps), num(w + eps)
            z = num(_scaled_difference(m, n, math.sqrt(before)))
            ratio = num(max(before / after, after / before))
            passed = z <= ml and ratio <= rl
            channel = {"channel": i, "mean_z": z, "variance_ratio": ratio, "pass": passed}
            if policy:
                radius, limit = policy
                peak = _peak_shift(m, n, v - w, before, after, radius)
                channel.update(peak_shift=peak, output_pass=peak <= limit)
                channel["pass"] = passed and peak <= limit
            detail.append(channel)
        count = sum(not x["pass"] for x in detail)
        bad += count
        channels += len(detail)
        out.append({"layer": name, "flagged_channels": count, "channels": detail})
    out.sort(key=lambda x: (-x["flagged_channels"], x["layer"]))
    return report(
        not (bad or missing or extra),
        {
            "channels": channels,
            "flagged_channels": bad,
            "missing_layers": len(missing),
            "unexpected_layers": len(extra),
        },
        {"layers": out, "missing": missing, "unexpected": extra},
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=TAGLINE)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("input", type=Path, help="UTF-8 JSON input")
    parser.add_argument("--json", action="store_true", help="machine-readable JSON")
    ns = parser.parse_args(argv)
    try:
        data = json.loads(
            ns.input.read_text(encoding="utf-8"),
            object_pairs_hook=_object,
            parse_constant=_constant,
        )
        if not isinstance(data, dict):
            raise ValueError("input must be JSON object")
        result = analyze(data, ns.input.parent)
        rendered = json.dumps(result, ensure_ascii=True, allow_nan=False, indent=2)
    except (ValueError, KeyError, TypeError, OverflowError, OSError, RecursionError) as exc:
        print(f"input error: {exc}", file=sys.stderr)
        return 2
    if ns.json:
        print(rendered)
    else:
        print(f"{PROJECT}  |  {'PASS' if result['ok'] else 'REVIEW'}")
        for key, val in result["summary"].items():
            print(f"  {key:<26} {val}")
        print("  use --json for diagnostic details")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
