"""Local-first project analysis and CLI."""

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
            z = abs(n - m) / math.sqrt(v + eps)
            ratio = max((v + eps) / (w + eps), (w + eps) / (v + eps))
            passed = z <= ml and ratio <= rl
            detail.append({"channel": i, "mean_z": z, "variance_ratio": ratio, "pass": passed})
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
    except (ValueError, KeyError, TypeError, OverflowError, OSError) as exc:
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
