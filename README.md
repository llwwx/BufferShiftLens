<div align="center">

<img src="assets/banner.svg" alt="BufferShiftLens · The largest gap is 3 at the left edge of the reference interval" width="100%">

**Compare BatchNorm buffers and bound how far the same activation can move after normalization.**

**English** · [简体中文](README.zh-CN.md) · [Actions](https://github.com/llwwx/BufferShiftLens/actions/workflows/ci.yml)

[Quick start](#quick-start) · [Integration](#integration) · [Input and output](#input-and-output) · [CLI reference](#cli-reference) · [Development](#development)

</div>

Stored means and variances can pass both checks while the **output changes too much**. Use a reference interval to test the activations your next model stage will receive.

## One minute · What happens to the same activation?

A channel moves from mean/variance `0/3` to `1/0`. With `epsilon: 1` both existing limits pass, but `"output_check":{"radius":2,"max_shift":2}` catches a peak drift of 3.

Run from the checkout with Python 3.11+. No install needed.

```bash
python buffershiftlens.py examples/activation_drift.json --json
```

[Input](examples/activation_drift.json) · [Full report](examples/activation_drift.report.json) · Exit `1` · `details.layers[0].channels[0]`

```json
{
  "channel": 0,
  "mean_z": 0.5,
  "variance_ratio": 4.0,
  "pass": false,
  "peak_shift": 3.0,
  "output_pass": false
}
```

For a reference-normalized input z, the difference is affine in z. The largest absolute change on [−radius, radius] occurs at an endpoint. `peak_shift` uses the same epsilon on both sides. It takes the variance difference before adding epsilon so even adjacent variances can trigger a zero shift limit. Both settings must be finite and nonnegative. Equality passes. This bound covers the normalization step before learned scale and bias, within the chosen interval.

<img src="assets/demo.svg" alt="activation_drift.json · BufferShiftLens terminal output and exit 1" width="100%">

## Why BufferShiftLens?

- One channel shifts its mean.
- A variance collapses.
- A layer average hides an outlier.

<img src="assets/concept.svg" alt="The largest gap is 3 at the left edge of the reference interval" width="100%">

Here the old normalized output is `z` and the new one is `2z − 1`. At `z = −2` the outputs are −2 and −5. Their absolute gap exceeds the allowed 2.

## Quick start

Run the script directly from the checkout with **Python 3.11+**. The runtime uses only the standard library.

```bash
python buffershiftlens.py examples/clean.json
python -m pip install .
buffershiftlens examples/clean.json --json
```

The next command intentionally exits with code 1. Inspect the report to see why the example needs review.

```bash
buffershiftlens examples/flagged.json
```

## How it works

For each matched channel, add `epsilon` to both variances. Divide the absolute mean change by the adjusted reference standard deviation. Compare the larger adjusted variance to the smaller one, then rank layers by the number of flagged channels.

## Integration

### A single change that triggers review

Modify the passing example in memory. The original file stays intact.

```python
import json
from pathlib import Path
from buffershiftlens import analyze

path = Path("examples/clean.json")
payload = json.loads(path.read_text(encoding="utf-8"))
assert analyze(payload, path.parent)["ok"]
payload["current"]["bn"]["var"][1] = 20
report = analyze(payload, path.parent)
assert not report["ok"]
print(report["summary"])
```

Expected summary

```json
{
  "channels": 2,
  "flagged_channels": 1,
  "missing_layers": 0,
  "unexpected_layers": 0
}
```

### CI check

After installation, use a passing fixture for the job and save the JSON for inspection. Replace the path with your input to enforce the same check.

```bash
buffershiftlens examples/clean.json --json > report.json
```

## Input and output

`reference` and `current` map layer names to numeric `mean` and nonnegative `var` arrays. The reference must contain a layer. For each shared layer all four vectors must have the same positive length. Set `mean_limit ≥ 0` and `ratio_limit ≥ 1`. A positive `epsilon` defaults to `1e-5`.

The table describes [clean.json](examples/clean.json) and [flagged.json](examples/flagged.json). Counts in parentheses give collection sizes. A dash marks an omitted field.

| Input field | clean | flagged |
| --- | --- | --- |
| `reference` | object (1) | object (1) |
| `current` | object (1) | object (1) |
| `mean_limit` | `1` | `1` |
| `ratio_limit` | `2` | `2` |

The report contains `schema_version`, a boolean `ok`, measures in `summary` and supporting evidence in `details`.

| Summary field | clean | flagged |
| --- | --- | --- |
| `channels` | `2` | `2` |
| `flagged_channels` | `0` | `2` |
| `missing_layers` | `0` | `0` |
| `unexpected_layers` | `0` | `0` |

[clean.report.json](examples/clean.report.json) · [flagged.report.json](examples/flagged.report.json)

## CLI reference

```text
buffershiftlens [-h] [--version] [--json] input
```

Use `--json` for structured output, `--version` for the installed version and `-h` for help.

| Exit | Meaning |
| ---: | --- |
| 0 | The input passed the configured check. |
| 1 | A valid input needs review. Inspect `details`. |
| 2 | Usage or input error. Read stderr before retrying. |

## Scope and limits

Missing and unexpected layers appear in the report and fail the check even if every shared channel passes. Mismatched vector lengths are invalid input. The comparison describes drift and performs no hypothesis test.

## Related API

Re-estimating BatchNorm statistics with [PyTorch utilities](https://docs.pytorch.org/docs/stable/optim.html) changes running buffers. Export snapshots at corresponding layers to compare them here without changing the model.

## Development

<img src="assets/badges.svg" alt="Python 3.11+, no dependencies, v0.1.0, Ruff 0.17.8, 0BSD" height="22">

The [workflow](.github/workflows/ci.yml) checks Python 3.11 and 3.12 on Linux, Windows and macOS. In a fresh environment, run these commands from the repository root in Bash.

```bash
python -m pip install build "ruff==0.17.8"
ruff check .
ruff format --check .
python -m build
python -m pip install dist/*.whl
python -m unittest discover -s tests -v
python tools/check_release.py
```

[Tests](tests/) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)

## License

[Zero-Clause BSD (0BSD)](LICENSE)
