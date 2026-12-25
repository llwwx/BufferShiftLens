# BufferShiftLens

**Locate channel-level changes in exported BatchNorm statistics.**

![Actual fixture results](assets/demo.svg)

[中文说明](README.zh-CN.md) · [Input examples](examples/) · [Tests](tests/) · [License](LICENSE)

## Why

Quantify standardized running-mean shift and symmetric variance ratio per channel using baseline statistics and an explicit epsilon. Rank problematic layers by affected channels.

## Quick start

Python 3.11+, no runtime dependencies, GPU, API keys, or network calls.

```bash
python -m pip install .
buffershiftlens examples/clean.json
buffershiftlens examples/flagged.json --json
```

Or run without installing: `python buffershiftlens.py examples/clean.json`.

## Input contract

reference and current map layer to {mean:[number],var:[nonnegative number]}; epsilon>0, mean_limit>=0, ratio_limit>=1. Both layer inventories and lengths must match. See [clean](examples/clean.json) and [flagged](examples/flagged.json).
The analysis API returns a JSON-serializable report with `schema_version`, `ok`, `summary`, and `details`.

```python
import json
from pathlib import Path
from buffershiftlens import analyze

path = Path("examples/clean.json")
result = analyze(json.loads(path.read_text(encoding="utf-8")), path.parent)
print(result["summary"])
```

## Real outputs (synthetic inputs)

### Clean fixture

```text
channels: 2
flagged_channels: 0
missing_layers: 0
unexpected_layers: 0
exit: 0
```
### Flagged fixture

```text
channels: 2
flagged_channels: 2
missing_layers: 0
unexpected_layers: 0
exit: 1
```


Exit codes: **0** means policy passed, **1** means valid input flagged a policy failure, **2** means invalid input.
Use `--json` for automation; reports are also committed in `examples/`.

## Limits

 Descriptive drift, not a hypothesis test. Export calibrated buffers at corresponding layers; this tool never changes model state.

## Development

```bash
python -m unittest discover -s tests -v
python -m pip install build
python -m build
```

The workflow tests Linux, Windows, and macOS after installing a built wheel. See [CONTRIBUTING](CONTRIBUTING.md).
No remote services or physical devices are required. Licensed 0BSD.

## Related API

[PyTorch BatchNorm utilities](https://docs.pytorch.org/docs/stable/optim.html). Re-estimation changes running buffers; this package compares snapshots without changing them.
