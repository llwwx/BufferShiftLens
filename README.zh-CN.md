<div align="center">

<img src="assets/banner.zh-CN.svg" alt="BufferShiftLens · 参考区间左端的最大差值为 3" width="100%">

**对照两份 BatchNorm 缓冲统计，界定同一输入归一化后的最大输出变化。**

[English](README.md) · **简体中文** · [持续集成](https://github.com/llwwx/BufferShiftLens/actions/workflows/ci.yml)

[快速开始](#快速开始) · [集成示例](#集成示例) · [输入与输出](#输入与输出) · [命令行参考](#命令行参考) · [开发验证](#开发验证)

</div>

均值和方差都通过检查，**输出变化仍可能超限**。给定参考区间，核对模型下一层将收到的激活值。

## 一分钟上手 · 同一个激活值会发生多大变化

某通道的均值和方差从 `0/3` 变为 `1/0`。设 `epsilon: 1` 时原有两项检查均通过，但 `"output_check":{"radius":2,"max_shift":2}` 能发现最大漂移达到 3。

在仓库根目录使用 Python 3.11+，无需安装。

```bash
python buffershiftlens.py examples/activation_drift.json --json
```

[完整输入](examples/activation_drift.json) · [完整报告](examples/activation_drift.report.json) · 退出码 `1` · `details.layers[0].channels[0]`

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

令 z 为按参考统计量归一化的输入。两次输出之差是 z 的一次函数，绝对值在区间 [−radius, radius] 的端点达到最大。`peak_shift` 对两组统计量使用同一 epsilon。先求原始方差之差，再计算加上 epsilon 后的标准差。即使两个方差只差一个浮点步长，也能检出超出零上限的漂移。两个设置均须有限且非负，等于阈值算通过。这个界只针对指定区间内、施加可学习缩放和偏置前的归一化结果。

<img src="assets/demo.zh-CN.svg" alt="activation_drift.json 的终端结果及退出码 1" width="100%">

## 为什么用 BufferShiftLens

- 单通道均值偏移。
- 方差骤降。
- 层平均值掩盖了局部异常。

<img src="assets/concept.zh-CN.svg" alt="参考区间左端的最大差值为 3" width="100%">

原归一化输出为 `z`，新输出为 `2z − 1`。当 `z = −2` 时，输出分别是 −2 和 −5，绝对差超过上限 2。

## 快速开始

在仓库根目录使用 **Python 3.11 或更高版本** 即可运行，只需标准库。

```bash
python buffershiftlens.py examples/clean.json
python -m pip install .
buffershiftlens examples/clean.json --json
```

下一条命令预期返回退出码 1。查看报告即可定位触发复核的原因。

```bash
buffershiftlens examples/flagged.json
```

## 工作原理

逐一比较匹配的通道。两侧方差都加上 `epsilon`，均值变化的绝对值除以修正后的参考标准差，方差比取修正后较大值除以较小值。各层按超限通道数降序排列。

## 集成示例

### 只改一处，验证判定边界

在内存中修改通过检查的样例，观察判定如何改变。原文件保持不变。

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

预期摘要

```json
{
  "channels": 2,
  "flagged_channels": 1,
  "missing_layers": 0,
  "unexpected_layers": 0
}
```

### 持续集成检查

安装后可在流水线中运行通过样例并保存 JSON 报告。将输入路径换成自己的文件即可执行相同检查。

```bash
buffershiftlens examples/clean.json --json > report.json
```

## 输入与输出

`reference` 和 `current` 按层名提供数值数组 `mean` 与非负数组 `var`。参考快照至少包含一层。每个共有层的四个数组必须非空且等长。设置 `mean_limit ≥ 0` 和 `ratio_limit ≥ 1`。`epsilon` 必须为正，默认 `1e-5`。

下表列出 [clean.json](examples/clean.json) 和 [flagged.json](examples/flagged.json) 的字段。括号内为集合大小，横线表示该样例未提供此字段。

| 输入字段 | clean | flagged |
| --- | --- | --- |
| `reference` | 对象 (1) | 对象 (1) |
| `current` | 对象 (1) | 对象 (1) |
| `mean_limit` | `1` | `1` |
| `ratio_limit` | `2` | `2` |

报告包含版本 `schema_version`、布尔判定 `ok`、摘要 `summary` 和明细 `details`。以下为两份样例的实测摘要。

| 摘要字段 | clean | flagged |
| --- | --- | --- |
| `channels` | `2` | `2` |
| `flagged_channels` | `0` | `2` |
| `missing_layers` | `0` | `0` |
| `unexpected_layers` | `0` | `0` |

[clean.report.json](examples/clean.report.json) · [flagged.report.json](examples/flagged.report.json)

## 命令行参考

```text
buffershiftlens [-h] [--version] [--json] input
```

使用 `--json` 输出结构化报告，`--version` 查看版本，`-h` 显示帮助。

| 退出码 | 含义 |
| ---: | --- |
| 0 | 输入通过了所配置的检查。 |
| 1 | 输入有效，检查结果需要复核。请查看 `details`。 |
| 2 | 命令或输入有误。请查看标准错误流后再试。 |

## 适用范围与限制

即使共有通道全部通过，缺失层或新增层仍会列入报告并导致检查失败。向量长度不一致属于输入错误。结果描述快照间的漂移，不进行假设检验。

## 相关接口

用 [PyTorch 工具](https://docs.pytorch.org/docs/stable/optim.html) 重新估计 BatchNorm 统计量会改变运行缓冲区。导出对应层的快照后，可在这里比较差异，模型状态保持不变。

## 开发验证

<img src="assets/badges.zh-CN.svg" alt="Python 3.11+，零运行依赖，版本 0.1.0，Ruff 0.17.8，0BSD" height="22">

仓库的[工作流](.github/workflows/ci.yml)覆盖 Linux、Windows、macOS 和 Python 3.11、3.12。可在干净的环境中从仓库根目录用 Bash 复核。

```bash
python -m pip install build "ruff==0.17.8"
ruff check .
ruff format --check .
python -m build
python -m pip install dist/*.whl
python -m unittest discover -s tests -v
python tools/check_release.py
```

[测试](tests/) · [贡献指南](CONTRIBUTING.md) · [更新记录](CHANGELOG.md)

## 许可证

[Zero-Clause BSD (0BSD)](LICENSE)
