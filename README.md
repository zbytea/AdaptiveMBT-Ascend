# AdaptiveMBT-Ascend

在现有的 `vllm serve` 命令中增加 `--mbt-policy`。支持 P-PAS、P-PAS+ 和原生调度。目标环境为 vLLM 0.30.0 与 vLLM-Ascend 0.30.0，首轮建议使用已跑通的 PD 混部文本服务。

## 安装

在运行 `vllm` 的同一个 Python 环境中安装。公开仓库可直接克隆，默认分支为 `ppas`。

```bash
git clone -b ppas https://github.com/zbytea/AdaptiveMBT-Ascend.git
cd AdaptiveMBT-Ascend
python -m pip install -e .
vllm serve --help=all | grep -A 2 -- '--mbt-policy'
```

安装只注册 Python 插件，沿用现有 vLLM、torch、torch-npu 和 CANN，无需修改上游源码或重新编译。当前插件未声明运行时依赖，正常安装无需 `--no-deps`。pip 默认使用隔离环境安装构建依赖，`--no-deps` 也不会禁止这一步。

离线服务器如果已有 `setuptools>=64` 和 `wheel`，可以直接使用本机构建工具并禁止访问包索引。

```bash
python -m pip install -e . --no-build-isolation --no-index
```

更新时执行 `git switch ppas && git pull --ff-only`，再重启服务。修改过入口点或打包配置后需重新安装。多机部署要让每个运行 vLLM 的节点都可导入本包。

## 启动

给原来可以正常启动的命令追加 `--mbt-policy ppas` 即可。以下示例假设变量 `MODEL` 已指向可用模型，其他部署参数沿用本机设置。

```bash
# 原生基线，省略 --mbt-policy 效果相同
vllm serve "$MODEL" -tp 4 --max-num-batched-tokens 8192 --mbt-policy none

# P-PAS，默认常规预算 8192，高压预算 2048
vllm serve "$MODEL" -tp 4 --max-num-batched-tokens 8192 --mbt-policy ppas

# P-PAS+，额外检测单条超长 prefill
vllm serve "$MODEL" -tp 4 --max-num-batched-tokens 8192 \
    --mbt-policy ppas+ --mbt-cap 2048 --mbt-large-threshold 32768
```

| 参数 | 默认值 | 行为 |
|---|---|---|
| `--mbt-policy` | `none` | `none` 保留原生调度器，`ppas` 使用计数条件，`ppas+` 额外检查剩余 prompt 长度 |
| `--mbt-cap` | `min(2048, B_max // 2)` | 高压力下整轮共享的 token 上限，须大于 0 且小于常规调度预算 |
| `--mbt-large-threshold` | `32768` | P-PAS+ 单条运行中 prefill 的剩余 token 阈值 |

常规预算 B_max 优先取 `--max-num-scheduled-tokens`，未指定时继承 `--max-num-batched-tokens`。默认小预算是本插件选取的实验起点，未在 910B4 上标定。复现时显式固定大、小预算。例如论文 Qwen3.8-27B 的 GPU 配置为 `--max-num-batched-tokens 2048 --mbt-policy ppas+ --mbt-cap 768 --mbt-large-threshold 32768`，同时不要另设更低的 MST。

## 确认策略生效

启用后在 EngineCore 的 INFO 日志中查找这两类消息。以下为示例，实际调度量可能小于预算。

```text
AdaptiveMBT active policy=ppas scheduler=PPASAsyncScheduler max=8192 cap=2048 large_threshold=off mamba_align=True
AdaptiveMBT first pressure step policy=ppas budget=2048 scheduled=2048
```

第一条表示调度器实例已加载，第二条只在首次触发高压条件时打印。单请求通常只出现第一条。设置 `VLLM_LOGGING_LEVEL=DEBUG` 可看预算切换。关闭策略时没有上述消息。vLLM 可能额外提示自定义调度器接口尚未稳定。

- CLI 报参数无法识别时，核对 `which vllm`、`python -m pip show adaptive-mbt-ascend`。如设置过 `VLLM_PLUGINS` 白名单，在已有列表追加 `adaptive_mbt`，保留原来的 Ascend 插件。未设置时无需配置。
- 启用策略需要 Chunked Prefill。与手动指定的 `--scheduler-cls`、Ascend 专用调度器、Balance Scheduling 或 Short Request First 冲突时会报错。禁用策略时不做这些检查。
- 恢复基线时去掉该参数或指定 `--mbt-policy none` 并重启。完全卸载可用 `python -m pip uninstall adaptive-mbt-ascend`。

## 调度实现

依据 [论文 v2](https://arxiv.org/abs/2608.15171) 和 [作者的 vLLM 0.27.1 实现](https://github.com/TimoSaemann/ppas-vllm)，每轮用 `num_computed_tokens < num_prompt_tokens` 识别未完成的 prompt。

- **P-PAS** 在 running、waiting 和 skipped_waiting 合计至少有两条 prefill 且 running 至少有一条 decode 时切到小预算。
- **P-PAS+** 还会在只有一条 running prefill、至少两条 running decode，且剩余 prompt 达到阈值时切到小预算。
- **其他情况** 使用常规预算。预算由 prefill 和 decode 共享。原始队列顺序、KV 分配、暂停和 DP 节流由 vLLM 处理。

[插件入口](src/adaptive_mbt/plugin.py)通过 `vllm.general_plugins` 注册。v0.30.0 的插件入口没有 parser 参数，因此在进程内包装 EngineArgs 的参数注册、解析和配置创建方法。未启用时不替换调度器。启用时等平台完成配置后选择同步或异步子类，策略随 SchedulerConfig 传入 EngineCore，不写入昇腾的 additional_config。

[调度器](src/adaptive_mbt/scheduler.py) 在一次父类 schedule 调用期间临时调整该实例的 max_num_scheduled_tokens，退出时用 finally 恢复。模型输入容量和配置对象中的 MBT、MST 保持原值。与作者直接改局部 token_budget 的实现有一处差异，v0.30.0 的 Mamba 对齐逻辑也会读取临时上限。GDN 模型应检查实际分块、前缀命中与长 prompt 推进情况。过小的 cap 可能使某些请求推迟，尤其在并发解码、多模态或投机解码下。

## 测试与范围

```bash
python -m unittest discover -s tests -v
```

策略与接口测试可在 CPU 上运行。安装了 vLLM 时会额外运行真实 serve 帮助页的插件发现测试。当前没有 910B4 整机实测，也没有验证 MTP、多模态、PD 分离和多机组合。建议用同一批到达轨迹比较原生、P-PAS、P-PAS+，记录 E2E、TTFT、TPOT、P99 ITL 和失败请求数。
