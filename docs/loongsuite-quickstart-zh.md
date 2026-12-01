# LoongSuite Python 接入指南

[返回 README](../README-zh.md) | [English](loongsuite-quickstart.md)

## 快速开始

本示例使用 **[AgentScope](https://github.com/agentscope-ai/agentscope)**。安装对应埋点后，其他技术栈也适用同样的 exporter 与 `loongsuite-instrument` 使用方式。

### 准备一个 Demo（AgentScope ReAct 示例）

将下方 AgentScope 1.x 示例保存为 `demo.py`。[上游 ReAct 示例](https://github.com/agentscope-ai/agentscope/tree/v1.0.11/examples/agent/react_agent)使用同一套 API。

**步骤 1 — 安装 AgentScope**

  ```bash
  pip install 'agentscope>=1,<2'
  ```

**步骤 2 - 配置 DashScope**

  ```bash
  export DASHSCOPE_API_KEY={your_api_key}
  ```

  将 `{your_api_key}` 替换为在 [DashScope 控制台](https://bailian.console.aliyun.com/#/api-key) 获取的有效密钥。

  若需接入非 DashScope 的模型 API，请参考 AgentScope 文档：[Model tutorial](https://doc.agentscope.io/tutorial/task_model.html)。

**步骤 3 - 创建 ReAct Agent**

  ```python
  # -*- coding: utf-8 -*-
  """The main entry point of the ReAct agent example."""
  import asyncio
  import os

  from agentscope.agent import ReActAgent, UserAgent
  from agentscope.formatter import DashScopeChatFormatter
  from agentscope.memory import InMemoryMemory
  from agentscope.model import DashScopeChatModel
  from agentscope.tool import (
      Toolkit,
      execute_shell_command,
      execute_python_code,
      view_text_file,
  )


  async def main() -> None:
      """The main entry point for the ReAct agent example."""
      toolkit = Toolkit()

      toolkit.register_tool_function(execute_shell_command)
      toolkit.register_tool_function(execute_python_code)
      toolkit.register_tool_function(view_text_file)

      agent = ReActAgent(
          name="Friday",
          sys_prompt="You are a helpful assistant named Friday.",
          model=DashScopeChatModel(
              api_key=os.environ.get("DASHSCOPE_API_KEY"),
              model_name="qwen-max",
              enable_thinking=False,
              stream=True,
          ),
          formatter=DashScopeChatFormatter(),
          toolkit=toolkit,
          memory=InMemoryMemory(),
      )

      user = UserAgent("User")

      msg = None
      while True:
          msg = await user(msg)
          if msg.get_text_content() == "exit":
              break
          msg = await agent(msg)


  asyncio.run(main())
  ```

### 安装并运行 loongsuite

<a id="install-and-run-loongsuite"></a>

推荐集成方式：先安装 **`loongsuite-distro`** 及所需埋点（通过 **`loongsuite-bootstrap`** 或手动 `pip`），再使用 **`loongsuite-instrument`** 进行**自动埋点**。

**步骤 1 — 安装 distro**

  ```bash
  pip install loongsuite-distro
  ```

  可选：`pip install loongsuite-distro[otlp]` 以安装 OTLP 扩展（见 [loongsuite-distro README](../loongsuite-distro/README.md)）。

**步骤 2 — 安装 instrumentations**

  使用 **`loongsuite-bootstrap`**（随 `loongsuite-distro` 提供）可从 [GitHub Release](https://github.com/alibaba/loongsuite-python/releases) tarball 安装 LoongSuite wheel，并从 PyPI 安装兼容版本的 `opentelemetry-instrumentation-*`。Bootstrap 采用**两阶段**安装：先安装 Release 中的 LoongSuite 制品，再安装固定版本 OpenTelemetry instrumentation（见 [docs/loongsuite-release.md](loongsuite-release.md)）。

  以下方式三选一：

  <a id="install-step-2-options"></a>

- **选项 A — 安装全部**（来自某个 release）：

  ```bash
  loongsuite-bootstrap -a install --latest
  # 指定版本：loongsuite-bootstrap -a install --version X.Y.Z
  ```

- **选项 B — 自动探测**（精简环境）：仅安装当前环境已有依赖对应的埋点：

  ```bash
  loongsuite-bootstrap -a install --latest --auto-detect
  ```

- **选项 C — 手动 `pip`**：按 [支持的框架与组件](../README-zh.md#supported-frameworks-and-components) 中的包名从 PyPI 自行安装。

  ```bash
  pip install loongsuite-instrumentation-agentscope
  ```

  > **说明：**若你需要 [`instrumentation-genai/`](../instrumentation-genai) 下的包，请优先采用 **选项 A 或 B**，并搭配 **`loongsuite-distro`** / **`loongsuite-bootstrap`**。仅手动 `pip` 安装时，若同时引入或以不同版本固定 [**loongsuite-otel-util-genai**](https://pypi.org/project/loongsuite-otel-util-genai/) 与社区版 **opentelemetry-util-genai**，可能触发**依赖解析冲突**。

**步骤 3 — 在 `loongsuite-instrument` 下运行**

  先通过环境变量和/或 `loongsuite-instrument` 参数配置**遥测导出目标**（见下文[配置遥测导出](#configure-telemetry-export)），然后启动应用：

  ```bash
  loongsuite-instrument \
    --traces_exporter console \
    --metrics_exporter console \
    --logs_exporter none \
    --service_name demo \
    python demo.py
  ```

  若需**代码方式**埋点、**源码安装**或 **site-bootstrap**（`loongsuite-site-bootstrap`），请见[其他安装方式](#alternative-installation-methods)。

### 配置遥测导出

<a id="configure-telemetry-export"></a>

**本地调试 — console**

使用 SDK 的 console exporter，让 traces/metrics/logs 直接打印到终端，例如通过 `loongsuite-instrument`：

```bash
loongsuite-instrument \
  --traces_exporter console \
  --metrics_exporter console \
  --logs_exporter console \
  python demo.py
```

底层对应 **`ConsoleSpanExporter`**、**`ConsoleMetricExporter`**、**`ConsoleLogRecordExporter`**。

**远端 / 生产 — OTLP**

在应用启动前，需要安装 `opentelemetry-exporter-otlp`。

```bash
pip install opentelemetry-exporter-otlp
```

将 OpenTelemetry 指向支持 **OTLP**（gRPC 或 HTTP/protobuf）的后端，使用 **`OtlpSpanExporter`**、**`OtlpMetricExporter`**、**`OtlpLogExporter`**（或等价环境变量 / `loongsuite-instrument` 参数），例如：

```bash
export OTEL_SERVICE_NAME=demo
export OTEL_EXPORTER_OTLP_PROTOCOL=grpc
export OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4317

loongsuite-instrument \
  --traces_exporter otlp \
  --metrics_exporter otlp \
  python demo.py
```

另请参考 [OpenTelemetry 环境变量说明](https://opentelemetry.io/docs/specs/otel/configuration/sdk-environment-variables/)（`OTEL_EXPORTER_OTLP_*`）。

## 其他安装方式

<a id="alternative-installation-methods"></a>

如果你不使用[推荐的 `loongsuite-instrument` 集成方式](#install-and-run-loongsuite)，可选择下列一种方式。

### 代码方式埋点（Programmatic instrumentation）

适用于可修改应用代码、并希望显式控制 OpenTelemetry 初始化的场景。

**步骤 1 — 自行安装 instrumentations**

按 [支持的框架与组件](../README-zh.md#supported-frameworks-and-components) 中的名称从 PyPI 安装。

  ```bash
  pip install loongsuite-instrumentation-agentscope
  ```

  > **说明：**若你需要 [`instrumentation-genai/`](../instrumentation-genai) 下的包，请优先采用 **选项 A 或 B**，并搭配 **`loongsuite-distro`** / **`loongsuite-bootstrap`**。仅手动 `pip` 安装时，若同时引入或以不同版本固定 [**loongsuite-otel-util-genai**](https://pypi.org/project/loongsuite-otel-util-genai/) 与社区版 **opentelemetry-util-genai**，可能触发**依赖解析冲突**。

**步骤 2 — 在任何遥测产生前初始化 OpenTelemetry SDK**

你需要接入与[配置遥测导出](#configure-telemetry-export)一致的 exporter。

  ```python
  from opentelemetry import metrics, trace
  from opentelemetry.sdk.metrics import MeterProvider
  from opentelemetry.sdk.metrics.export import ConsoleMetricExporter, PeriodicExportingMetricReader
  from opentelemetry.sdk.resources import Resource
  from opentelemetry.sdk.trace import TracerProvider
  from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

  resource = Resource.create({"service.name": "demo"})
  tracer_provider = TracerProvider(resource=resource)
  tracer_provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
  trace.set_tracer_provider(tracer_provider)

  metric_reader = PeriodicExportingMetricReader(ConsoleMetricExporter())
  metrics.set_meter_provider(
      MeterProvider(resource=resource, metric_readers=[metric_reader])
  )
  ```

**步骤 3 — 调用框架 Instrumentor**，然后直接启动应用。

  ```python
  from opentelemetry.instrumentation.agentscope import AgentScopeInstrumentor

  AgentScopeInstrumentor().instrument()
  # 然后再 import / 启动你的 agent（例如 asyncio.run(main())）
  ```

### 从源码安装（开发场景）

<a id="install-from-source-for-development"></a>

**步骤 1 — 克隆仓库并切换分支**

  ```bash
  git clone https://github.com/alibaba/loongsuite-python.git
  ```

**步骤 2 — 安装上游 OpenTelemetry Python core 与本地 LoongSuite 组件**

从 [opentelemetry-python](https://github.com/open-telemetry/opentelemetry-python) 的 Git checkout 安装 core，并与本地可编辑包一次性安装，例如：

  ```bash
  cd loongsuite-python
  GIT_ROOT="git+https://github.com/open-telemetry/opentelemetry-python.git"
  # 必须用一条 pip install：让 resolver 同时看到全部约束；
  # 分步安装时，后续安装本地 editable 包可能触发 api/semconv 被降级或替换。
  pip install \
    "${GIT_ROOT}#subdirectory=opentelemetry-api" \
    "${GIT_ROOT}#subdirectory=opentelemetry-semantic-conventions" \
    "${GIT_ROOT}#subdirectory=opentelemetry-sdk" \
    -e ./util/opentelemetry-util-genai \
    -e ./opentelemetry-instrumentation \
    -e ./loongsuite-distro
  ```

**步骤 3 — 安装所需 instrumentation**

例如：

  ```bash
  pip install -e ./instrumentation-loongsuite/loongsuite-instrumentation-agentscope
  ```

**步骤 4 — 在 `loongsuite-instrument` 下运行**

  先通过环境变量和/或 `loongsuite-instrument` 参数配置**遥测导出目标**（见下文[配置遥测导出](#configure-telemetry-export)），然后启动应用：

  ```bash
  loongsuite-instrument \
    --traces_exporter console \
    --metrics_exporter console \
    --logs_exporter none \
    --service_name demo \
    python demo.py
  ```

### Site-bootstrap（Beta）

无需修改业务代码，也无需额外 bootstrap 命令：通过 **`.pth` hook** 提前加载 LoongSuite distro（见 [loongsuite-site-bootstrap/README.md](../loongsuite-site-bootstrap/README.md)）。

**步骤 1 - 安装 LoongSuite Site Bootstrap**

  ```bash
  pip install loongsuite-site-bootstrap
  ```

**步骤 2 — 安装 instrumentations**

  ```bash
  loongsuite-bootstrap -a install --latest
  # 指定版本：loongsuite-bootstrap -a install --version X.Y.Z
  ```

  若你希望使用其他安装方式，请参考[安装并运行 loongsuite](#install-and-run-loongsuite)中的[步骤 2 — 安装 instrumentations](#install-step-2-options)。

**步骤 3 — 开启 hook**

  ```bash
  export LOONGSUITE_PYTHON_SITE_BOOTSTRAP=True
  # 交互式 CLI / 应用可选：不要把通用成功提示写入 stdout。
  export LOONGSUITE_PYTHON_SITE_BOOTSTRAP_LOG_SUCCESS=False
  export LOONGSUITE_PYTHON_SITE_BOOTSTRAP_STATUS_FILE=/tmp/loongsuite-site-bootstrap-status.json
  ```

**步骤 4 — 创建 `~/.loongsuite/bootstrap-config.json`**

写入你所需的 OpenTelemetry 环境变量键：

  ```json
  {
    "OTEL_SERVICE_NAME": "demo",
    "OTEL_EXPORTER_OTLP_PROTOCOL": "grpc",
    "OTEL_EXPORTER_OTLP_ENDPOINT": "http://127.0.0.1:4317",
    "OTEL_TRACES_EXPORTER": "otlp",
    "OTEL_METRICS_EXPORTER": "otlp"
  }
  ```

  然后执行 `python demo.py`。如需使用 **console** exporter、其他后端、改用 **`loongsuite-instrument`**（而非直接 `python`）、控制成功提示输出，或查看完整优先级/边界场景，请阅读 [loongsuite-site-bootstrap/README.md](../loongsuite-site-bootstrap/README.md)。

> **Beta：**Site-bootstrap 会影响其启用环境中的所有 Python 进程，生产环境使用前请先阅读包 README。

---

## 可选：OTLP 示例

### AgentScope Studio

[AgentScope Studio](https://github.com/agentscope-ai/agentscope-studio) 提供 traces 与 metrics 的 Web UI。

```shell
pip install agentscope-studio
as_studio
```

使用 Studio 输出的 OTLP endpoint（通常是 `http://127.0.0.1:31415`），例如：

```shell
loongsuite-instrument \
    --traces_exporter otlp \
    --metrics_exporter otlp \
    --exporter_otlp_protocol http/protobuf \
    --exporter_otlp_endpoint http://127.0.0.1:31415 \
    --service_name demo \
    python demo.py
```

或者设置 `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` / `OTEL_EXPORTER_OTLP_METRICS_ENDPOINT`。详情见 [AgentScope Studio](https://github.com/agentscope-ai/agentscope-studio)。

### 通过 LoongCollector 转发 OTLP 到 Jaeger

#### 启动 Jaeger

```plaintext
docker run --rm --name jaeger \
  -e COLLECTOR_ZIPKIN_HOST_PORT=:9411 \
  -p 6831:6831/udp \
  -p 6832:6832/udp \
  -p 5778:5778 \
  -p 16686:16686 \
  -p 4317:4317 \
  -p 4318:4318 \
  -p 14250:14250 \
  -p 14268:14268 \
  -p 14269:14269 \
  -p 9411:9411 \
  jaegertracing/all-in-one:1.53.0
```

#### 启动 LoongCollector

1. 按照其[官方文档](https://observability.cn/project/loongcollector/quick-start/)安装 LoongCollector。
2. 在 `conf/continuous_pipeline_config/local/oltp.yaml` 中增加配置：

```plaintext
enable: true
global:
  StructureType: v2
inputs:
  - Type: service_otlp
    Protocols:
      GRPC:
        Endpoint: 0.0.0.0:6666
flushers:
  - Type: flusher_otlp
    Traces:
      Endpoint: http://127.0.0.1:4317
```

3. 启动 LoongCollector，例如：

```plaintext
nohup ./loongcollector > stdout.log 2> stderr.log &
```

#### 让 Demo 通过 LoongCollector → Jaeger 输出

```plaintext
loongsuite-instrument \
  --exporter_otlp_protocol grpc \
  --traces_exporter otlp \
  --exporter_otlp_insecure true \
  --exporter_otlp_endpoint 127.0.0.1:6666 \
  --service_name demo \
  python demo.py
```

打开 Jaeger UI，确认能看到 traces。

![Trace view in Jaeger](_assets/img/quickstart-results.png)
