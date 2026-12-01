# LoongSuite Python setup guide

[Back to README](../README.md) | [简体中文](loongsuite-quickstart-zh.md)

## Quick start

This walkthrough uses **[AgentScope](https://github.com/agentscope-ai/agentscope)**. The same exporter and `loongsuite-instrument` patterns apply to other stacks once their instrumentations are installed.

### Prepare a demo (AgentScope ReAct example)

Save the following AgentScope 1.x example as `demo.py`. The [upstream ReAct example](https://github.com/agentscope-ai/agentscope/tree/v1.0.11/examples/agent/react_agent) uses the same API.

**Step 1 — Install AgentScope**

  ```bash
  pip install 'agentscope>=1,<2'
  ```

**Step 2 - Configure DashScope**

  ```bash
  export DASHSCOPE_API_KEY={your_api_key}
  ```

  Replace `{your_api_key}` with a valid key from the [DashScope console](https://bailian.console.aliyun.com/#/api-key).

  To connect to a different model API instead of DashScope, see the AgentScope documentation: [Model tutorial](https://doc.agentscope.io/tutorial/task_model.html).

**Step 3 - Create ReAct Agent**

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

### Install and run loongsuite

<a id="install-and-run-loongsuite"></a>

Recommended integration approach: **automatic instrumentation** with **`loongsuite-instrument`** after installing **`loongsuite-distro`** and your instrumentations (via **`loongsuite-bootstrap`** or manual `pip`).

**Step 1 — Install the distro**

  ```bash
  pip install loongsuite-distro
  ```

  Optional: `pip install loongsuite-distro[otlp]` for OTLP extras ([loongsuite-distro README](../loongsuite-distro/README.md)).

**Step 2 — Install instrumentations**

  Use **`loongsuite-bootstrap`** (shipped with `loongsuite-distro`) to install LoongSuite wheels from a [GitHub Release](https://github.com/alibaba/loongsuite-python/releases) tarball and compatible `opentelemetry-instrumentation-*` versions from PyPI. Bootstrap performs a **two-phase** install: LoongSuite artifacts from the release, then pinned OpenTelemetry instrumentation packages (see [docs/loongsuite-release.md](loongsuite-release.md)).

  Pick **one** of the following:

  <a id="install-step-2-options"></a>

- **Option A — Install everything** from a release:

  ```bash
  loongsuite-bootstrap -a install --latest
  # for specific version: loongsuite-bootstrap -a install --version X.Y.Z
  ```

- **Option B — Auto-detect** (lean environments): install only instrumentations for libraries already present:

  ```bash
  loongsuite-bootstrap -a install --latest --auto-detect
  ```

- **Option C — Manual `pip`**: install packages yourself from PyPI using the names in [Supported frameworks and components](../README.md#supported-frameworks-and-components).

  ```bash
  pip install loongsuite-instrumentation-agentscope
  ```

  > **Note:** If you need packages under [`instrumentation-genai/`](../instrumentation-genai), use **Option A or B** together with **`loongsuite-distro`** / **`loongsuite-bootstrap`**. Relying only on manual `pip` can cause **dependency resolution conflicts** when [**loongsuite-otel-util-genai**](https://pypi.org/project/loongsuite-otel-util-genai/) and the community **opentelemetry-util-genai** are both pulled in or pinned differently.

**Step 3 — Run under `loongsuite-instrument`**

  Configure **where telemetry is exported** (see [Configure telemetry export](#configure-telemetry-export) below) using environment variables and/or `loongsuite-instrument` flags, then start your app:

  ```bash
  loongsuite-instrument \
    --traces_exporter console \
    --metrics_exporter console \
    --logs_exporter none \
    --service_name demo \
    python demo.py
  ```

  For **programmatic** instrumentation, **install from source**, or **site-bootstrap** (`loongsuite-site-bootstrap`), see [Alternative installation methods](#alternative-installation-methods).

### Configure telemetry export

**Local debugging — console**

Use the SDK’s console exporters so traces/metrics/logs print to the terminal, for example via `loongsuite-instrument`:

```bash
loongsuite-instrument \
  --traces_exporter console \
  --metrics_exporter console \
  --logs_exporter console \
  python demo.py
```

Under the hood this aligns with **`ConsoleSpanExporter`**, **`ConsoleMetricExporter`**, and **`ConsoleLogRecordExporter`**.

**Remote / production — OTLP**

Before starting your application, install `opentelemetry-exporter-otlp`:

```bash
pip install opentelemetry-exporter-otlp
```

Point OpenTelemetry at a backend that accepts **OTLP** (gRPC or HTTP/protobuf), using **`OtlpSpanExporter`**, **`OtlpMetricExporter`**, **`OtlpLogExporter`** (or the equivalent env vars / `loongsuite-instrument` flags), for example:

```bash
export OTEL_SERVICE_NAME=demo
export OTEL_EXPORTER_OTLP_PROTOCOL=grpc
export OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4317

loongsuite-instrument \
  --traces_exporter otlp \
  --metrics_exporter otlp \
  python demo.py
```

See also [OpenTelemetry environment variables](https://opentelemetry.io/docs/specs/otel/configuration/sdk-environment-variables/) for `OTEL_EXPORTER_OTLP_*`.

## Alternative installation methods

<a id="alternative-installation-methods"></a>

If you are not using the [recommended `loongsuite-instrument` integration approach](#install-and-run-loongsuite), use **one** of the options below.

### Programmatic instrumentation

For applications where you can edit code and want explicit control over OpenTelemetry initialization.

**Step 1 — Install instrumentations** yourself from PyPI using the names in [Supported frameworks and components](../README.md#supported-frameworks-and-components).

  ```bash
  pip install loongsuite-instrumentation-agentscope
  ```

  > **Note:** If you need packages under [`instrumentation-genai/`](../instrumentation-genai), use **Option A or B** together with **`loongsuite-distro`** / **`loongsuite-bootstrap`**. Relying only on manual `pip` can cause **dependency resolution conflicts** when [**loongsuite-otel-util-genai**](https://pypi.org/project/loongsuite-otel-util-genai/) and the community **opentelemetry-util-genai** are both pulled in or pinned differently.

**Step 2 — Initialize the OpenTelemetry SDK** before anything emits telemetry. You are wiring the same exporters as in [Configure telemetry export](#configure-telemetry-export).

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

**Step 3 — Call the framework instrumentor**, then start your app without `loongsuite-instrument`.

  ```python
  from opentelemetry.instrumentation.agentscope import AgentScopeInstrumentor

  AgentScopeInstrumentor().instrument()
  # then import / start your agents (e.g. asyncio.run(main()))
  ```

### Install from source (for development)

**Step 1 — Clone this repository** and checkout your branch.

  ```bash
  git clone https://github.com/alibaba/loongsuite-python.git
  ```

**Step 2 — Install upstream OpenTelemetry Python core and local LoongSuite components** from a Git checkout of [opentelemetry-python](https://github.com/open-telemetry/opentelemetry-python):

  ```bash
  cd loongsuite-python
  GIT_ROOT="git+https://github.com/open-telemetry/opentelemetry-python.git"
  # Use ONE pip install command so resolver sees all constraints together;
  # split installs can downgrade/replace api+semconv when local editable deps are installed later.
  pip install \
    "${GIT_ROOT}#subdirectory=opentelemetry-api" \
    "${GIT_ROOT}#subdirectory=opentelemetry-semantic-conventions" \
    "${GIT_ROOT}#subdirectory=opentelemetry-sdk" \
    -e ./util/opentelemetry-util-genai \
    -e ./opentelemetry-instrumentation \
    -e ./loongsuite-distro
  ```

**Step 3 — Install the instrumentations you need**, for example:

  ```bash
  pip install -e ./instrumentation-loongsuite/loongsuite-instrumentation-agentscope
  ```

**Step 4 — Run under `loongsuite-instrument`**

  Configure **where telemetry is exported** (see [Configure telemetry export](#configure-telemetry-export) below) using environment variables and/or `loongsuite-instrument` flags, then start your app:

  ```bash
  loongsuite-instrument \
    --traces_exporter console \
    --metrics_exporter console \
    --logs_exporter none \
    --service_name demo \
    python demo.py
  ```

### Site-bootstrap (Beta)

Run **without** changing codes or bootstrap commands: a **`.pth` hook** loads LoongSuite’s distro early (see [loongsuite-site-bootstrap/README.md](../loongsuite-site-bootstrap/README.md)).

**Step 1 - Install LoongSuite Site Bootstrap**

  ```bash
  pip install loongsuite-site-bootstrap
  ```

**Step 2 — Install instrumentations**

  ```bash
  loongsuite-bootstrap -a install --latest
  # for specific version: loongsuite-bootstrap -a install --version X.Y.Z
  ```

  If you want a different installation approach, see [Step 2 — Install instrumentations](#install-step-2-options) in [Install and run loongsuite](#install-and-run-loongsuite).

**Step 3 — Enable the hook**:

  ```bash
  export LOONGSUITE_PYTHON_SITE_BOOTSTRAP=True
  # Optional for interactive CLIs/apps: suppress the generic success line on stdout.
  export LOONGSUITE_PYTHON_SITE_BOOTSTRAP_LOG_SUCCESS=False
  export LOONGSUITE_PYTHON_SITE_BOOTSTRAP_STATUS_FILE=/tmp/loongsuite-site-bootstrap-status.json
  ```

**Step 4 — Create `~/.loongsuite/bootstrap-config.json`** with the OpenTelemetry environments keys you need.

  ```json
  {
    "OTEL_SERVICE_NAME": "demo",
    "OTEL_EXPORTER_OTLP_PROTOCOL": "grpc",
    "OTEL_EXPORTER_OTLP_ENDPOINT": "http://127.0.0.1:4317",
    "OTEL_TRACES_EXPORTER": "otlp",
    "OTEL_METRICS_EXPORTER": "otlp"
  }
  ```

  Then run `python demo.py`. For **console** exporters, other backends, using **`loongsuite-instrument`** instead of plain `python`, success logging controls, or full precedence / edge cases, see [loongsuite-site-bootstrap/README.md](../loongsuite-site-bootstrap/README.md).

> **Beta:** Site-bootstrap affects every Python process in the environment where it is enabled; read the package README before using it in production.

---

## Optional: OTLP examples

### AgentScope Studio

[AgentScope Studio](https://github.com/agentscope-ai/agentscope-studio) provides a web UI for traces and metrics.

```shell
pip install agentscope-studio
as_studio
```

Use the OTLP endpoint Studio prints (often `http://127.0.0.1:31415`), for example:

```shell
loongsuite-instrument \
    --traces_exporter otlp \
    --metrics_exporter otlp \
    --exporter_otlp_protocol http/protobuf \
    --exporter_otlp_endpoint http://127.0.0.1:31415 \
    --service_name demo \
    python demo.py
```

Or set `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` / `OTEL_EXPORTER_OTLP_METRICS_ENDPOINT` accordingly. Details: [AgentScope Studio](https://github.com/agentscope-ai/agentscope-studio).

### Forward OTLP to Jaeger via LoongCollector

#### Launch Jaeger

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

#### Launch LoongCollector

1. Install LoongCollector per its [documentation](https://observability.cn/project/loongcollector/quick-start/).
2. Add configuration under `conf/continuous_pipeline_config/local/oltp.yaml`:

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

3. Start LoongCollector, for example:

```plaintext
nohup ./loongcollector > stdout.log 2> stderr.log &
```

#### Run the demo against LoongCollector → Jaeger

```plaintext
loongsuite-instrument \
  --exporter_otlp_protocol grpc \
  --traces_exporter otlp \
  --exporter_otlp_insecure true \
  --exporter_otlp_endpoint 127.0.0.1:6666 \
  --service_name demo \
  python demo.py
```

Open the Jaeger UI and confirm traces arrive.

![Trace view in Jaeger](_assets/img/quickstart-results.png)
