# loongsuite-python
<img src="docs/_assets/img/loongsuite-logo.png" width="600" height="100">

<div align="center">

**English** | [简体中文](README-zh.md)

</div>

## Introduction

LoongSuite Python is an OpenTelemetry distribution for Python applications, with automatic instrumentation for AI agents, model SDKs, and general-purpose libraries. It builds on [OpenTelemetry Python Contrib](https://github.com/open-telemetry/opentelemetry-python-contrib) and uses the [OpenTelemetry GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/).

In the LoongSuite ecosystem:

- [LoongSuite Pilot](https://github.com/alibaba/loongsuite-pilot) collects OpenTelemetry data locally from AI coding agents such as Claude Code, Codex, and Cursor. LoongSuite Python instruments applications from inside their Python processes.
- [LoongCollector](https://github.com/alibaba/loongcollector) collects logs, metrics, and other telemetry at the node level.
- [LoongSuite Go](https://github.com/alibaba/loongsuite-go) instruments Go applications at compile time, and [LoongSuite Java](https://github.com/alibaba/loongsuite-java) provides shared telemetry utilities for Java GenAI instrumentation.

## Quick start

<a id="install-and-run-loongsuite"></a>
<a id="install-step-2-options"></a>
<a id="configure-telemetry-export"></a>
<a id="alternative-installation-methods"></a>
<a id="install-from-source-for-development"></a>

After installing your application's dependencies, run these commands in the same Python environment:

```bash
pip install loongsuite-distro
loongsuite-bootstrap -a install --latest --auto-detect
loongsuite-instrument --traces_exporter console --metrics_exporter none --logs_exporter none python app.py
```

Replace `app.py` with your application's entry point. Bootstrap installs the released instrumentation for libraries it detects in the environment.

- [AgentScope demo and setup guide](docs/loongsuite-quickstart.md)
- [Configure telemetry export](docs/loongsuite-quickstart.md#configure-telemetry-export)
- [Other installation methods](docs/loongsuite-quickstart.md#alternative-installation-methods), including [installing from source](docs/loongsuite-quickstart.md#install-from-source-for-development)
- [Runnable examples](examples/README.md)

## Supported frameworks and components

<a id="supported-frameworks-and-components"></a>

### LoongSuite instrumentation

Source tree: [`instrumentation-loongsuite/`](instrumentation-loongsuite).

Entries marked **Source** are available on `main` and have not yet been published to PyPI.

| Framework/Components | Docs | Release |
|--------|------|---------|
| [A2A](https://github.com/a2aproject/a2a-python) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-a2a/README.md) | [Source](instrumentation-loongsuite/loongsuite-instrumentation-a2a) |
| [AgentScope](https://github.com/agentscope-ai/agentscope) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-agentscope/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-agentscope/) |
| [agentUniverse](https://github.com/agentuniverse-ai/agentUniverse) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-agentuniverse/README.md) | [Source](instrumentation-loongsuite/loongsuite-instrumentation-agentuniverse) |
| [Agno](https://github.com/agno-agi/agno) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-agno/README.md) | [Source](instrumentation-loongsuite/loongsuite-instrumentation-agno) |
| [AlgoTune](https://github.com/oripress/AlgoTune) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-algotune/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-algotune/) |
| [Anthropic Python SDK](https://github.com/anthropics/anthropic-sdk-python) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-anthropic/README.rst) | in dev |
| [AutoGen](https://github.com/microsoft/autogen) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-autogen/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-autogen/) |
| [BFCL v4](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-bfclv4/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-bfclv4/) |
| [Claude Agent SDK](https://github.com/anthropics/claude-agent-sdk-python) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-claude-agent-sdk/README.rst) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-claude-agent-sdk/) |
| [Claw Eval](https://github.com/claw-eval/claw-eval) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-claw-eval/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-claw-eval/) |
| [CrewAI](https://github.com/crewAIInc/crewAI) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-crewai/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-crewai/) |
| [DashScope](https://github.com/dashscope/dashscope-sdk-python) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-dashscope/README.rst) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-dashscope/) |
| [DeepAgents](https://github.com/langchain-ai/deepagents) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-deepagents/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-deepagents/) |
| [DeerFlow](https://github.com/bytedance/deer-flow) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-deerflow/README.md) | [Source](instrumentation-loongsuite/loongsuite-instrumentation-deerflow) |
| [Dify](https://github.com/langgenius/dify) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-dify/README.md) | [Source](instrumentation-loongsuite/loongsuite-instrumentation-dify) |
| [Google ADK](https://github.com/google/adk-python) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-google-adk/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-google-adk/) |
| [Google GenAI](https://github.com/googleapis/python-genai) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-google-genai/README.rst) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-google-genai/) |
| [Hermes Agent](https://github.com/NousResearch/hermes-agent) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-hermes-agent/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-hermes-agent/) |
| [LangChain](https://github.com/langchain-ai/langchain) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-langchain/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-langchain/) |
| [LangGraph](https://github.com/langchain-ai/langgraph) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-langgraph/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-langgraph/) |
| [LiteLLM](https://github.com/BerriAI/litellm) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-litellm/README.rst) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-litellm/) |
| [LlamaIndex](https://github.com/run-llama/llama_index) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-llama-index/README.md) | [Source](instrumentation-loongsuite/loongsuite-instrumentation-llama-index) |
| [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-mcp/README.md) | [Source](instrumentation-loongsuite/loongsuite-instrumentation-mcp) |
| [Mem0](https://github.com/mem0ai/mem0) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-mem0/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-mem0/) |
| [Microsoft Agent Framework](https://learn.microsoft.com/en-us/agent-framework/overview/) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-microsoft-agent-framework/README.rst) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-microsoft-agent-framework/) |
| [MiniSweAgent](https://github.com/SWE-agent/mini-swe-agent) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-minisweagent/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-minisweagent/) |
| [OpenAI Agents SDK](https://github.com/openai/openai-agents-python) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-openai-agents/README.rst) | in dev |
| [OpenHands](https://github.com/OpenHands/OpenHands) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-openhands/README.rst) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-openhands/) |
| [Qwen-Agent](https://github.com/QwenLM/Qwen-Agent) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-qwen-agent/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-qwen-agent/) |
| [QwenPaw](https://github.com/agentscope-ai/QwenPaw) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-qwenpaw/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-qwenpaw/) |
| [slop-code-bench](https://github.com/SprocketLab/slop-code-bench) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-slop-code/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-slop-code/) |
| [Strands Agents](https://github.com/strands-agents/sdk-python) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-strands/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-strands/) |
| [SWE-agent](https://github.com/SWE-agent/SWE-agent) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-sweagent/README.rst) | [Source](instrumentation-loongsuite/loongsuite-instrumentation-sweagent) |
| [Terminus2](https://github.com/harbor-framework/terminal-bench-1/tree/main/terminal_bench/agents/terminus_2) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-terminus2/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-terminus2/) |
| [VitaBench](https://github.com/meituan-longcat/vitabench) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-vita/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-vita/) |
| [WebArena](https://github.com/web-arena-x/webarena) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-webarena/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-webarena/) |
| [WideSearch](https://github.com/ByteDance-Seed/WideSearch) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-widesearch/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-widesearch/) |
| [WildToolBench](https://github.com/yupeijei1997/WildToolBench) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-wildtool/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-wildtool/) |

**Distro and helpers:**

- **loongsuite-distro** — [https://pypi.org/project/loongsuite-distro/](https://pypi.org/project/loongsuite-distro/) (`loongsuite-instrument`, `loongsuite-bootstrap`)
- **loongsuite-otel-util-genai** — [https://pypi.org/project/loongsuite-otel-util-genai/](https://pypi.org/project/loongsuite-otel-util-genai/)
- **loongsuite-site-bootstrap** — [https://pypi.org/project/loongsuite-site-bootstrap/](https://pypi.org/project/loongsuite-site-bootstrap/).

> **Package rename:** LoongSuite GenAI utilities are published as
> **`loongsuite-otel-util-genai`** in new releases. The previous
> **`loongsuite-util-genai`** distribution remains available for existing
> installations, but new LoongSuite GenAI utility updates are published under
> the new package name. The Python import namespace remains
> `opentelemetry.util.genai`.

### OpenTelemetry instrumentation — generative workloads

Source tree: [`instrumentation-genai/`](instrumentation-genai). These distributions follow OpenTelemetry **generative** semantic conventions (`opentelemetry-instrumentation-*` on PyPI).

| Framework/Components | Docs | Release |
|--------|------|---------|
| [Anthropic](https://github.com/anthropics/anthropic-sdk-python) | [GUIDE](instrumentation-genai/opentelemetry-instrumentation-anthropic/README.rst) | [PyPI](https://pypi.org/project/opentelemetry-instrumentation-anthropic/) |
| [Claude Agent SDK](https://github.com/anthropics/claude-agent-sdk-python) | [GUIDE](instrumentation-genai/opentelemetry-instrumentation-claude-agent-sdk/README.rst) | [PyPI](https://pypi.org/project/opentelemetry-instrumentation-claude-agent-sdk/) |
| [Google GenAI](https://github.com/googleapis/python-genai) | [GUIDE](instrumentation-genai/opentelemetry-instrumentation-google-genai/README.rst) | [PyPI](https://pypi.org/project/opentelemetry-instrumentation-google-genai/) |
| [LangChain](https://github.com/langchain-ai/langchain) | [GUIDE](instrumentation-genai/opentelemetry-instrumentation-langchain/README.rst) | [PyPI](https://pypi.org/project/opentelemetry-instrumentation-langchain/) |
| [OpenAI Agents](https://github.com/openai/openai-agents-python) | [GUIDE](instrumentation-genai/opentelemetry-instrumentation-openai-agents-v2/README.rst) | [PyPI](https://pypi.org/project/opentelemetry-instrumentation-openai-agents-v2/) |
| [OpenAI](https://github.com/openai/openai-python) | [GUIDE](instrumentation-genai/opentelemetry-instrumentation-openai-v2/README.rst) | [PyPI](https://pypi.org/project/opentelemetry-instrumentation-openai-v2/) |
| [Vertex AI](https://github.com/googleapis/python-aiplatform) | [GUIDE](instrumentation-genai/opentelemetry-instrumentation-vertexai/README.rst) | [PyPI](https://pypi.org/project/opentelemetry-instrumentation-vertexai/) |
| [Weaviate](https://github.com/weaviate/weaviate) | [GUIDE](instrumentation-genai/opentelemetry-instrumentation-weaviate/README.rst) | [PyPI](https://pypi.org/project/opentelemetry-instrumentation-weaviate/) |

> **Note:** With LoongSuite’s distro, install these together with [**loongsuite-distro**](https://pypi.org/project/loongsuite-distro/) and **`loongsuite-bootstrap`** / [**loongsuite-otel-util-genai**](https://pypi.org/project/loongsuite-otel-util-genai/). Avoid mixing [**loongsuite-otel-util-genai**](https://pypi.org/project/loongsuite-otel-util-genai/) with the community **opentelemetry-util-genai** (see [manual `pip` installs](docs/loongsuite-quickstart.md#install-step-2-options)).

### OpenTelemetry instrumentation

See the [general-purpose instrumentation catalog](instrumentation/README.md) for web frameworks, databases, and other libraries.

## Contributing

See the contributing guide in [English](CONTRIBUTING-loongsuite.md) or [简体中文](CONTRIBUTING-loongsuite-zh.md).

### Maintainers

- [Huxing Zhang](https://github.com/ralf0131), Alibaba
- [Liu Ziming](https://github.com/123liuziming), Alibaba
- [RichardoMu](https://github.com/RichardoMrMu), ByteDance
- [sipercai](https://github.com/sipercai), Alibaba

### Emeritus

- [Minghui Zhang](https://github.com/Cirilla-zmh), Alibaba
- [Lurious](https://github.com/lyred193)

### Thanks to all of our contributors!

Thank you to everyone who contributes to LoongSuite Python and the upstream [OpenTelemetry Python Contrib](https://github.com/open-telemetry/opentelemetry-python-contrib) project!

## Community

We are looking forward to your feedback and suggestions. You can join
our [DingTalk group](https://qr.dingtalk.com/action/joingroup?code=v1,k1,mexukXI88tZ1uiuLYkKhdaETUx/K59ncyFFFG5Voe9s=&_dt_no_comment=1&origin=11?) or scan the QR code below to engage with us.

| LoongCollector SIG | LoongSuite Python SIG |
|----|----|
| <img src="docs/_assets/img/loongcollector-sig-dingtalk.png" height="150"> | <img src="docs/_assets/img/loongsuite-python-sig-dingtalk.jpg" height="150"> |

| LoongCollector Go SIG | LoongSuite Java SIG |
|----|----|
| <img src="docs/_assets/img/loongsuite-go-sig-dingtalk.png" height="150"> | <img src="docs/_assets/img/loongsuite-java-sig-dingtalk.jpg" height="150"> |

## Resources
* AgentScope: https://github.com/modelscope/agentscope
* Observability Community: https://observability.cn
