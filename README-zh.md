# loongsuite-python
<img src="docs/_assets/img/loongsuite-logo.png" width="600" height="100">

<div align="center">

[English](README.md) | **简体中文**

</div>

## 介绍

LoongSuite Python 是面向 Python 应用的 OpenTelemetry 发行版，为 AI Agent、模型 SDK 和常用 Python 库提供自动埋点能力。项目基于 [OpenTelemetry Python Contrib](https://github.com/open-telemetry/opentelemetry-python-contrib)，并使用 [OpenTelemetry GenAI 语义约定](https://opentelemetry.io/docs/specs/semconv/gen-ai/)。

LoongSuite 生态还包括：

- [LoongSuite Pilot](https://github.com/alibaba/loongsuite-pilot) 在开发者本机采集 Claude Code、Codex 和 Cursor 等 AI 编码助手的 OpenTelemetry 数据。LoongSuite Python 则在 Python 应用进程内埋点。
- [LoongCollector](https://github.com/alibaba/loongcollector) 在节点层采集日志、指标及其他遥测数据。
- [LoongSuite Go](https://github.com/alibaba/loongsuite-go) 为 Go 应用提供编译期埋点，[LoongSuite Java](https://github.com/alibaba/loongsuite-java) 为 Java GenAI 埋点提供共享遥测工具。

## 快速开始

<a id="install-and-run-loongsuite"></a>
<a id="install-step-2-options"></a>
<a id="configure-telemetry-export"></a>
<a id="alternative-installation-methods"></a>
<a id="install-from-source-for-development"></a>

先安装应用依赖，再在同一个 Python 环境中执行：

```bash
pip install loongsuite-distro
loongsuite-bootstrap -a install --latest --auto-detect
loongsuite-instrument --traces_exporter console --metrics_exporter none --logs_exporter none python app.py
```

将 `app.py` 换成你的应用入口。Bootstrap 会检测环境中已安装的库，并安装对应的已发布埋点包。

- [AgentScope 示例与完整接入指南](docs/loongsuite-quickstart-zh.md)
- [配置遥测导出](docs/loongsuite-quickstart-zh.md#configure-telemetry-export)
- [其他安装方式](docs/loongsuite-quickstart-zh.md#alternative-installation-methods)，包括[从源码安装](docs/loongsuite-quickstart-zh.md#install-from-source-for-development)
- [可运行示例](examples/README.zh-CN.md)

## 支持的框架与组件

<a id="supported-frameworks-and-components"></a>

### LoongSuite instrumentation

源码目录：[`instrumentation-loongsuite/`](instrumentation-loongsuite)。

标为**源码**的组件已合入 `main`，尚未发布到 PyPI。

| 框架/组件 | 文档 | 发布 |
|--------|------|---------|
| [A2A](https://github.com/a2aproject/a2a-python) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-a2a/README.md) | [源码](instrumentation-loongsuite/loongsuite-instrumentation-a2a) |
| [AgentScope](https://github.com/agentscope-ai/agentscope) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-agentscope/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-agentscope/) |
| [agentUniverse](https://github.com/agentuniverse-ai/agentUniverse) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-agentuniverse/README.md) | [源码](instrumentation-loongsuite/loongsuite-instrumentation-agentuniverse) |
| [Agno](https://github.com/agno-agi/agno) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-agno/README.md) | [源码](instrumentation-loongsuite/loongsuite-instrumentation-agno) |
| [AlgoTune](https://github.com/oripress/AlgoTune) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-algotune/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-algotune/) |
| [Anthropic Python SDK](https://github.com/anthropics/anthropic-sdk-python) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-anthropic/README.rst) | in dev |
| [AutoGen](https://github.com/microsoft/autogen) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-autogen/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-autogen/) |
| [BFCL v4](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-bfclv4/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-bfclv4/) |
| [Claude Agent SDK](https://github.com/anthropics/claude-agent-sdk-python) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-claude-agent-sdk/README.rst) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-claude-agent-sdk/) |
| [Claw Eval](https://github.com/claw-eval/claw-eval) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-claw-eval/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-claw-eval/) |
| [CrewAI](https://github.com/crewAIInc/crewAI) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-crewai/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-crewai/) |
| [DashScope](https://github.com/dashscope/dashscope-sdk-python) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-dashscope/README.rst) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-dashscope/) |
| [DeepAgents](https://github.com/langchain-ai/deepagents) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-deepagents/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-deepagents/) |
| [DeerFlow](https://github.com/bytedance/deer-flow) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-deerflow/README.md) | [源码](instrumentation-loongsuite/loongsuite-instrumentation-deerflow) |
| [Dify](https://github.com/langgenius/dify) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-dify/README.md) | [源码](instrumentation-loongsuite/loongsuite-instrumentation-dify) |
| [Google ADK](https://github.com/google/adk-python) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-google-adk/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-google-adk/) |
| [Google GenAI](https://github.com/googleapis/python-genai) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-google-genai/README.rst) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-google-genai/) |
| [Hermes Agent](https://github.com/NousResearch/hermes-agent) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-hermes-agent/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-hermes-agent/) |
| [LangChain](https://github.com/langchain-ai/langchain) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-langchain/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-langchain/) |
| [LangGraph](https://github.com/langchain-ai/langgraph) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-langgraph/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-langgraph/) |
| [LiteLLM](https://github.com/BerriAI/litellm) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-litellm/README.rst) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-litellm/) |
| [LlamaIndex](https://github.com/run-llama/llama_index) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-llama-index/README.md) | [源码](instrumentation-loongsuite/loongsuite-instrumentation-llama-index) |
| [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-mcp/README.md) | [源码](instrumentation-loongsuite/loongsuite-instrumentation-mcp) |
| [Mem0](https://github.com/mem0ai/mem0) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-mem0/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-mem0/) |
| [Microsoft Agent Framework](https://learn.microsoft.com/en-us/agent-framework/overview/) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-microsoft-agent-framework/README.rst) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-microsoft-agent-framework/) |
| [MiniSweAgent](https://github.com/SWE-agent/mini-swe-agent) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-minisweagent/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-minisweagent/) |
| [OpenAI Agents SDK](https://github.com/openai/openai-agents-python) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-openai-agents/README.rst) | in dev |
| [OpenHands](https://github.com/OpenHands/OpenHands) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-openhands/README.rst) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-openhands/) |
| [Qwen-Agent](https://github.com/QwenLM/Qwen-Agent) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-qwen-agent/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-qwen-agent/) |
| [QwenPaw](https://github.com/agentscope-ai/QwenPaw) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-qwenpaw/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-qwenpaw/) |
| [slop-code-bench](https://github.com/SprocketLab/slop-code-bench) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-slop-code/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-slop-code/) |
| [Strands Agents](https://github.com/strands-agents/sdk-python) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-strands/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-strands/) |
| [SWE-agent](https://github.com/SWE-agent/SWE-agent) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-sweagent/README.rst) | [源码](instrumentation-loongsuite/loongsuite-instrumentation-sweagent) |
| [Terminus2](https://github.com/harbor-framework/terminal-bench-1/tree/main/terminal_bench/agents/terminus_2) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-terminus2/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-terminus2/) |
| [VitaBench](https://github.com/meituan-longcat/vitabench) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-vita/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-vita/) |
| [WebArena](https://github.com/web-arena-x/webarena) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-webarena/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-webarena/) |
| [WideSearch](https://github.com/ByteDance-Seed/WideSearch) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-widesearch/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-widesearch/) |
| [WildToolBench](https://github.com/yupeijei1997/WildToolBench) | [GUIDE](instrumentation-loongsuite/loongsuite-instrumentation-wildtool/README.md) | [PyPI](https://pypi.org/project/loongsuite-instrumentation-wildtool/) |

**发行版与辅助组件：**

- **loongsuite-distro** — [https://pypi.org/project/loongsuite-distro/](https://pypi.org/project/loongsuite-distro/)（包含 `loongsuite-instrument`、`loongsuite-bootstrap`）
- **loongsuite-otel-util-genai** — [https://pypi.org/project/loongsuite-otel-util-genai/](https://pypi.org/project/loongsuite-otel-util-genai/)
- **loongsuite-site-bootstrap**— [https://pypi.org/project/loongsuite-site-bootstrap/](https://pypi.org/project/loongsuite-site-bootstrap/)。

> **包名迁移：**新的 LoongSuite GenAI 工具库发行包名为
> **`loongsuite-otel-util-genai`**。旧的 **`loongsuite-util-genai`**
> 仍可供历史安装使用，但新的 LoongSuite GenAI 工具库更新会发布到新包名下。
> Python 导入命名空间仍保持 `opentelemetry.util.genai`。

### OpenTelemetry instrumentation — 生成式工作负载

源码目录：[`instrumentation-genai/`](instrumentation-genai)。这些发行包遵循 OpenTelemetry 的**生成式 AI**语义约定（PyPI 包名为 `opentelemetry-instrumentation-*`）。

| 框架/组件 | 文档 | 发布 |
|--------|------|---------|
| [Anthropic](https://github.com/anthropics/anthropic-sdk-python) | [GUIDE](instrumentation-genai/opentelemetry-instrumentation-anthropic/README.rst) | [PyPI](https://pypi.org/project/opentelemetry-instrumentation-anthropic/) |
| [Claude Agent SDK](https://github.com/anthropics/claude-agent-sdk-python) | [GUIDE](instrumentation-genai/opentelemetry-instrumentation-claude-agent-sdk/README.rst) | [PyPI](https://pypi.org/project/opentelemetry-instrumentation-claude-agent-sdk/) |
| [Google GenAI](https://github.com/googleapis/python-genai) | [GUIDE](instrumentation-genai/opentelemetry-instrumentation-google-genai/README.rst) | [PyPI](https://pypi.org/project/opentelemetry-instrumentation-google-genai/) |
| [LangChain](https://github.com/langchain-ai/langchain) | [GUIDE](instrumentation-genai/opentelemetry-instrumentation-langchain/README.rst) | [PyPI](https://pypi.org/project/opentelemetry-instrumentation-langchain/) |
| [OpenAI Agents](https://github.com/openai/openai-agents-python) | [GUIDE](instrumentation-genai/opentelemetry-instrumentation-openai-agents-v2/README.rst) | [PyPI](https://pypi.org/project/opentelemetry-instrumentation-openai-agents-v2/) |
| [OpenAI](https://github.com/openai/openai-python) | [GUIDE](instrumentation-genai/opentelemetry-instrumentation-openai-v2/README.rst) | [PyPI](https://pypi.org/project/opentelemetry-instrumentation-openai-v2/) |
| [Vertex AI](https://github.com/googleapis/python-aiplatform) | [GUIDE](instrumentation-genai/opentelemetry-instrumentation-vertexai/README.rst) | [PyPI](https://pypi.org/project/opentelemetry-instrumentation-vertexai/) |
| [Weaviate](https://github.com/weaviate/weaviate) | [GUIDE](instrumentation-genai/opentelemetry-instrumentation-weaviate/README.rst) | [PyPI](https://pypi.org/project/opentelemetry-instrumentation-weaviate/) |

> **说明：**在 LoongSuite 的发行方式下，请将这些包与 [**loongsuite-distro**](https://pypi.org/project/loongsuite-distro/) 以及 **`loongsuite-bootstrap`** / [**loongsuite-otel-util-genai**](https://pypi.org/project/loongsuite-otel-util-genai/) 一起使用。避免将 [**loongsuite-otel-util-genai**](https://pypi.org/project/loongsuite-otel-util-genai/) 与社区版 **opentelemetry-util-genai** 混装（见[手动 `pip` 安装](docs/loongsuite-quickstart-zh.md#install-step-2-options)）。

### OpenTelemetry instrumentation

Web 框架、数据库及其他组件的支持情况，见[通用埋点目录](instrumentation/README.md)。

## 参与贡献

请参阅贡献指南：[简体中文](CONTRIBUTING-loongsuite-zh.md) · [English](CONTRIBUTING-loongsuite.md)。

### 维护者

- [Huxing Zhang](https://github.com/ralf0131), Alibaba
- [Liu Ziming](https://github.com/123liuziming), Alibaba
- [RichardoMu](https://github.com/RichardoMrMu), ByteDance
- [sipercai](https://github.com/sipercai), Alibaba

### 荣誉成员（Emeritus）

- [Minghui Zhang](https://github.com/Cirilla-zmh), Alibaba
- [Lurious](https://github.com/lyred193)

### 感谢所有贡献者！

感谢每一位为 LoongSuite Python 和上游 [OpenTelemetry Python Contrib](https://github.com/open-telemetry/opentelemetry-python-contrib) 项目作出贡献的社区成员！

## 社区

欢迎你的反馈与建议。你可以加入我们的[钉钉群](https://qr.dingtalk.com/action/joingroup?code=v1,k1,mexukXI88tZ1uiuLYkKhdaETUx/K59ncyFFFG5Voe9s=&_dt_no_comment=1&origin=11?)，或扫描下方二维码与我们交流。

| LoongCollector SIG | LoongSuite Python SIG |
|----|----|
| <img src="docs/_assets/img/loongcollector-sig-dingtalk.png" height="150"> | <img src="docs/_assets/img/loongsuite-python-sig-dingtalk.jpg" height="150"> |

| LoongCollector Go SIG | LoongSuite Java SIG |
|----|----|
| <img src="docs/_assets/img/loongsuite-go-sig-dingtalk.png" height="150"> | <img src="docs/_assets/img/loongsuite-java-sig-dingtalk.jpg" height="150"> |

## 资源
* AgentScope: https://github.com/modelscope/agentscope
* Observability Community: https://observability.cn
