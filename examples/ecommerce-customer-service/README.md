# Text-only e-commerce customer service

**English** | [简体中文](README.zh-CN.md)

This example shows a small **Chinese-language** LangGraph customer-service
workflow with LoongSuite automatic instrumentation. It accepts text only:
there is no image input, file upload, browser UI, or multimodal model.

It targets LangGraph 1.2+ and uses LangChain 1.x `create_agent`, the supported
LangGraph-backed agent API.

The workflow is:

```text
Chinese customer question
  -> intent_router
  -> presales_agent | aftersales_agent | clarify
  -> response_review
  -> final Chinese text response
```

The router, specialist prompts, synthetic data, tool results, CLI, and customer
responses use Simplified Chinese. The specialist Agent display names are
`售前服务` and `售后服务`, so their observable spans are named
`invoke_agent 售前服务` and `invoke_agent 售后服务`. Stable Python identifiers,
graph node names, tool names, and route values remain in English. The two
specialist branches use separate prompts and tools. All products, orders,
policies, and tool results are fictional fixtures in `tools.py`.

## Install

Python 3.10 or later is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Configure a model

The default uses the DashScope OpenAI-compatible endpoint and `qwen-plus`:

```bash
export DASHSCOPE_API_KEY="your-api-key"
```

Override the compatible endpoint or model when needed:

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://your-compatible-endpoint/v1"
export MODEL_NAME="your-model"
```

`DASHSCOPE_API_KEY` takes precedence over `OPENAI_API_KEY`. Do not commit keys
to this directory.

## Run with LoongSuite

Console spans are convenient for a local smoke test:

```bash
export OTEL_SERVICE_NAME="ecommerce-customer-service"
export OTEL_TRACES_EXPORTER="console"
export OTEL_METRICS_EXPORTER="none"
export OTEL_LOGS_EXPORTER="none"
export OTEL_SEMCONV_STABILITY_OPT_IN="gen_ai_latest_experimental"

loongsuite-instrument python app.py \
  --question "云步通勤鞋适合日常步行吗？42 码有货吗？"
```

After-sales example:

```bash
loongsuite-instrument python app.py \
  --question "订单 DEMO-1001 昨天签收，鞋底有问题，应该怎么处理？"
```

Omit `--question` to start a simple interactive Chinese text loop.

With LangChain and LangGraph instrumentation enabled, a specialist request is
expected to include the router LLM, the selected Agent, ReAct Step, Tool/LLM
children, and the final reviewer LLM. Only the chosen specialist branch runs.
The outer graph nodes remain `presales_agent` and `aftersales_agent`, while the
inner Agent spans use the Chinese display names above.

## Training walkthrough

### Scenario

Think of this demo as the customer service desk for a fictional store. It
routes questions about a potential purchase or an existing order to
specialists with different tools. A final reviewer checks the draft against
the tool results and keeps the tone consistent.

### Five-step workflow

| Step | Node | Purpose | What to look for in the trace |
| --- | --- | --- | --- |
| 1 | `intent_router` | Classify the question as pre-sales, after-sales, or unclear. | Router LLM call |
| 2 | Conditional routing | Choose one specialist or ask for clarification when confidence is low. | LangGraph nodes and edges |
| 3 | `presales_agent` / `aftersales_agent` | Run a specialist ReAct agent with its own tools. | Agent, ReAct Step, and LLM spans |
| 4 | Fictional tools | Look up product and inventory facts or order and policy information. | Tool spans with arguments and results when content capture is enabled |
| 5 | `response_review` | Review the draft against the tool evidence before responding. | Reviewer LLM call |

The pre-sales agent uses `search_product_catalog`, `query_product_knowledge`,
and `check_inventory`. The after-sales agent uses `lookup_order_history`,
`query_after_sales_policy`, and `assess_issue`. Each agent has access only to
its own tool set.

### Live demo

1. Run the pre-sales question above. Follow the branch from the router to
   the product and inventory tools.
2. Run the after-sales question above. Show the order lookup and the policy
   or manual verification step.
3. Ask `能帮帮我吗？` (Can you help me?). Show the clarification path for an
   unclear request.

In the trace, follow the router LLM, the selected agent, ReAct steps, tool
and model calls, and the final review. Point out that the selected agent's
tool evidence reaches the reviewer. Model or specialist errors return a
limited Chinese fallback response.

### Why this design

- Separate prompts and tools give each specialist a clear responsibility.
- The trace shows the routing decision, tool calls, and final review.
- The final reviewer uses tool-backed facts to reduce unsupported claims.
- Fictional data and a text-only, single-process workflow make the demo
  independent of a real store.

## Test

The offline tests do not call an external model:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
```

They cover routing, separate specialist branches, synthetic tool results,
missing orders, fail-open behavior, and concurrent state isolation.

## Privacy boundary

This example is deliberately generic. `P-DEMO-*` products and `DEMO-*` orders
are synthetic and are not derived from a real store or customer environment.
