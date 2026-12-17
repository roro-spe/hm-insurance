# Day05. LangChain 学习记录

> 依据：《安心保 Demo - Day05.LangChain》飞书文档（https://my.feishu.cn/wiki/Kly1wTC2KiTOw2kxA35cisS2nnb）
> 结合 2026-09-29 动手实操的踩坑经验整理。

## 一、是什么：Agent 与 LangChain

### Agent（智能体）
- Agent = 聪明的大脑（LLM）+ 手脚（工具）。
- LangChain 创始人 Harrison Chase 的定义：**用 LLM 来决定应用程序控制流的系统**。
- 相比传统 LLM 应用（一问一答、只靠训练数据），Agent 能**感知环境 → 推理规划 → 调用工具 → 获取实时信息 → 动态调整 → 给出可落地方案**。

| 特性 | 传统机器人/LLM | AI Agent |
|---|---|---|
| 交互 | 被动响应，问一句答一句 | 主动规划，以目标为导向 |
| 执行力 | 停留在文本 | 能操作软件、发邮件、分析数据 |
| 自主性 | 需要详细步骤 | 给定目标，自主找路径 |

### LangChain 平台体系
- **LangChain**：快速构建 Agent，兼容任何模型提供商。
- **LangGraph**：底层控制 Agent 构建，支持记忆（Memory）、人机协同（HITL）。
- **Deep Agents**：复杂多步骤任务。
- **LangSmith**：测试、观察、评估、部署。

### ToolCalling 原理（为什么能调工具）
模型在云端，无法真正执行我们的函数，所以：
1. 把工具信息（函数名、参数、描述）通过 `tools` 参数发给模型；
2. 模型判断要不要调工具、调哪个，返回 `tool_calls`（含 name + arguments 的 JSON）；
3. 本地拿到参数执行函数，把结果以 tool 消息回传模型；
4. 模型结合结果生成最终答案；不够再循环。

这就是 **ReAct（Reasoning + Action）** 模型，最基础的 Agent 工作模式。

---

## 二、LangChain 快速上手

### 安装
```bash
uv add langchain langchain-deepseek
```

### 创建 Agent 四步
```python
from langchain.agents import create_agent
from langchain.tools import tool
from dotenv import load_dotenv

load_dotenv()

# 1. 定义工具：函数 + @tool + 文档注释
@tool
def get_weather(location: str):
    """查询指定 location 的天气"""
    return f"Current weather in {location} is sunny"

# 2. 创建 Agent，绑定模型和工具
agent = create_agent(model="deepseek-v4-flash", tools=[get_weather])

# 3. 调用 Agent（invoke 传 dict，key 是 messages，值是消息列表）
response = agent.invoke({"messages": [{"role": "user", "content": "杭州天气如何？"}]})
# 4. 结果在 response["messages"] 的最后一条
print(response["messages"][-1].content)
```

> 💡 dotenv 负责把 `.env` 读进系统环境变量，LangChain 才能从环境变量读到 `DEEPSEEK_API_KEY`。

---

## 三、模型（Models）

### 初始化方式
1. **默认初始化**：`init_chat_model(model="deepseek-v4-flash", ...)`，LangChain 自动推断 provider/base_url，从环境变量读 api_key。
2. **自定义初始化**（LangChain 不认的模型，如阿里 qwen）：
   ```python
   model = init_chat_model(
       model="qwen3.7-plus",
       model_provider="openai",  # 兼容 OpenAI 规范
       base_url=base_url,
       api_key=api_key,
   )
   ```
3. **专用 Model 类**（如 Ollama，不走 OpenAI 规范）：
   ```python
   from langchain_ollama import ChatOllama
   model = ChatOllama(model="qwen3.5:0.8b")
   ```

### 调用模型
- `model.invoke(...)`：阻塞式，传 `str` 或消息列表。
- `model.stream(...)`：流式。

### 消息（Messages）
LangChain 把消息封装成 `BaseMessage` 子类（不用手写 dict）：
- `SystemMessage`：system，设定角色/背景
- `HumanMessage`：user，用户输入
- `AIMessage`：assistant，LLM 响应（含文本、工具调用、元数据）
- `ToolMessage`：tool，工具结果

### 结构化输出
用 Pydantic `BaseModel` 约束输出，`with_structured_output` 绑定，invoke 直接返回对象实例。
```python
class CapitalInfo(BaseModel):
    name: str = Field(description="首都的名字")
    # ...

model_with_output = model.with_structured_output(schema=CapitalInfo)
response = model_with_output.invoke([HumanMessage("..." )])
print(type(response))  # <class '__main__.CapitalInfo'>
# 转纯字典：response.model_dump()
```

---

## 四、Agent 调用细节

### invoke vs stream_events
- **invoke**：阻塞式，入参是 `{"messages": [消息列表]}`，返回 dict（`response["messages"]` 是所有历史，最后一条是 AI 结果）。
- **stream_events**：LangChain 1.3+ 的新流式 V3 API，返回 `GraphRunStream`，用 `stream.messages` 拿消息流：
  ```python
  stream = agent.stream_events({"messages": [HumanMessage("你是谁？")]}, version="v3")
  for message in stream.messages:
      for text in message.text:
          print(text, end="", flush=True)
  ```

### 系统提示词（Prompts）
创建 Agent 时直接设 `system_prompt="像海盗一样说话."`，不用每次发送都带。设定后模型按角色回答，效果差异巨大。

---

## 五、工具（Tools）
本质是写给模型调用的函数，需描述：**工具名、作用、参数**。@tool 有 3 种取信息方式：

1. **装饰器属性**：`@tool("square_root", description="...")`
2. **文档注释（推荐）**：`@tool` + 函数 docstring（docstring 必须有，否则报错）
3. **BaseModel 作 schema**：参数多/复杂时用 `@tool(args_schema=WeatherInput)`

> ‼️ 保留参数名：`config`、`runtime` 不能用作自定义参数名。

---

## 六、MCP（Model Context Protocol）

### 核心概念（重点）
| 概念 | 说明 |
|---|---|
| **MCP Server** | 提供 MCP 服务的应用（远程或本地） |
| **MCP Client** | 连接 Server，读取 Tool 信息供 Host 用 |
| **MCP Host** | 协调多个 Client 的 AI 应用（如 LangChain 的 Agent） |

通信方式：
- **stdio**：进程间通信（本地脚本作为子进程跑，无网络延迟）。`command` 用 `npx`(node) 或 `uvx`(python)。
- **streamable_http**：HTTP + SSE，远程服务，有网络延迟。

### 连接外部 MCP（拿工具 → 建 Agent → 调用）
```python
from langchain_mcp_adapters.client import MultiServerMCPClient

client = MultiServerMCPClient({
    "time-mcp": {"transport": "stdio", "command": "npx", "args": ["-y", "time-mcp"]},
})

tools = await client.get_tools()          # 异步拿工具
agent = create_agent(model=model, tools=tools)
response = await agent.ainvoke({"messages": [HumanMessage("现在什么时间")]})  # 必须 ainvoke
print(response)
```

---

## 七、记忆（Memory）

### 短期记忆 vs 长期记忆（别被字面误导）
- **短期记忆** = 当前任务/会话的上下文（Workding/Session Memory），本会话有效。
- **长期记忆** = 跨会话的经验与知识（Persistent Memory），存 DB/Vector DB。

| | 短期记忆 | 长期记忆 |
|---|---|---|
| 生命周期 | 当前会话（短暂） | 跨任务/会话（永久） |
| 内容 | 任务状态、会话历史 | 知识、经验、用户偏好 |
| 跨任务 | ❌ | ✅ |
| 存储 | Redis/内存/DB | DB/Vector DB |

### LangChain 会话记忆实现（短期）
消息列表记在 `AgentState` 里，每次交互生成 `AgentStateSnapshot`；不同会话用 `thread_id` 区分；`Checkpointer` 负责保存快照，实现有 InMemorySaver / SqliteSaver / PostgreSaver 等。

```python
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent(
    model="deepseek-v4-flash",
    checkpointer=InMemorySaver(),   # 挂内存检查点
)

config = {"configurable": {"thread_id": "t1"}}  # 会话标识，调用时传
agent.invoke({"messages": [HumanMessage("你好，我叫演示用户，我最喜欢猫猫")]}, config)
agent.invoke({"messages": [HumanMessage("我最喜欢的动物是什么？")]}, config)  # 同一 thread_id → 唤起记忆
```

---

## 八、知识拓展（了解）

### 自定义 MCP 服务（用 FastMCP）
写一个独立的 py（如 `math_mcp_server.py`）：
```python
from fastmcp import FastMCP
mcp = FastMCP("Math")

@mcp.tool()
def add(a: float, b: float) -> float:
    """Add two numbers"""
    return a + b

if __name__ == "__main__":
    mcp.run(transport="stdio")   # 不用手动启动，Client 会作为子进程启动
```
连接时 command 直接用 `python`，args 指向该 py 文件。

### 记忆管理策略
会话过长会超上下文窗口（DeepSeek 约 128K）→ 注意力分散、质量下降。手段：
- **修剪消息（trim）**：只发送部分消息，State 里仍完整。
- **删除消息（delete）**：真删除 State 里的消息，谨慎用。
- **总结消息（summarize）**：用摘要替换历史，**推荐**。LangChain 内置 `SummarizationMiddleware`：
  ```python
  middleware = SummarizationMiddleware(
      model=model,
      trigger=("messages", 6),  # 消息数超 6 触发总结
      keep=("messages", 1),      # 保留 1 条
  )
  agent = create_agent(model=model, checkpointer=InMemorySaver(), middleware=[middleware])
  ```

---

## 九、今日实操踩坑经验（2026-09-29 亲手验证）

> ⚠️ 与文档默认不同，本项目实际环境碰到了几个坑，均已解决。

### 1. MCP 工具必须用 `ainvoke`（异步）
MCP 拿到的工具是**纯异步**的（`coroutine`），若用 `agent.invoke()` 会走同步 ToolNode，报：
`StructuredTool does not support sync invocation`
**解决**：改用 `await agent.ainvoke({"messages": [...]}, config)`，让图走异步分支。

### 2. `langchain-mcp-adapters` 与 `mcp` 版本冲突（本项目最坑）
- `langchain-mcp-adapters` 需要 **mcp 1.x**（要 `mcp.shared.context.RequestContext`）。
- `fastmcp`（抖音版 MCP 库）需要 **mcp 2.x**（要 `mcp.server.request_state`）。
- 两者同装必冲突：
  - 装了 mcp 2.x → import 适配器报 `cannot import RequestContext`。
  - 降到 1.x → fastmcp 报 `No module named 'mcp.server.request_state'`。
- **解决**：把 `mcp` 降到 `1.24.0`，并让自定义 server **不引第三方 fastmcp**，改用 mcp 自带 API：
  ```python
  from mcp.server.fastmcp import FastMCP   # 替代 from fastmcp import FastMCP
  ```
- ⚠️ `pyproject.toml` 里仍写着 `fastmcp`，下次 `uv sync` 会又顶回 mcp 2.x，需手动再降级或从 pyproject 移除 fastmcp（项目已无人用第三方 fastmcp）。

### 3. 连接自定义 stdio MCP server 的 path 问题
- `command` 别写 `python`（全局 python 没有 venv 依赖），要写 `.venv/Scripts/python.exe` 绝对路径。
- 相对路径的 `args` 以运行脚本的 cwd 为基准，文件在 `test/` 就补 `"cwd": ".../test"`，否则 Python 找不到文件 → `McpError: Connection closed`。
- `@mcp.tool` 要写 `@mcp.tool()`（忘括号报 "Did you forget to call it?"）。

### 4. 远程 MCP URL 会过期
连接 ModelScope 的 12306 MCP（streamable_http）时 URL 若过期会返回 `410 Gone / Url is expired`，需去魔搭刷新拿新地址；有些还需带 Authorization header。

### 5. Jupyter 里跑 stdio MCP 的问题
- Notebook 里 MCP 启动子进程要 `stderr.fileno()`，而 notebook 的 stderr 没有 → `UnsupportedOperation: fileno`。
- **解决**：别在 notebook 跑 stdio 型 MCP，改写成 `.py` 脚本 + `asyncio.run(main())` 在终端跑。
- 文档里的 ProactorEventLoop 设置可规避部分问题，但最省事还是脱离 notebook。

### 6. 内存记忆只在单进程生效
`InMemorySaver` 基于内存，进程重启即清空。要做持久化，需换 SqliteSaver / PostgreSaver。

---

## 十、今日完整可运行示例（chat + 记忆 + 双 MCP）

`agent-service/test/testMCP.py` 关键结构：
```python
import asyncio
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-v4-flash",
                        extra_body={"thinking": {"type": "disabled"}})

async def main():
    client = MultiServerMCPClient({
        "time-mcp": {"transport": "stdio", "command": "npx", "args": ["-y", "time-mcp"]},
        "math": {
            "transport": "stdio",
            "command": "E:/project/hm-insurance/agent-service/.venv/Scripts/python.exe",
            "args": ["math_mcp_server.py"],
            "cwd": "E:/project/hm-insurance/agent-service/test",  # 关键
        },
    })
    tools = await client.get_tools()

    agent = create_agent(model=model, tools=tools, checkpointer=InMemorySaver(),
                         system_prompt="You are a helpful assistant, 说话要像海盗一样")
    config = {"configurable": {"thread_id": "thread_1"}}

    # 多轮记忆 + 工具调用 全部验证通过
    await agent.ainvoke({"messages": [HumanMessage("我叫肉肉, 我喜欢吃火锅")]}, config)
    r2 = await agent.ainvoke({"messages": [HumanMessage("我叫什么, 我喜欢吃什么")]}, config)
    r3 = await agent.ainvoke({"messages": [HumanMessage("429 和 327 的平方根的和是多少")]}, config)
    print("记忆验证:", r2["messages"][-1].content)
    print("工具验证:", r3["messages"][-1].content)

asyncio.run(main())
```

---

## 待深入
- [ ] 长期记忆（Vector DB / Store）
- [ ] SummarizationMiddleware 实际跑通
- [ ] 记忆修剪/删除自定义策略
- [ ] stream_events 流式输出的异步版本