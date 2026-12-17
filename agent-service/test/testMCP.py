import asyncio
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
# langchain提供的checkpointer的默认实现，基于内存存储
from langgraph.checkpoint.memory import InMemorySaver
load_dotenv()
# 注意：checkpointer 不是模型参数，不要传给 init_chat_model
model = init_chat_model(model="deepseek-v4-flash",
                        extra_body={"thinking": {"type": "disabled"}}
                        )
async def main():
    client = MultiServerMCPClient({
        "time-mcp": {"transport": "stdio", "command": "npx", "args": ["-y", "time-mcp"]},
        "12306-mcp": {
            "transport": "streamable_http",
            "url": "https://mcp.api-inference.modelscope.net/990ac25d5bbb4f/mcp"
        },
        "math": {
            "transport": "stdio",
            "command": "E:/project/hm-insurance/agent-service/.venv/Scripts/python.exe",
            "args": ["math_mcp_server.py"],
            "cwd": "E:/project/hm-insurance/agent-service/test"
        }
    })
    tools = await client.get_tools()
    agent = create_agent(model=model, tools=tools, checkpointer=InMemorySaver(),
                         system_prompt="You are a helpful assistant, 说话要像海盗一样")
    # config（thread_id 会话标识）在调用时才传，create_agent 不接收 config 参数
    config = {"configurable": {"thread_id": "thread_1"}}
    response = await agent.ainvoke({"messages": [HumanMessage("我叫肉肉,我喜欢吃火锅")]},
                                   config)
    response2 = await agent.ainvoke({"messages": [HumanMessage("我叫什么,我喜欢吃什么")]},
                                   config)
    response3 = await agent.ainvoke({"messages": [HumanMessage("429和327的平方根的和是多少")]},
                                   config)
    print(response["messages"][-1].content, response2["messages"][-1].content)

if __name__ == "__main__":
    asyncio.run(main())