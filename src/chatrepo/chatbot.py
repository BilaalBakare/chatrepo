import asyncio
import logging
import subprocess
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError

load_dotenv()

# ... your IgnoreUnsupportedSchemaKeyFilter class and the logger loop, unchanged ...

REPO_URL = "https://github.com/BilaalBakare/Findcrackeddevs"
REPO_NAME = "BilaalBakare/Findcrackeddevs"
ROOT = Path("/home/bbo/Documents/Code/projects/chatrepo/repo_sandbox/Findcrackeddevs")
WRITE_TOOLS = {"write_file", "edit_file", "create_directory", "move_file"}   # from memory: confirm below

SYSTEM_TEMPLATE = """..."""   # your prompt, with the two edits shown after this script


def clone_if_needed() -> None:
    if ROOT.exists():
        return
    ROOT.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(ROOT)], check=True)


async def main() -> None:
    clone_if_needed()

    model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
    client = MultiServerMCPClient({
        "filesystem": {
            "transport": "stdio",
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-filesystem", str(ROOT)],
        }
    })
    all_tools = await client.get_tools()
    print([(t.name, list(t.args)) for t in all_tools])       # confirm the real names, then delete this line
    tools = [t for t in all_tools if t.name not in WRITE_TOOLS]

    agent = create_agent(
        model=model,
        tools=tools,
        system_prompt=SYSTEM_TEMPLATE.format(repo=REPO_NAME, root=ROOT),
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "interactive_chat_1"}, "recursion_limit": 14}

    print("Chat started! Type 'quit' or 'exit' to stop.\n")
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if user_input.lower() in {"quit", "exit"}:
            print("Ending conversation.")
            break
        if not user_input:
            continue
        try:
            response = await agent.ainvoke(
                {"messages": [{"role": "user", "content": user_input}]}, config=config
            )
        except GraphRecursionError:
            print("Agent: I ran out of steps on that one. Try a narrower question.\n")
            continue
        print(f"Agent: {response['messages'][-1].text}\n")


if __name__ == "__main__":
    asyncio.run(main())