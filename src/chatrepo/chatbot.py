from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver
import subprocess

model = ChatGoogleGenerativeAI(model='gemini-3.5-flash-lite')

repo_url = "https://github.com/BilaalBakare/Findcrackeddevs"
target_folder = "../../repo_sandbox"

try:
    subprocess.run(["git", "clone", repo_url, target_folder], check=True)
    print(f"Successfully cloned into {target_folder}")
except subprocess.CalledProcessError as e:
    print(f"Failed to clone repository: {e}")


client = MultiServerMCPClient(
        {
            "filesystem": {
            "transport": "stdio",
            "command": "npx",
            "args": ["-y", "--read-only", "@modelcontextprotocol/server-filesystem", "/home/bbo/Documents/Code/projects/chatrepo/repo_sandbox"]
            }
        }
    )

tools = await client.get_tools()

agent = create_agent(
    model = model,
    tools = tools,
    system_prompt = SYSTEM_PROMPT,
    checkpointer = InMemorySaver()
)