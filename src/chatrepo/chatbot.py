from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver
import subprocess
import logging

class IgnoreUnsupportedSchemaKeyFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return "is not supported in schema, ignoring" not in record.getMessage()


schema_filter = IgnoreUnsupportedSchemaKeyFilter()

for logger_name in (
    "",
    "langchain_google_genai",
    "langchain_google_genai._function_utils",
    "langchain_google_vertexai",
    "langchain_google_vertexai.functions_utils",
):
    logging.getLogger(logger_name).addFilter(schema_filter)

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

config = {"configurable": {"thread_id": "interactive_chat_1"}}

print("Chat started! Type 'quit' or 'exit' to stop.\n")

while True:
    user_input = input("You: ")
    if user_input.lower() in ["quit", "exit"]:
        print("Ending conversation.")
        break
        
    response = await agent.ainvoke(
        {"messages": [{"role": "user", "content": user_input}]},
        config=config
    )
    
    print(f"Agent: {response['messages'][-1].content[0]['text']}\n")