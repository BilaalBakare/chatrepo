from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver

import subprocess

repo_url = "https://github.com/BilaalBakare/Findcrackeddevs"
target_folder = "../../repo_sandbox"

try:
    subprocess.run(["git", "clone", repo_url, target_folder], check=True)
    print(f"Successfully cloned into {target_folder}")
except subprocess.CalledProcessError as e:
    print(f"Failed to clone repository: {e}")
