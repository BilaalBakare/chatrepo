from git_context.pipeline.orchestrator import run_pipeline
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate

async def build_context(url: str):
    async for event in run_pipeline(url, token_budget=100000):
        kind, data = event["event"], event["data"]
        if kind == "error":
            raise RuntimeError(data["message"])
        if kind == "complete":
            return data["content"], data["stats"]
    raise RuntimeError("pipeline ended without a result")