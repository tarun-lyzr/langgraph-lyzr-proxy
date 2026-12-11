"""Lyzr proxy client: one OpenAI-compatible LLM whose `model` is your Lyzr Agent ID."""
import os
 
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
 
load_dotenv()
 
llm = init_chat_model(
    os.environ["LYZR_AGENT_ID"],
    model_provider="openai",
    base_url="https://agent-prod.studio.lyzr.ai/v4",
    api_key=os.environ["LYZR_API_KEY"],
    temperature=0,
)