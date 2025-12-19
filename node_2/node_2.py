from states.state import Agent_state
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    AIMessage,
    AIMessageChunk,
)
from pydantic import BaseModel, Field
import asyncio
import os
from dotenv import load_dotenv

load_dotenv()

secret_key = os.getenv("API_KEY")


# ------------- pydantic output format --------


class OutputFormat(BaseModel):
    result: str = Field(
        description="Result of the user query with simple and precise manner"
    )


# ------------ model initialization ----------

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=secret_key,
)


# ----------- tool initialization ------------
search_tool = DuckDuckGoSearchRun(region="us-en")

# ------------ structured model ---------------

# structured_model = model.with_structured_output(OutputFormat)


# -------------- node function -------------
def node_2(state: Agent_state) -> Agent_state:
    user_query = state["user_details"]["query"]

    # 1️⃣ Call tool
    search_result = search_tool.run(user_query)

    # 2️⃣ Build prompt (NO memory mutation)
    messages = [
        SystemMessage(
            content=f"""
                You are an expert Social Media Content Strategist.

                Below are recent web search results:
                ---------------------
                {search_result}
                ---------------------

                Generate EXACTLY 3 trend-driven content ideas.

                Rules:
                - Niche: {state['user_details']['neiche']}
                - Platform: {state['user_details']['platform']}
                - 1–2 lines per idea
                - Numbered list only
                - No explanations
            """
        ),
        HumanMessage(content=user_query),
    ]

    # 3️⃣ Generate response (no streaming here)
    response = model.invoke(messages)

    return {
        **state,
        "result": response.content,
        "node_result": {
            "source": "duckduckgo",
        },
    }
