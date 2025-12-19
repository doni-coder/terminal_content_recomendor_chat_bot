from states.state import Agent_state
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from typing import Literal
import os
from dotenv import load_dotenv

load_dotenv()

secret_key = os.getenv("API_KEY")


class OutputFormat(BaseModel):
    condition: bool = Field(
        ...,
        description="Condition for the user query — whether a tool call is needed or not.",
    )


model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=secret_key,
)


def node_1(state: Agent_state) -> Agent_state:
    structured_model = model.with_structured_output(
        schema=OutputFormat.model_json_schema(),
        method="json_schema",
    )

    user_query = state["user_details"]["query"]

    messages = [
        SystemMessage(
            content="""
You are a tool-decision agent.

Decide whether answering the user's query requires
calling an external tool (like web search).

Rules:
- If the query needs current trends, latest data, statistics, or real-time info → condition = True
- If the query can be answered using general knowledge or reasoning → condition = False

Return ONLY:
OutputFormat(condition=bool)
"""
        ),
        HumanMessage(content=user_query),
    ]

    response = structured_model.invoke(messages)

    return {
        **state,
        "tool_call": response["condition"],
        "node_result": {"tool_call_needed": response["condition"]},
    }
