from states.state import Agent_state
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import Literal
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage
import os
from dotenv import load_dotenv

load_dotenv()

secret_key = os.getenv("API_KEY")


class OutputFormat(BaseModel):
    condition: bool = Field(
        ...,
        description="Condition for the user query — whether the query is indicate or related to only about content creation or not",
    )
    result: str = Field(description="final message for the condition")


model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=secret_key,
)


def conditional_node(state: Agent_state) -> Literal["node_2", "node_3"]:
    if state["tool_call"]:
        return "node_2"
    else:
        return "node_3"


def check_query_for_proceed_or_not(
    state: Agent_state,
) -> Literal["node_1", "end_node"]:
    return "node_1" if state["proceed"] else "end_node"


def check_query(state: Agent_state) -> Agent_state:
    structured_model = model.with_structured_output(
        schema=OutputFormat.model_json_schema(),
        method="json_schema",
    )

    user_query = state["user_details"]["query"]

    messages = [
        SystemMessage(
            content="""
You are an intent classifier.
Determine whether the user's query is related to CONTENT CREATION.

Return true if the query is about:
- content ideas
- scripts
- trends
- thumbnails
- reels
- videos
- creator growth

Return false for:
- general knowledge
- weather
- geography
- casual questions

Respond ONLY in:
OutputFormat(condition=bool)
"""
        ),
        HumanMessage(content=user_query),
    ]

    response = structured_model.invoke(messages)

    return {
        **state,
        "proceed": response["condition"],
        "node_result": {
            "intent": "content_creation",
            "proceed": response["condition"],
        },
    }
