from states.state import Agent_state
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from pydantic import BaseModel, Field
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
# gemini-2.5-flash
model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=secret_key,
)

# ------------ structured model ---------------

# structured_model = model.with_structured_output(OutputFormat)


# -------------- node function -------------
def node_3(state: Agent_state) -> Agent_state:
    user_query = state["user_details"]["query"]
    past_messages = state.get("messages", [])

    messages = past_messages + [
        SystemMessage(
            content=f"""
You are a Content Strategist assistant.

Rules:
- Stay strictly within content creation.
- Use conversation history to maintain continuity.
- If asked about previous ideas, summarize them.
- If asked for ideas, give EXACTLY 3 numbered ideas.
- Keep answers short, practical, and engaging.

Context:
- Niche: {state['user_details']['neiche']}
- Platform: {state['user_details']['platform']}
"""
        ),
        HumanMessage(content=user_query),
    ]

    response = model.invoke(messages)

    return {
        **state,
        "result": response.content,
        "node_result": {"type": "non_tool_response"},
    }
