from states.state import Agent_state
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
import os

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("API_KEY"),
)


def end_node(state: Agent_state) -> Agent_state:
    messages = state.get("messages", [])
    user_query = state["user_details"]["query"]

    if not state.get("proceed", True):

        prompt = [
            SystemMessage(
                content="""
                        You are a content-creation assistant.

                        The user's query is NOT directly related to content creation.
                        Your job is NOT to answer the query directly.

                        Instead:
                        - Politely explain that you focus on content creation and creator growth
                        - Then smartly reframe the user's query into a RELEVANT content-creation angle
                        - Suggest what kind of content they could create related to their query
                        - Keep the response short, friendly, and helpful

                        DO NOT answer the factual question itself.
                """
            ),
            HumanMessage(content=user_query),
        ]

        response = model.invoke(prompt)

        messages.append(HumanMessage(content=user_query))
        messages.append(AIMessage(content=response.content))

        return {
            **state,
            "result": response.content,
            "messages": messages,
        }

    messages.append(HumanMessage(content=user_query))
    messages.append(AIMessage(content=state["result"]))

    return {
        **state,
        "messages": messages,
    }
