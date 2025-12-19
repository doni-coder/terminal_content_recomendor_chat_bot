from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.mongodb import MongoDBSaver
from pymongo import MongoClient
from states.state import Agent_state
from conditional_node.condition import (
    conditional_node,
    check_query_for_proceed_or_not,
    check_query,
)
from node_1.node_1 import node_1
from node_2.node_2 import node_2
from node_3.node_3 import node_3
from end_node.end_node import end_node
import os
from dotenv import load_dotenv

load_dotenv()

def build_graph():
    client = MongoClient(os.getenv("DB_URI"))
    checkpointer = MongoDBSaver(client, db_name="langgraph_memory")

    graph = StateGraph(Agent_state)

    graph.add_node("check_query", check_query, stream=False)
    graph.add_node("node_1", node_1)
    graph.add_node("node_2", node_2)
    graph.add_node("node_3", node_3)
    graph.add_node("end_node", end_node)

    graph.add_edge(START, "check_query")
    graph.add_conditional_edges("check_query", check_query_for_proceed_or_not)
    graph.add_conditional_edges("node_1", conditional_node)
    graph.add_edge("node_2", "end_node")
    graph.add_edge("node_3", "end_node")
    graph.add_edge("end_node", END)

    return graph.compile(checkpointer=checkpointer), checkpointer
