from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph,START,END
from typing import Annotated,List
from pydantic import BaseModel
from langgraph.graph.message import add_messages

llm = ChatGroq(model = "openai/gpt-oss-20b")

class chatstate(BaseModel):
    messages:Annotated[list,add_messages]

def app(state:chatstate) -> chatstate:
    res = llm.invoke(state.messages)
    return {"messages": [ res]}

memory = InMemorySaver()

graph = StateGraph(chatstate)
graph.add_node("chatbox",app)
graph.add_edge(START,"chatbox")
graph.add_edge("chatbox",END)
graph = graph.compile(checkpointer=memory)


while(True):
    query = input("ASK ANYTHING")

    if query.lower in ["bye","tata"]:
        print("see you tatatatas")
        break


    res = graph.invoke(
        {"messages":[{"role":"user","content":query}]},
        {"configurable":{"thread_id":12345}}
    )

    print(res["messages"][-1].content)