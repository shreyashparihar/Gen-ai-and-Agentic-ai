from dotenv import load_dotenv
load_dotenv()
from langchain_groq import ChatGroq
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver

llm = ChatGroq(model = "llama-3.3-70b-versatile")
search = GoogleSerperAPIWrapper()

agent = create_agent(
    model = llm,
    tools = [search.run],
    system_prompt= "you r a ai who can search anything on google",
    checkpointer = MemorySaver()
)

while(True):
    question = input("User :")
    if(question.lower() in ["exit","bye"]):
        print("BYIEIEIEIS")
        break

    res = agent.invoke(
        {"messages":[{"role":"user","content":question}]},
        {"configurable":{"thread_id":"sdk12345"}},
    )

    print(res["messages"][-1].content)