from dotenv import load_dotenv
load_dotenv()
from langchain_groq import ChatGroq
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain.agents import create_agent

llm = ChatGroq(model = "llama-3.3-70b-versatile")
search = GoogleSerperAPIWrapper()
agent = create_agent(
    model = llm,
    tools = [search.run],
    system_prompt= " you are a agent who can seacrh anything on google"
)

while(True):
    questions = input("user: ")
    if(questions.lower() in ["bye","exit"]):
        print("tatattas")
        break


    res = agent.invoke({"messages":[{"role":"user","content":questions}]})
    print(res["messages"][-1].content)
