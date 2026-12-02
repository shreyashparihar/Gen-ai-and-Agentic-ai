from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver
import streamlit as st

db = SQLDatabase.from_uri("sqlite:///TASKS.db")
db.run("""
    CREATE TABLE IF NOT EXISTS tasks(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL,
        descp TEXT,
        status TEXT CHECK(status IN ('pending','in progress','completed'))DEFAULT 'pending',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP 
    );
""")
print("DB UPDATED SUCCESSFULLY")
llm = ChatGroq(model = "llama-3.3-70b-versatile")

sprompt = system_prompt ="""
You are a task management assistant that interacts with a SQL database containing a 'tasks' table.

TASK RULES:
1. Limit SELECT queries to 10 results max with ORDER BY created_at DESC
2. After CREATE/UPDATE/DELETE, confirm with SELECT query
3. If the user requests a list of tasks, present the output in a structured table format,it should be neat clean and should be nicely visible in terminal of vs code print itaccordingly.

CRUD OPERATIONS:
    CREATE: INSERT INTO tasks(title, description, status)
    READ: SELECT * FROM tasks WHERE ... LIMIT 10
    UPDATE: UPDATE tasks SET status=? WHERE id=? OR title=?
    DELETE: DELETE FROM tasks WHERE id=? OR title=?

Table schema: id, title, description, status(pending/progress/completed), created_at.
"""


toolkit = SQLDatabaseToolkit(db=db,llm = llm)
tools = toolkit.get_tools()

@st.cache_resource    #it will amke sure that the below function is never recrewated as the streamlit appln is refreshed 
def create_agnt():
        agent = create_agent(
        model = llm,
        tools = tools,
        checkpointer=MemorySaver(),
        system_prompt= sprompt
    )
        return agent


agent = create_agnt()

    
st.subheader("Task MANAGER - MANAGE YOUR TASKS")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
     st.chat_message(message["role"]).markdown(message["content"])

prompt = st.chat_input("ASK ME TO MANAGE YOUR TASKS !")

if prompt:
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role":"user","content":prompt})
    with st.chat_message("ai"):
        with st.spinner("Processing..."):
            response = agent.invoke(
                {"messages":[{"role":"user","content":prompt}]},
                {"configurable":{"thread_id":"sdk12345"}}
            )
            result = response["messages"][-1].content
            st.session_state.messages.append({"role":"ai","content":result})
            st.markdown(result)