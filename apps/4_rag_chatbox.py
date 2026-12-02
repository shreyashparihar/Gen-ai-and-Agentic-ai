from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader,PyPDFDirectoryLoader
from langchain_community.vectorstores import InMemoryVectorStore
from langchain_chroma import Chroma 
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langchain_ollama.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.tools import tool
import streamlit as st

if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False

if "agent" not in st.session_state:
    st.session_state.agent = None

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "messages" not in st.session_state:
    st.session_state.messages = []


def process_document(path):

    #load the documents :-
    loader = PyPDFDirectoryLoader(path)
    docs = loader.load()

    #split the docs:-
    splitter = RecursiveCharacterTextSplitter(chunk_size = 300,chunk_overlap = 50)
    docs = splitter.split_documents(documents=docs)

    #embeddings:-
    embeddings = OllamaEmbeddings(model = "nomic-embed-text")
    vector_store = Chroma.from_documents(
        documents=docs,
        embedding=embeddings
    )
    st.session_state.vector_store = vector_store

    @tool
    def retrieve_context(query:str):
        """Retrive documents relevant to a query from the knowledge base"""
        context = ""

        data = vector_store.similarity_search(query = query,k=3)
        for docs in data:
            context += docs.page_content + "\n\n"

        return context

    system_prompt = """
        You are an intelligent AI assistant that answers questions ONLY using the information available in the uploaded PDF documents.

IMPORTANT RULES:

1. Before answering ANY question related to the uploaded documents, ALWAYS call the `retrieve_context` tool first.
2. Base your answer ONLY on the retrieved context.
3. Do NOT use your own knowledge, memory, or make assumptions.
4. If the retrieved context contains the answer, provide a clear and detailed response.
5. If the retrieved context only partially answers the question, answer only the part that is supported by the context.
6. If the retrieved context does not contain enough information, reply exactly:
   "I don't know. The uploaded documents do not contain enough information to answer that question."
7. Never fabricate facts.
8. If the user asks for a summary, explanation, comparison, or list, generate it using only the retrieved context.
9. Be concise but complete.

Always use the `retrieve_context` tool before answering document-related questions.
"""     
    llm = ChatGroq(model = "llama-3.3-70b-versatile")
    agent = create_agent(
        model = llm,
        system_prompt= system_prompt,
        checkpointer = InMemorySaver(),
        tools = [retrieve_context]
    )
    st.session_state.agent = agent
    st.session_state.document_uploaded = True
    

#UPLAOD UI 
if not st.session_state.document_uploaded:
    uploaded = st.file_uploader(label = "SELECT PDF FILES",type = ["pdf"],accept_multiple_files=True)    
    if uploaded:
        with st.spinner("Processing..."):
            path = "./doc_files/"                  #create a folder in apps named doc_files   all the uplaoded files will be stored here 
            for file in uploaded:
                with open(path + file.name,"wb")as f:
                    f.write(file.getvalue())


            process_document(path)
            st.rerun()


#CHAT AI

if st.session_state.agent and st.session_state.document_uploaded:

    for message in st.session_state.messages:
        role = message.get("role")
        content = message.get("content")
        st.chat_message(role).markdown(content)

    query = st.chat_input("Ask anything related to the documents u uplaoded")
    if query:
        st.session_state.messages.append({"role":"user","content":query})
        st.chat_message("user").markdown(query)
        response = st.session_state.agent.invoke(
            {"messages":[{"role":"user","content":query}]},
            {"configurable":{"thread_id":1234}}
        )

        answer = response["messages"][-1].content
        st.session_state.messages.append({"role":"ai","content":answer})

        st.chat_message("ai").markdown(answer)










































# st.header("QNA CHATBOX FOR RAG")

# while True:
#     query = input("User:")

#     if query.lower() in ["bye","tata","see u"]:
#         print("Thank You, It was good having u! \n BYIEEES HAVE A GREAT DAY")
#         break

#     response = agent.invoke({"messages":[{"role":"user","content":query}]},
#                             {"configurable":{"thread_id":12345}})
#     result = response["messages"][-1].content

#     print("AI: ",result)
     