##load -> split -> embeddings ->> tools -> sys  prompt -> llm -> ui

from dotenv import load_dotenv
load_dotenv()

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader,PyPDFDirectoryLoader
from langchain_ollama import OllamaEmbeddings
from langchain.tools import tool
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langchain_chroma import Chroma
from langgraph.checkpoint.memory import InMemorySaver
import streamlit as st

if "messages" not in st.session_state:
    st.session_state.messages = []
    
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False

if "agent" not in st.session_state:
    st.session_state.agent = None


def process_docs(path):

    #loading
    loader = PyPDFLoader("../data/file1.pdf")
    docs = loader.load()

    #splitting 
    splitter = RecursiveCharacterTextSplitter(chunk_size = 300,chunk_overlap = 100)
    docs = splitter.split_documents(docs)

    #embeddings
    embeddings = OllamaEmbeddings(model = "nomic-embed-text")
    vector_store = Chroma.from_documents(
        embedding=embeddings,
        documents=docs
    )
    st.session_state.vector_store = vector_store
    @tool
    def retrieve_context(query:str):
        """Retrieve infornmation from the uplaoded documents"""
        content = ""    
        data = vector_store.similarity_search(query=query,k=4)

        for doc in data:
            content += doc.page_content + "\n"

        return content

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
        tools = [retrieve_context],
        system_prompt=system_prompt,
        checkpointer = InMemorySaver()
    )
    st.session_state.agent = agent
    st.session_state.document_uploaded = True





#before iuplaoding the docs
if not st.session_state.document_uploaded:
    uploaded = st.file_uploader(label = "UPLOAD YOUR PDF TO SCAN",type = ["pdf"],accept_multiple_files=True)
    if uploaded:
        st.spinner("Processing.....")
        path = "./doc_files/"    
        for file in uploaded:
            with open(path + file.name,"wb")as f:
                f.write(file.getvalue())


        process_docs(path)
        st.rerun()

#after uplaoding the docs

if st.session_state.document_uploaded and st.session_state.agent: 

    for message in st.session_state.messages:
        role =  message.get("role")  
        content =  message.get("content")
        st.chat_message(role).markdown(content)  

    query = st.chat_input("ASK ANYTHING RELATED TO THE DOCS")
    if query:
        st.session_state.messages.append({"role":"user","content":query})
        st.chat_message("user").markdown(query)
        response = st.session_state.agent.invoke(
            {"messages":[{"role":"user","content":query}]},
            {"configurable":{"thread_id":112415208}}
        )

        ans = response["messages"][-1].content
        st.session_state.messages.append({"role":"ai","content":ans})
        st.chat_message("ai").markdown(ans)