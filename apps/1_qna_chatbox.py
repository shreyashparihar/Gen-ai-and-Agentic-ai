import streamlit as st

from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
llm = ChatGroq(model = "llama-3.3-70b-versatile")

st.title("ASK BUDDY CHATBOX - AI CHATBOX")
st.markdown("AI CHAT BOX - POWERED BY GROQ AI")

if "messages" not in st.session_state:
    st.session_state.messages = []

for messages in st.session_state.messages:
    role = messages["role"]                 
    conetnt = messages["content"]           
    st.chat_message(role).markdown(conetnt)


query = st.chat_input("Ask Anything`")
if query:
    st.session_state.messages.append({"role":"user" , "content": query})   
    st.chat_message("user").markdown(query)
    res = llm.invoke(query)
    st.chat_message("ai").markdown(res.content)
    st.session_state.messages.append({"role":"ai" , "content": res.content})  



#not only for this project but for all projects :- 
#   TIPS AND TRICKS
    #streamlits function of session state stores memory u can implement it via using:-
    # 
    # if "message" not in st.session_state.messages()  
    # # st.session_state.messages = memorysaver()        (to storre memory uk)

    #will also have similar function to store hostory :-
    # st.session_state.histpry = []   (just below .messages wala)

    #and then after the query just append both querry n ans to history via:-
    #st.session_state.history.append({"role":"user","conetnt":questions})
    #st.session_state.history.append({"role":"ai","conetnt":answer})


    #AND THEN D THIS H=TO DISPALY HISTORY :-
    # for messages in st.session_state.messages:
    # role = messages["role"]                 
    # conetnt = messages["content"]           
    # st.chat_message(role).markdown(conetnt)