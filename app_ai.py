import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import (
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
    ChatPromptTemplate,
    MessagesPlaceholder
)
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import SQLChatMessageHistory
import os

# Load environment variables
load_dotenv()

# --- Backend setup ---
def get_session_history(session_id):
    return SQLChatMessageHistory(session_id, "sqlite:///chathistory.db")

llm = ChatGroq(
    groq_api_key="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",
    model_name="meta-llama/llama-4-scout-17b-16e-instruct",
    streaming=True
)

system = SystemMessagePromptTemplate.from_template("You are a helpful assistant")
human = HumanMessagePromptTemplate.from_template("{input}")
messages = [system, MessagesPlaceholder(variable_name='history'), human]

prompt = ChatPromptTemplate(messages=messages)
chain = prompt | llm | StrOutputParser()
runnable_with_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key='input',
    history_messages_key='history'
)

# --- Streaming chat function ---
def chat_stream(session_id, input_text):
    response_container = st.empty()
    output_text = ""

    for chunk in runnable_with_history.stream(
        {'input': input_text},
        config={'configurable': {'session_id': session_id}}
    ):
        output_text += chunk
        response_container.markdown(f'''
            <div style="text-align: left; margin: 5px;">
                <span style="background-color:#E5E5EA; padding:10px; border-radius:12px; display:inline-block; max-width:70%;">
                {output_text}</span>
                <span style="font-size:32px;">🤖</span>
            </div>
        ''', unsafe_allow_html=True)

    return output_text

# --- Streamlit UI ---
st.set_page_config(page_title="Messenger Chatbot", page_icon="💬", layout="wide")
st.title("LangChain Groq Chatbot — Messenger Style")

# --- Session ID input ---
if 'session_id' not in st.session_state:
    st.session_state['session_id'] = ''

session_id_input = st.text_input("Enter Session ID:", value=st.session_state['session_id'])

# --- Clear History Button ---
if st.button("🗑️ Clear Chat History"):
    if session_id_input.strip():
        # Clear in-memory session messages
        st.session_state['messages'] = []
        # Clear database history
        get_session_history(session_id_input.strip()).clear()
        st.success("Chat history cleared!")
        st.rerun()

# --- If session ID is set ---
if session_id_input.strip():
    st.session_state['session_id'] = session_id_input.strip()
    session_id = st.session_state['session_id']

    # Load previous messages if not in session_state
    if 'messages' not in st.session_state:
        history_msgs = get_session_history(session_id).get_messages()
        st.session_state['messages'] = []
        for msg in history_msgs:
            role = getattr(msg, "type", None)
            if role is None:
                role = msg.__class__.__name__.lower()
            role_key = 'human' if 'human' in role else 'ai'
            st.session_state['messages'].append({'role': role_key, 'content': msg.content})

    # --- Inject CSS ---
    st.markdown("""
        <style>
        .fixed-input {
            position: fixed;
            bottom: 0;
            left: 0;
            width: 100%;
            background-color: white;
            padding: 10px 20px;
            box-shadow: 0 -2px 5px rgba(0,0,0,0.1);
            z-index: 999;
        }
        .chat-container {
            padding-bottom: 70px;
        }
        </style>
    """, unsafe_allow_html=True)

    # --- Chat container ---
    chat_container = st.container()
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)

    for msg in st.session_state['messages']:
        if msg['role'] == 'human':
            st.markdown(f'''
                <div style="text-align: right; margin: 5px;">
                    <span style="font-size:32px;">👤</span> 
                    <span style="background-color:#DCF8C6; padding:10px; border-radius:12px; display:inline-block; max-width:70%;">
                    {msg["content"]}</span>
                </div>
            ''', unsafe_allow_html=True)
        else:
            st.markdown(f'''
                <div style="text-align: left; margin: 5px;">
                    <span style="background-color:#E5E5EA; padding:10px; border-radius:12px; display:inline-block; max-width:70%;">
                    {msg["content"]}</span>
                    <span style="font-size:32px;">🤖</span>
                </div>
            ''', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)  # close chat container

    # --- Fixed input box ---
    with st.form(key="chat_form", clear_on_submit=True):
        user_input = st.text_input("", placeholder="Type your message here...")
        submit = st.form_submit_button(label="submit")

        if submit and user_input.strip():
            # Add human message
            st.session_state['messages'].append({'role': 'human', 'content': user_input.strip()})
            
            # Stream AI response
            ai_resp = chat_stream(session_id, user_input.strip())
            
            # Save AI response in session_state
            st.session_state['messages'].append({'role': 'ai', 'content': ai_resp})
            
            # Rerun to refresh UI
            st.rerun()

    st.markdown('<div class="fixed-input"></div>', unsafe_allow_html=True)

else:
    st.info("Please enter your Session ID to start chatting.")
