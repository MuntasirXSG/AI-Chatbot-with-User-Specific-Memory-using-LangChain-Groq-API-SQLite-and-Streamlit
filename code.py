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
from dotenv import load_dotenv
import os 
load_dotenv()
def get_session_history(id):
    return SQLChatMessageHistory(id,"sqlite:///chathistory.db")

llm = ChatGroq(groq_api_key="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", model_name="meta-llama/llama-4-scout-17b-16e-instruct")


system = SystemMessagePromptTemplate.from_template("You are helfpul assistant")
human =  HumanMessagePromptTemplate.from_template("{input}")
messages= [system, MessagesPlaceholder(variable_name='history'), human]

prompt = ChatPromptTemplate(messages=messages)




chain = prompt|llm|StrOutputParser()
runnable_with_history = RunnableWithMessageHistory(chain,get_session_history,input_messages_key='input',history_messages_key='history')



def chat(session_id, input):
    output = runnable_with_history.invoke(
        {'input': input},
        config={'configurable': {'session_id': session_id}}
    )

    return output

