
'''"The main purpose of the RAG engine is to answer users' questions based on the meeting transcript.
 It retrieves relevant information from the vector database and uses the Mistral LLM to generate answers.'''

import os
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from core.vector_store import build_vector_store, load_vector_store, get_retriever

def get_llm():
    return ChatMistralAI(
        model="mistral-small-latest",
        mistral_api_key=os.getenv("MISTRAL_API_KEY"),
        temperature=0.3,
    )

def format_docs(docs):   #combines the retrieved document contents into readable text.
    return "\n\n".join([doc.page_content for doc in docs])

def build_rag_chain(transcript:str):  #This function receives the complete meeting transcript as input.

    vector_store = build_vector_store(transcript)   #It sends the transcript to the vector store function.,That function creates a searchable vector database from the transcript.

    retriever = get_retriever(vector_store, k = 4)   #It creates a retriever using the vector store.,Here, k=4 means the retriever will return up to 4 relevant document chunks for a question.

    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages(     #This creates instructions for the Mistral LLM.

        [(
            "system",
            """You are an expert meeting assistant. Answer the user's question 
based ONLY on the meeting transcript context provided below.

If the answer is not found in the context, say: 
"I could not find this information in the meeting transcript."

Always be concise and precise. If quoting someone, mention it clearly.

Context from meeting transcript:
{context}""",     #{context} receives the relevant information retrieved from the vector database
        ),
        ("human", "{question}"),
    ]
    )

    #full LCEL Rag pipeline 

    rag_chain = (

        {"context" : retriever | RunnableLambda(format_docs),
         "question": RunnablePassthrough()
         }
         |prompt|llm|StrOutputParser() #1. prompt combines the retrieved context and user's question.,2. llm sends the prompt to Mistral and generates an answer.,
            #3. StrOutputParser extracts the answer from the LLM's output.
    )
    return rag_chain


def load_rag_chain():
    vector_store = load_vector_store()
    retriever = get_retriever(vector_store, k=4)

    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are an expert meeting assistant. Answer the user's question 
based ONLY on the meeting transcript context provided below.

If the answer is not found in the context, say: 
"I could not find this information in the meeting transcript."

Always be concise and precise. If quoting someone, mention it clearly.

Context from meeting transcript:
{context}""",
        ),
        ("human", "{question}"),
    ])

    rag_chain = (
        {
            "context":  retriever| RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


def ask_question(rag_chain, question:str) -> str:
    print(f"Question : {question}")
    answer = rag_chain.invoke(question)
    print(f"answer :{answer}")
    return answer




'''User Question
     |
     v
Retriever searches Vector DB
     |
     v
Retrieves relevant chunks
     |
     v
format_docs() formats context
     |
     v
Prompt combines context + question
     |
     v
Mistral LLM generates answer
     |
     v
StrOutputParser returns text'''


''' I implemented a RAG (Retrieval-Augmented Generation) pipeline to answer users' questions based on meeting transcripts.

First, the complete meeting transcript is converted into embeddings and stored in a ChromaDB vector store. When a user asks a question, the retriever searches the vector database and retrieves up to four relevant chunks.

Next, the retrieved information is formatted and passed to the Mistral LLM along with the user's question using a LangChain prompt template.

The Mistral LLM generates an answer based only on the retrieved meeting context. Finally, the StrOutputParser converts the response into a normal text string.

This approach helps users ask questions about meetings and get relevant answers without manually searching the entire transcript.'''