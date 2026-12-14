
import os  #Reads environment variables, including API keys.

from langchain_mistralai import ChatMistralAI   #Connects our application to the Mistral LLM.
from langchain_core.prompts import ChatPromptTemplate   #Creates structured prompts for the LLM.
from langchain_core.output_parsers import StrOutputParser    #Converts the LLM response into a normal Python string.
from langchain_text_splitters import RecursiveCharacterTextSplitter    #Splits long transcripts into smaller chunks.
from langchain_core.runnables import RunnablePassthrough, RunnableLambda  #Passes input through a LangChain pipeline without changing it.;Uses a custom Python function inside a LangChain pipeline.



def get_llm():  #Defines a function to create and return our Mistral LLM connection.
    api_key = os.getenv("MISTRAL_API_KEY")   #Reads the Mistral API key from the environment variables.

    if not api_key:
        raise ValueError("MISTRAL_API_KEY is missing.")

    return ChatMistralAI(   #Creates a connection to the Mistral model.
        model="mistral-small-latest",   #model: Specifies which LLM to use
        mistral_api_key=api_key,   #mistral_api_key: Authenticates our application.
        temperature=0.3      # temperature=0.3: Controls the randomness of the generated response. A lower value generally produces more predictable responses.
    )


'''
Why do we need this function?
Imagine a meeting recording is 2 hours long. After transcription, we may get a very large amount of text.
Sending the entire transcript to the LLM at once may exceed its context limit.
So, we divide the transcript into smaller text chunks.'''

def split_transcript(transcript: str) -> list:  #Receives the complete transcript as a string.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=3000,   #Each text chunk can contain approximately 3,000 characters.
        chunk_overlap=200  #Keeps approximately 200 characters from the previous chunk in the next chunk.
                           #why?To preserve context between chunks and reduce the chance of losing information at chunk boundaries.
    )

    return splitter.split_text(transcript) #Splits the complete transcript into smaller text chunks and returns them as a list.


'''The summarize() function takes a complete meeting transcript, divides it into smaller chunks, sends each chunk to the Mistral LLM, 
and gets an individual summary for each chunk.'''

def summarize(transcript: str) -> str:  #Receives the complete transcript as a string and returns a summarized version of it.
    llm = get_llm()   #Creates a connection to the Mistral LLM using the get_llm() function.

    map_prompt = ChatPromptTemplate.from_messages([  #creates instructions for the LLM
        ("system", "Summarize this portion of a meeting transcript concisely."),
        ("human", "{text}")
    ])

    map_chain = map_prompt | llm | StrOutputParser()  #connects three components, map_prompt → prepares the prompt.llm → generates the summary.StrOutputParser() → extracts the response as a string.

    chunks = split_transcript(transcript) #splits the transcript into smaller chunks.

    chunk_summaries = [   #stores all the individual summaries in a list.
        map_chain.invoke({"text": chunk})
        for chunk in chunks
    ]


    combined = "\n\n".join(chunk_summaries)  #Now we have individual summaries. Our next task is to combine them into one final meeting summary.

    combined_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an expert meeting summarizer. Combine these partial summaries "
            "into one final professional meeting summary in bullet points."
        ),
        ("human", "{text}")
    ])

    combined_chain = (
        RunnablePassthrough()
        | RunnableLambda(lambda x: {"text": x})
        | combined_prompt
        | llm
        | StrOutputParser()
    )

    return combined_chain.invoke(combined)


def generate_title(transcript: str) -> str:    #The purpose of this function is to generate a short, professional title for the meeting based on its transcript.
    llm = get_llm()

    title_chain = (
        RunnablePassthrough()
        | RunnableLambda(lambda x: {"text": x})
        | ChatPromptTemplate.from_messages([
            (
                "system",
                "Based on the meeting transcript, generate a short professional meeting title "
                "(max 8 words). Only return the title, nothing else."
            ),
            ("human", "{text}")
        ])
        | llm
        | StrOutputParser()
    )

    return title_chain.invoke(transcript[:2000])
































# from langchain_mistralai import ChatMistralAI
# from langchain_core.prompts import ChatPromptTemplate
# from langchain_core.output_parsers import StrOutputParser
# from langchain_text_splitters import RecursiveCharacterTextSplitter 
# from langchain_core.runnables import RunnablePassthrough, RunnableLambda

# import os 

# def get_llm():
#     return ChatMistralAI(model = "mistral-small-latest", mistral_api_key = os.getenv("MISTRAL_API_KEY"),temperature=0.3)


# def split_transcript(transcript: str) -> list:
#     splitter = RecursiveCharacterTextSplitter(
#         chunk_size = 3000,
#         chunk_overlap = 200
#     )

#     return splitter.split_text(transcript)

# def summarize(transcript : str) -> str:
#     llm = get_llm()

#     map_prompt = ChatPromptTemplate.from_messages(
#         [
#         ("system", "Summarize this portion of a meeting transcript concisely."),
#         ("human", "{text}"),
#     ]
#     )

#     map_chain = map_prompt | llm | StrOutputParser()

#     chunks = split_transcript(transcript)

#     chunk_summaries = [map_chain.invoke({"text" : chunk}) for chunk in chunks]

#     combined = "\n\n".join(chunk_summaries)

#     combined_prompt = ChatPromptTemplate.from_messages(
#         [
#         (
#             "system",
#             "You are an expert meeting summarizer. Combine these partial summaries "
#             "into one final professional meeting summary in bullet points.",
#         ),
#         ("human", "{text}"),
#     ]
#     )

#     combined_chain = (
#         RunnablePassthrough() | RunnableLambda(lambda x:{"text":x}) | combined_prompt | llm | StrOutputParser()
#     )

#     return combined_chain.invoke(combined)

# def generate_title(transcipt : str) -> str:
#     llm = get_llm()

    

#     title_chain = (
#         RunnablePassthrough() | RunnableLambda(lambda x:{"text":x}) | 
#         ChatPromptTemplate.from_messages([
#              (
#                 "system",
#                 "Based on the meeting transcript, generate a short professional meeting title "
#                 "(max 8 words). Only return the title, nothing else.",
#             ),
#             ("human", "{text}"),
#         ])
#         | llm
#         |StrOutputParser()
#     )

#     return title_chain.invoke(transcipt[:2000])