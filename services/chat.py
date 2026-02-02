from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain.prompts import PromptTemplate
from langchain.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from utils import chunkingConfig
from dotenv import load_dotenv

load_dotenv()

vector_store = None
main_chain = None

def format_docs(documents):
    return "\n\n".join(doc.page_content for doc in documents)

def update_vector_store(transcript):
    global vector_store, main_chain

    docs = [Document(page_content=transcript)]
    chunk_size, chunk_overlap = chunkingConfig(transcript)
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(docs)

    embedding = ChatGoogleGenerativeAI(model="models/embedding-001")  # Use embedding here if needed
    vector_store = FAISS.from_documents(chunks, embedding)
    retriever = vector_store.as_retriever()

    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash")
    prompt = PromptTemplate.from_template("""
    You are a helpful AI assistant. Answer the question strictly based ONLY on the transcript context.

    CONTEXT:
    -----------------
    {context}
    -----------------

    QUESTION: {question}

    Answer:
    """)

    parser = StrOutputParser()

    parallel_chain = RunnableParallel({
        'context': retriever | RunnableLambda(format_docs),
        'question': RunnablePassthrough()
    })

    main_chain = parallel_chain | prompt | llm | parser

def ask_question(question):
    if main_chain is None:
        raise ValueError("Vector store not initialized.")
    return main_chain.invoke(question)
