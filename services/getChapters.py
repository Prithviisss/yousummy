from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.output_parsers import StrOutputParser
from utils import chunkingConfig, clean_json_string
import json
from dotenv import load_dotenv

load_dotenv()

def prepare_text(transcript_array):
    return "\n".join([f"[{item['timestamp']}] {item['text']}" for item in transcript_array])

def generate_chapters(transcript_array):
    full_text = prepare_text(transcript_array)
    chunk_size, chunk_overlap = chunkingConfig(full_text)

    docs = [Document(page_content=full_text)]
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(docs)

    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash")
    parser = StrOutputParser()

    all_chapters = []

    for chunk in chunks:
        prompt = f"""
You are a helpful assistant that generates YouTube-style chapters for a podcast.
Given a chunk of a podcast transcript, identify key topics and create chapters.

Return only a JSON array, valid and parseable.

Transcript chunk:
{chunk.page_content}
"""
        response = llm.invoke(prompt)
        try:
            cleaned_response = clean_json_string(response)
            chunk_chapters = json.loads(cleaned_response)
            if isinstance(chunk_chapters, list):
                all_chapters.extend(chunk_chapters)
        except json.JSONDecodeError as e:
            print(f"JSON parse error: {e}\nResponse: {response[:200]}...")
    return all_chapters
