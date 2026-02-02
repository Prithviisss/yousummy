from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate

load_dotenv()

# Prompt setup
prompt = [
    ("system", """
        You are an advanced AI that summarizes content in a structured format.
        Extract main topics and key points.
    """),
    ("human", "**Text to Summarize:**\n{transcript}\n\n**Output:**")
]

prompt_template = ChatPromptTemplate.from_messages(prompt)
model = ChatGoogleGenerativeAI(model="gemini-2.0-flash")

def sumTranscript(transcript):
    # Directly invoke the model and get string output
    return prompt_template | model
    # Or just call:
    # return (prompt_template | model).invoke({"transcript": transcript})
