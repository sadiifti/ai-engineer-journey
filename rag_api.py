import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.embeddings import Embeddings
from typing import List

load_dotenv()

app = FastAPI(title="Chat with PDF API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

# Custom Embeddings Class using OpenRouter API (No local torch needed!)
class OpenRouterEmbeddings(Embeddings):
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        response = client.embeddings.create(
            model="nvidia/nemotron-3.5-embed-1b:free", # <-- Use a current free model
            input=texts
        )
        return [data.embedding for data in response.data]

    def embed_query(self, text: str) -> List[float]:
        response = client.embeddings.create(
            model="nvidia/nemotron-3.5-embed-1b:free", # <-- Use a current free model
            input=[text]
        )
        return response.data[0].embedding

# Global variable
vectorstore = None

class ChatRequest(BaseModel):
    question: str

class ChatResponse(BaseModel):
    answer: str

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    global vectorstore
    
    file_location = f"temp_{file.filename}"
    with open(file_location, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    try:
        loader = PyPDFLoader(file_location)
        documents = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_documents(documents)
        
        # Use the lightweight API embeddings
        embeddings = OpenRouterEmbeddings()
        vectorstore = Chroma.from_documents(chunks, embeddings)
        
        os.remove(file_location)
        return {"message": f"Successfully processed {file.filename}."}
    except Exception as e:
        if os.path.exists(file_location):
            os.remove(file_location)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat", response_model=ChatResponse)
async def chat_with_pdf(request: ChatRequest):
    global vectorstore
    
    if vectorstore is None:
        raise HTTPException(status_code=400, detail="Please upload a PDF first.")
        
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    relevant_docs = retriever.invoke(request.question)
    context_text = "\n\n".join([doc.page_content for doc in relevant_docs])
    
    prompt = f"""
    You are a helpful assistant. Use the following context to answer the user's question.
    If the answer is not in the context, say "I don't know based on the document."
    
    Context:
    {context_text}
    
    Question: {request.question}
    """
    
    response = client.chat.completions.create(
        model="openrouter/free",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0
    )
    
    return ChatResponse(answer=response.choices[0].message.content)