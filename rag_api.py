import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware


load_dotenv()

app = FastAPI(title="Chat with PDF API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

llm_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

# Global variable to hold our vector database
vectorstore = None

class ChatRequest(BaseModel):
    question: str

class ChatResponse(BaseModel):
    answer: str

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    global vectorstore
    
    # 1. Save the uploaded file temporarily
    file_location = f"temp_{file.filename}"
    with open(file_location, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    try:
        # 2. Load and split the PDF
        loader = PyPDFLoader(file_location)
        documents = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_documents(documents)
        
        # 3. Create embeddings and store in ChromaDB
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        vectorstore = Chroma.from_documents(chunks, embeddings)
        
        # 4. Clean up the temp file
        os.remove(file_location)
        
        return {"message": f"Successfully processed {file.filename}. You can now ask questions!"}
    except Exception as e:
        os.remove(file_location)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat", response_model=ChatResponse)
async def chat_with_pdf(request: ChatRequest):
    global vectorstore
    
    if vectorstore is None:
        raise HTTPException(status_code=400, detail="Please upload a PDF first.")
        
    # 1. Retrieve context
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    relevant_docs = retriever.invoke(request.question)
    context_text = "\n\n".join([doc.page_content for doc in relevant_docs])
    
    # 2. Generate answer
    prompt = f"""
    You are a helpful assistant. Use the following context to answer the user's question.
    If the answer is not in the context, say "I don't know based on the document."
    
    Context:
    {context_text}
    
    Question: {request.question}
    """
    
    response = llm_client.chat.completions.create(
        model="openrouter/free",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0
    )
    
    return ChatResponse(answer=response.choices[0].message.content)