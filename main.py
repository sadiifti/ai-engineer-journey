from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
from dotenv import load_dotenv
from openai import OpenAI

# Load the API key
load_dotenv()

app = FastAPI()

# Initialize the OpenRouter client
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

# --- Existing In-Memory DB Code ---
items_db = {
    1: {"name": "Laptop", "price": 999.99},
    2: {"name": "Mouse", "price": 29.99},
}

class ItemCreate(BaseModel):
    name: str
    price: float
    tax: float | None = None

@app.get("/items/{item_id}")
async def read_item(item_id: int):
    if item_id not in items_db:
        raise HTTPException(status_code=404, detail="Item not found")
    return items_db[item_id]

@app.post("/items/")
async def create_item(item: ItemCreate):
    item_id = max(items_db.keys()) + 1 if items_db else 1
    items_db[item_id] = item.model_dump()
    return {"id": item_id, **items_db[item_id]}

# --- NEW: AI Endpoint ---

class ChatRequest(BaseModel):
    prompt: str

class ChatResponse(BaseModel):
    response: str

@app.post("/chat", response_model=ChatResponse)
async def chat_with_ai(request: ChatRequest):
    try:
        # Call the LLM
        response = client.chat.completions.create(
            model="openrouter/free",
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": request.prompt}
            ],
            temperature=0.7
        )
        
        # Extract text
        ai_text = response.choices[0].message.content
        return ChatResponse(response=ai_text)
        
    except Exception as e:
        # Catch LLM errors and return a 500 status
        raise HTTPException(status_code=500, detail=str(e))