from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI()

# Simulate an in-memory database
items_db = {
    1: {"name": "Laptop", "price": 999.99},
    2: {"name": "Mouse", "price": 29.99},
}

# Define the request body model, Pydantic will automatically validate
class ItemCreate(BaseModel):
    name: str
    price: float
    tax: float | None = None  # Optional field

# GET: Demonstrate path parameters and error handling
@app.get("/items/{item_id}")
async def read_item(item_id: int):
    # If the ID does not exist, actively throw an HTTPException
    if item_id not in items_db:
        raise HTTPException(status_code=404, detail="Item not found")
    return items_db[item_id]

# POST: Demonstrate request body validation
@app.post("/items/")
async def create_item(item: ItemCreate):
    # FastAPI has already validated the request body here; item is a validated object
    item_id = max(items_db.keys()) + 1 if items_db else 1
    # Use model_dump() to convert the Pydantic model to a dictionary (Pydantic v2 syntax)
    items_db[item_id] = item.model_dump()
    return {"id": item_id, **items_db[item_id]}