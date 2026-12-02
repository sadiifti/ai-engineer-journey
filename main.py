from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

app = FastAPI()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

# --- Tools ---
def calculate(expression: str):
    try:
        return str(eval(expression, {"__builtins__": None}, {}))
    except Exception as e:
        return f"Error: {str(e)}"

def get_weather(location: str):
    if "london" in location.lower(): return "15"
    if "paris" in location.lower(): return "22"
    return "Error: Location not found."

tools = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Perform mathematical calculations.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current temperature for a location.",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"]
            }
        }
    }
]

# --- Models ---
class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    reply: str

# --- Endpoint ---
@app.post("/agent", response_model=ChatResponse)
async def chat_with_agent(request: ChatRequest):
    messages = [
        {"role": "system", "content": "You are a helpful assistant. Use tools when necessary."},
        {"role": "user", "content": request.message}
    ]
    
    # Max 5 iterations to prevent infinite loops
    for _ in range(5):
        try:
            response = client.chat.completions.create(
                model="openrouter/free",
                messages=messages,
                tools=tools,
                tool_choice="auto"
            )
            response_message = response.choices[0].message
            
            # If no tools are called, return the final answer
            if not response_message.tool_calls:
                return ChatResponse(reply=response_message.content)
            
            # Execute tools
            messages.append(response_message)
            for tool_call in response_message.tool_calls:
                function_name = tool_call.function.name
                function_args = json.loads(tool_call.function.arguments)
                
                if function_name == "calculate":
                    result = calculate(function_args.get("expression"))
                elif function_name == "get_weather":
                    result = get_weather(function_args.get("location"))
                else:
                    result = "Unknown tool"
                    
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": function_name,
                    "content": result
                })
                
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
            
    return ChatResponse(reply="Error: Agent exceeded maximum thinking steps.")