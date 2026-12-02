import os
import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

# 1. Define the actual Python functions (The Tools)
def calculate(expression: str):
    try:
        # A very basic safe eval for math
        result = eval(expression, {"__builtins__": None}, {})
        return str(result)
    except Exception as e:
        return f"Error: {str(e)}"

def get_weather(location: str):
    # In a real app, you would call a weather API here.
    # We are mocking it for now.
    if "paris" in location.lower():
        return "22°C and sunny"
    elif "london" in location.lower():
        return "15°C and raining"
    else:
        return "Weather data not available for this location."

# 2. Describe the tools to the LLM (The JSON Schema)
tools = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Perform mathematical calculations. Use this for any math.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The math expression, e.g., '2 + 2' or '5 * 10'"
                    }
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a specific location.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city name, e.g., 'Paris' or 'London'"
                    }
                },
                "required": ["location"]
            }
        }
    }
]

# 3. The Agent Loop
def run_agent(user_prompt: str):
    print(f"\nUser: {user_prompt}")
    
    messages = [{"role": "user", "content": user_prompt}]
    
    # First LLM call: It decides if it needs a tool
    response = client.chat.completions.create(
        model="openrouter/free",
        messages=messages,
        tools=tools,
        tool_choice="auto" # Let the LLM decide
    )
    
    response_message = response.choices[0].message
    tool_calls = response_message.tool_calls
    
    # Check if the LLM decided to call a tool
    if tool_calls:
        print(f"🤖 AI wants to use a tool!")
        messages.append(response_message) # Append the assistant's tool request
        
        # Execute the tools
        for tool_call in tool_calls:
            function_name = tool_call.function.name
            function_args = json.loads(tool_call.function.arguments)
            
            print(f"   -> Calling tool: {function_name} with args: {function_args}")
            
            # Route to the correct Python function
            if function_name == "calculate":
                function_response = calculate(function_args.get("expression"))
            elif function_name == "get_weather":
                function_response = get_weather(function_args.get("location"))
            else:
                function_response = "Unknown tool"
                
            print(f"   -> Tool returned: {function_response}")
            
            # Append the tool result to the messages
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": function_name,
                "content": function_response
            })
            
        # Second LLM call: Give it the tool results so it can answer the user
        second_response = client.chat.completions.create(
            model="openrouter/free",
            messages=messages
        )
        print(f"AI: {second_response.choices[0].message.content}")
        
    else:
        # The LLM didn't need a tool
        print(f"AI: {response_message.content}")

if __name__ == "__main__":
    # Test 1: Math (Should trigger calculator)
    run_agent("What is 345 multiplied by 12?")
    
    # Test 2: Weather (Should trigger weather tool)
    run_agent("Do I need an umbrella in London today?")
    
    # Test 3: General knowledge (Should NOT trigger a tool)
    run_agent("Who wrote the book 1984?")