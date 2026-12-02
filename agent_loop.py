import os
import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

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
    return "Unknown"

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
            "description": "Get the current temperature (in Celsius) for a location.",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"]
            }
        }
    }
]

# --- The Agent Loop with Guardrails ---
def run_agent_loop(user_prompt: str, max_iterations: int = 5):
    print(f"\nUser: {user_prompt}")
    
    messages = [
        {"role": "system", "content": "You are a helpful assistant. Use tools when necessary."},
        {"role": "user", "content": user_prompt}
    ]
    
    for iteration in range(max_iterations):
        print(f"\n[Iteration {iteration + 1}] Thinking...")
        
        response = client.chat.completions.create(
            model="openrouter/free",
            messages=messages,
            tools=tools,
            tool_choice="auto"
        )
        
        response_message = response.choices[0].message
        tool_calls = response_message.tool_calls
        
        # If no tools are called, the agent is done thinking. Return the final answer.
        if not tool_calls:
            print(f"AI Final Answer: {response_message.content}")
            return response_message.content
            
        # If there ARE tools, execute them
        print(f"🤖 AI wants to use {len(tool_calls)} tool(s).")
        messages.append(response_message) # Add assistant's tool request to history
        
        for tool_call in tool_calls:
            function_name = tool_call.function.name
            function_args = json.loads(tool_call.function.arguments)
            
            print(f"   -> Calling {function_name} with {function_args}")
            
            if function_name == "calculate":
                result = calculate(function_args.get("expression"))
            elif function_name == "get_weather":
                result = get_weather(function_args.get("location"))
            else:
                result = "Unknown tool"
                
            print(f"   -> Result: {result}")
            
            # Add the tool result to history
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": function_name,
                "content": result
            })
            
    # Guardrail triggered!
    print(f"\n⚠️ AGENT STOPPED: Reached maximum iterations ({max_iterations}) without a final answer.")
    return "Error: Agent exceeded maximum thinking steps."

if __name__ == "__main__":
    # Test 1: A complex math problem that requires the tool
    run_agent_loop("What is the square root of 144, multiplied by 10?")
    
    # Test 2: A multi-step problem requiring TWO tools
    run_agent_loop("What is the temperature in London? Multiply that number by 2.")