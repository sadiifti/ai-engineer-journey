import logging
import time
import json
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# 1. Configure the Logger
# We want to log to both the console and a file
logger = logging.getLogger("LLMOps")
logger.setLevel(logging.INFO)

# Console handler
console_handler = logging.StreamHandler()
console_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))

# File handler (saves to llm_traces.log)
file_handler = logging.FileHandler("llm_traces.log")
file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))

logger.addHandler(console_handler)
logger.addHandler(file_handler)

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

def tracked_llm_call(prompt: str):
    logger.info(f"Starting LLM call for prompt: '{prompt[:30]}...'")
    
    start_time = time.time()
    
    try:
        response = client.chat.completions.create(
            model="openrouter/free",
            messages=[{"role": "user", "content": prompt}]
        )
        
        end_time = time.time()
        latency = round(end_time - start_time, 2)
        
        # Extract metrics
        usage = response.usage
        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0
        total_tokens = usage.total_tokens if usage else 0
        
        # Create a trace log dictionary
        trace_data = {
            "status": "success",
            "latency_seconds": latency,
            "model": response.model,
            "tokens": {
                "prompt": prompt_tokens,
                "completion": completion_tokens,
                "total": total_tokens
            }
        }
        
        logger.info(f"LLM Call Successful: {json.dumps(trace_data)}")
        
        # Cost estimation (Example: assume $0.50 per 1M tokens for a paid model)
        # We use this to show how you'd calculate costs.
        estimated_cost = (total_tokens / 1000000) * 0.50
        logger.info(f"Estimated Cost: ${estimated_cost:.6f}")
        
        return response.choices[0].message.content
        
    except Exception as e:
        end_time = time.time()
        latency = round(end_time - start_time, 2)
        logger.error(f"LLM Call Failed after {latency}s. Error: {str(e)}")
        return "Sorry, the AI service is currently unavailable."

if __name__ == "__main__":
    print("--- Test 1: Successful Call ---")
    answer = tracked_llm_call("Write a haiku about Python programming.")
    print(f"Answer: {answer}\n")
    
    print("--- Test 2: Failed Call (Invalid API Key) ---")
    # Temporarily break the API key to test the error logger
    os.environ["OPENROUTER_API_KEY"] = "sk-or-v1-invalid-key"
    tracked_llm_call("This should fail.")