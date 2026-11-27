import os
from dotenv import load_dotenv
from openai import OpenAI

# 1. Load the secret key from .env
load_dotenv()

# 2. Initialize the client for OpenRouter
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

def ask_llm(prompt: str):
    print(f"\nUser: {prompt}")
    
    response = client.chat.completions.create(
        # Free model on OpenRouter
        model="openrouter/free",
        messages=[
            {"role": "system", "content": "You are a concise, helpful AI engineer."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.7
    )
    
    answer = response.choices[0].message.content
    print(f"AI: {answer}")

if __name__ == "__main__":
    ask_llm("Explain the difference between a list and a tuple in Python in one sentence.")