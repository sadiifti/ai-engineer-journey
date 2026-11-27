import os
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

# 1. Define the schema you want
class ExtractedData(BaseModel):
    name: str
    age: int
    skills: list[str]

def extract_json(text: str):
    print(f"\nRaw Text: {text}")
    
    response = client.beta.chat.completions.parse(
        model="openrouter/free", 
        messages=[
            {"role": "system", "content": "Extract the user's information from the text."},
            {"role": "user", "content": text}
        ],
        response_format=ExtractedData, # Force the schema here
    )
    
    # It returns a real Pydantic object!
    data = response.choices[0].message.parsed
    print(f"\nExtracted Name: {data.name} (Type: {type(data.name)})")
    print(f"Extracted Age: {data.age} (Type: {type(data.age)})")
    print(f"Extracted Skills: {data.skills}")

if __name__ == "__main__":
    sample_text = "Hi, my name is Sarah and I'm 24 years old. I know Python, FastAPI, and a bit of Docker."
    extract_json(sample_text)