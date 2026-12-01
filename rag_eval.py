import os
from dotenv import load_dotenv
from openai import OpenAI
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
import json

load_dotenv()

# Initialize LLM
llm_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

# 1. Load and process document
loader = TextLoader("company_policy.txt")
documents = loader.load()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
chunks = text_splitter.split_documents(documents)

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# 2. Define a Golden Dataset (Questions + Ground Truth)
# In reality, this comes from human experts.
test_cases = [
    {
        "question": "How many vacation days do I get?",
        "ground_truth": "20 days of paid vacation per year."
    },
    {
        "question": "Can I get a refund for a digital download?",
        "ground_truth": "No, refunds are only processed for physical products."
    },
    {
        "question": "Where is the IT department located?",
        "ground_truth": "Paris, France."
    }
]

# 3. Helper function to ask the RAG pipeline
def get_rag_response(question):
    relevant_docs = retriever.invoke(question)
    context_text = "\n\n".join([doc.page_content for doc in relevant_docs])
    
    prompt = f"""
    You are a helpful assistant. Use the following context to answer the user's question.
    If the answer is not in the context, say "I don't know based on the provided documents."
    
    Context:
    {context_text}
    
    Question: {question}
    """
    
    response = llm_client.chat.completions.create(
        model="openrouter/free",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0
    )
    return context_text, response.choices[0].message.content

# 4. LLM-as-a-Judge Function
def evaluate_faithfulness(context, answer):
    judge_prompt = f"""
    You are an AI judge evaluating a RAG system.
    Your job is to determine if the AI's Answer is strictly based on the provided Context.
    
    Context: {context}
    AI's Answer: {answer}
    
    If the Answer contains outside knowledge NOT found in the Context, it is "Hallucinated".
    If the Answer is fully supported by the Context, it is "Faithful".
    
    Respond ONLY with a JSON object in this format:
    {{"score": 1 or 0, "reason": "Brief explanation"}}
    (1 = Faithful, 0 = Hallucinated)
    """
    
    response = llm_client.chat.completions.create(
        model="openrouter/free",
        messages=[{"role": "user", "content": judge_prompt}],
        temperature=0.0,
        # Force JSON output
        response_format={"type": "json_object"} 
    )
    
    try:
        return json.loads(response.choices[0].message.content)
    except:
        return {"score": 0, "reason": "Judge failed to return valid JSON"}

# 5. Run the Evaluation Loop
print("🚀 Starting RAG Evaluation...\n")
total_score = 0

for case in test_cases:
    q = case["question"]
    print(f"Q: {q}")
    
    # Get RAG output
    context, answer = get_rag_response(q)
    print(f"AI Answer: {answer.strip()}")
    
    # Evaluate
    eval_result = evaluate_faithfulness(context, answer)
    score = eval_result.get("score", 0)
    reason = eval_result.get("reason", "")
    
    print(f"Judge Score: {'✅ 1 (Faithful)' if score == 1 else '❌ 0 (Hallucinated)'}")
    print(f"Reason: {reason}\n")
    print("-" * 50)
    
    total_score += score

# Calculate final metric
accuracy = (total_score / len(test_cases)) * 100
print(f"\n📊 FINAL FAITHFULNESS SCORE: {accuracy}%")