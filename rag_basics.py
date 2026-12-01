import os
from dotenv import load_dotenv
from openai import OpenAI
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

# Initialize the LLM client (OpenRouter)
llm_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

# 1. LOAD the document
loader = TextLoader("company_policy.txt")
documents = loader.load()

# 2. SPLIT the document into chunks
# Chunk size 100 characters, 20 overlap (so we don't cut sentences in half)
text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
chunks = text_splitter.split_documents(documents)
print(f"Split document into {len(chunks)} chunks.")

# 3. EMBED and STORE in Vector DB (Chroma)
# We use a free local embedding model
print("Creating embeddings and storing in ChromaDB (this might take a few seconds)...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma.from_documents(chunks, embeddings)

# 4. The RAG Function
def ask_rag(question: str):
    print(f"\nUser: {question}")
    
    # A. RETRIEVE: Find the 2 most relevant chunks
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
    relevant_docs = retriever.invoke(question)
    
    # B. AUGMENT: Combine the chunks into a single context string
    context_text = "\n\n".join([doc.page_content for doc in relevant_docs])
    print(f"--- Retrieved Context ---\n{context_text}\n-------------------------")
    
    # C. GENERATE: Ask the LLM using the context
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
        temperature=0.0 # Low temperature for factual accuracy
    )
    
    print(f"AI: {response.choices[0].message.content}")

if __name__ == "__main__":
    # Test questions
    ask_rag("How many vacation days do I get?")
    print("\n" + "="*50 + "\n")
    ask_rag("Can I get a refund for a digital download?")
    print("\n" + "="*50 + "\n")
    ask_rag("What is the capital of France?") # Should say "I don't know"