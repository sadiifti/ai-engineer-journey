import streamlit as st
import requests

# The URL of your FastAPI backend
API_URL = "https://ai-engineer-journey-1.onrender.com"

st.set_page_config(page_title="Chat with your PDF", page_icon="📄")
st.title("📄 Chat with your PDF")
st.markdown("Upload a PDF document and ask questions about it using AI.")

# Sidebar for uploading
with st.sidebar:
    st.header("Upload Document")
    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")
    
    if st.button("Process PDF"):
        if uploaded_file is not None:
            with st.spinner("Processing PDF... This might take a minute."):
                # Send the file to FastAPI
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                response = requests.post(f"{API_URL}/upload", files=files)
                
                if response.status_code == 200:
                    st.success("PDF successfully processed! You can now chat.")
                else:
                    st.error(f"Error: {response.json().get('detail', 'Unknown error')}")
        else:
            st.warning("Please upload a PDF first.")

# Main chat interface
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask a question about your PDF..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Call FastAPI /chat endpoint
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = requests.post(
                f"{API_URL}/chat", 
                json={"question": prompt}
            )
            
            if response.status_code == 200:
                answer = response.json()["answer"]
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
            else:
                st.error(f"Error: {response.json().get('detail', 'Unknown error')}")