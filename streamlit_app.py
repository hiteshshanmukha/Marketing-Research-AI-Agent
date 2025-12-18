import streamlit as st
import requests
from dotenv import load_dotenv
import os

load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Marketing Research AI Agent",
    page_icon="📊",
    layout="wide"
)

# Initialize session state for query
if 'query' not in st.session_state:
    st.session_state.query = ""

# Title
st.title("Marketing Research AI Agent")
st.markdown("Ask questions about Meta Ads vs Google Ads budgeting and marketing strategies")

# Sidebar
with st.sidebar:
    st.header("About")
    st.markdown("""
    This AI agent uses:
    - **Vector DB**: ChromaDB for local knowledge
    - **Web Search**: Tavily for real-time data
    - **LLM**: Google Gemini
    - **Embeddings**: HuggingFace
    """)
    
    st.markdown("---")
    st.markdown("**API Status**")
    
    # Check API status
    try:
        response = requests.get("http://localhost:8000/", timeout=5)
        if response.status_code == 200:
            st.success("Backend: Online")
        else:
            st.error("Backend: Error")
    except:
        st.error("Backend: Offline")
        st.info("Run: python main.py")

# Example questions (moved before input field)
st.subheader("Example Questions")

example_questions = [
    "What is the average CPC for Meta Ads?",
    "How should I allocate budget between Meta and Google Ads?",
    "What are the best practices for testing ad campaigns?",
    "When should I use Meta Ads vs Google Ads?"
]

cols = st.columns(2)
for idx, example in enumerate(example_questions):
    with cols[idx % 2]:
        if st.button(example, key=f"example_{idx}", use_container_width=True):
            st.session_state.query = example

st.markdown("---")

# Main interface
query = st.text_input(
    "Enter your question:",
    value=st.session_state.query,
    placeholder="What is the average CPC for Meta Ads?",
    key="query_input"
)

# Update session state if user types
if query != st.session_state.query:
    st.session_state.query = query

if st.button("Ask Question", type="primary", use_container_width=True):
    if not st.session_state.query:
        st.warning("Please enter a question")
    else:
        with st.spinner("Processing your question..."):
            try:
                # Call the API
                response = requests.post(
                    "http://localhost:8000/run-agent",
                    json={"query": st.session_state.query},
                    timeout=60
                )
                
                if response.status_code == 200:
                    result = response.json()
                    
                    # Display source information
                    st.subheader("Source Information")
                    source_type = result.get("source_type", "unknown")
                    
                    if source_type == "chroma":
                        st.info("Information retrieved from: Local Knowledge Base (ChromaDB)")
                    elif source_type == "web_search":
                        st.info("Information retrieved from: Web Search (Tavily)")
                    elif source_type == "both":
                        st.info("Information retrieved from: Local Knowledge Base + Web Search")
                    else:
                        st.warning("Source: Unknown")
                    
                    # Display retrieved context
                    st.subheader("Retrieved Context")
                    documents = result.get("documents", [])
                    
                    if documents:
                        for idx, doc in enumerate(documents, 1):
                            source_label = doc.get('source', 'Unknown')
                            if source_label == 'knowledge_base':
                                source_label = 'Local Knowledge Base'
                            with st.expander(f"Document {idx} - {source_label}"):
                                st.markdown(doc.get("content", "No content"))
                    else:
                        st.warning("No relevant documents found")
                    
                    # Display answer
                    st.subheader("Answer")
                    st.markdown("---")
                    answer = result.get("answer", "No answer generated")
                    st.markdown(answer)
                    
                    # Display metadata
                    st.markdown("---")
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Documents Retrieved", result.get("num_documents", 0))
                    with col2:
                        st.metric("Answer Length", len(answer))
                    
                else:
                    st.error(f"Error: {response.status_code}")
                    st.json(response.json())
                    
            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to backend. Make sure the API is running (python main.py)")
            except requests.exceptions.Timeout:
                st.error("Request timed out. The question might be too complex.")
            except Exception as e:
                st.error(f"An error occurred: {str(e)}")