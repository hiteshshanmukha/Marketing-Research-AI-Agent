from typing import List, TypedDict, Literal
from dotenv import load_dotenv
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END
from pydantic import BaseModel, Field
import os

load_dotenv()

# --- STATE DEFINITION ---
class GraphState(TypedDict):
    question: str
    documents: List[Document]
    generation: str
    source: str  # "chroma", "web_search", or "both"
    web_results: List[dict]

# --- INITIALIZATION ---
rate_limiter = InMemoryRateLimiter(
    requests_per_second=0.08, 
    check_every_n_seconds=0.1,
    max_bucket_size=5,
)

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    rate_limiter=rate_limiter,
    max_retries=5 # High retries helps survive the 50s wait time
)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# Initialize Tavily only if API key is present
web_search_tool = None
if os.getenv("TAVILY_API_KEY"):
    try:
        web_search_tool = TavilySearchResults(k=3)
        print("Tavily web search enabled")
    except:
        print("Tavily API key found but initialization failed")
else:
    print("Tavily API key not found - web search disabled")

# --- GRADING MODELS ---
class GradeDocuments(BaseModel):
    """Binary score for relevance check on retrieved documents."""
    binary_score: str = Field(description="Documents are relevant to the question, 'yes' or 'no'")

# --- NODES ---

def retrieve(state: GraphState) -> GraphState:
    """Retrieve documents from vector store."""
    print("---RETRIEVE FROM CHROMA---")
    question = state["question"]
    documents = retriever.invoke(question)
    print(f"Retrieved {len(documents)} documents from Chroma")
    
    return {
        "question": question,
        "documents": documents,
        "generation": state.get("generation", ""),
        "source": "chroma",
        "web_results": []
    }

def grade_documents(state: GraphState) -> GraphState:
    """Grade retrieved documents for relevance."""
    print("---GRADE DOCUMENTS---")
    question = state["question"]
    documents = state["documents"]
    
    if not documents:
        print("No documents to grade")
        return {**state, "source": "none"}
    
    # Grade each document
    grader_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a grader assessing relevance of a retrieved document to a user question."),
        ("human", "Retrieved document:\n\n{document}\n\nUser question: {question}\n\nIs this document relevant to the question? Answer 'yes' or 'no'.")
    ])
    
    structured_llm = llm.with_structured_output(GradeDocuments)
    
    filtered_docs = []
    for doc in documents:
        grade_result = structured_llm.invoke(
            grader_prompt.format_messages(document=doc.page_content, question=question)
        )
        if grade_result.binary_score.lower() == "yes":
            filtered_docs.append(doc)
    
    print(f"Graded: {len(filtered_docs)}/{len(documents)} documents are relevant")
    
    return {
        "question": question,
        "documents": filtered_docs,
        "generation": state.get("generation", ""),
        "source": state["source"],
        "web_results": state.get("web_results", [])
    }

def web_search(state: GraphState) -> GraphState:
    """Perform web search using Tavily."""
    print("---WEB SEARCH---")
    question = state["question"]
    
    if not web_search_tool:
        print("Web search not available (no Tavily API key)")
        return {
            **state,
            "web_results": [],
            "source": state.get("source", "none")
        }
    
    try:
        search_results = web_search_tool.invoke(question)
        print(f"Found {len(search_results)} web results")
        
        # Convert web results to documents
        web_docs = []
        web_results_list = []
        for result in search_results:
            content = result.get("content", "")
            url = result.get("url", "")
            if content:
                web_docs.append(Document(page_content=content, metadata={"source": url}))
                web_results_list.append({"content": content, "url": url})
        
        # Combine with existing documents
        existing_docs = state.get("documents", [])
        all_docs = existing_docs + web_docs
        
        source = "both" if existing_docs else "web_search"
        
        return {
            "question": question,
            "documents": all_docs,
            "generation": state.get("generation", ""),
            "source": source,
            "web_results": web_results_list
        }
    except Exception as e:
        print(f"Web search error: {e}")
        return {**state, "web_results": []}

def generate(state: GraphState) -> GraphState:
    """Generate answer based on retrieved documents."""
    print("---GENERATE ANSWER---")
    question = state["question"]
    documents = state["documents"]
    
    if not documents:
        generation = "I apologize, but I couldn't find any relevant information to answer your question."
        return {
            "question": question,
            "documents": documents,
            "generation": generation,
            "source": state.get("source", "none"),
            "web_results": state.get("web_results", [])
        }
    
    # Format context from documents
    context = "\n\n".join([doc.page_content for doc in documents])
    
    # Create prompt
    prompt = f"""You are a marketing research expert. Answer the question based on the following context.

Context:
{context}

Question: {question}

Provide a clear, concise, and informative answer based on the context above."""
    
    try:
        response = llm.invoke(prompt)
        
        # Handle Gemini response format
        if hasattr(response, 'content'):
            if isinstance(response.content, str):
                generation = response.content
            elif isinstance(response.content, list):
                generation = ""
                for block in response.content:
                    if isinstance(block, dict) and 'text' in block:
                        generation += block['text']
                    elif isinstance(block, str):
                        generation += block
                if not generation:
                    generation = str(response.content)
            else:
                generation = str(response.content)
        else:
            generation = str(response)
            
    except Exception as e:
        print(f"Error generating response: {e}")
        generation = f"Error generating response: {str(e)}"
    
    print(f"Generated answer (length: {len(generation)} chars)")
    
    return {
        "question": question,
        "documents": documents,
        "generation": generation,
        "source": state["source"],
        "web_results": state.get("web_results", [])
    }

def decide_to_generate(state: GraphState) -> Literal["web_search", "generate"]:
    """Decide whether to generate answer or do web search."""
    documents = state.get("documents", [])
    
    if documents:
        print("---DECISION: GENERATE---")
        return "generate"
    else:
        print("---DECISION: WEB SEARCH---")
        return "web_search"

# --- BUILD GRAPH ---
workflow = StateGraph(GraphState)

# Add nodes
workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("web_search", web_search)
workflow.add_node("generate", generate)

# Build graph
workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "grade_documents")
workflow.add_conditional_edges(
    "grade_documents",
    decide_to_generate,
    {
        "web_search": "web_search",
        "generate": "generate"
    }
)
workflow.add_edge("web_search", "generate")
workflow.add_edge("generate", END)

# Compile
app_agent = workflow.compile()

print("Agent graph compiled successfully!")