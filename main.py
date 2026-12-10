
import os
import warnings

warnings.filterwarnings("ignore")

from dotenv import load_dotenv

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_qdrant import QdrantVectorStore

from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# --------------------------------------------------
# 1. LOAD ENVIRONMENT VARIABLES
# --------------------------------------------------

load_dotenv()

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

PDF_PATH = os.path.join(
    PROJECT_DIR,
    "document_loader",
    "MIS Complete Notes.pdf"
)


# --------------------------------------------------
# 2. BUILD RAG APPLICATION
# --------------------------------------------------

def build_rag_app():

    if not os.path.isfile(PDF_PATH):
        raise FileNotFoundError(
            f"MIS notes PDF not found: {PDF_PATH}"
        )

    api_key = (
        os.getenv("NVIDIA_API_KEY")
        or os.getenv("NVDIA_API_KEY")
    )

    if not api_key:
        raise RuntimeError(
            "NVIDIA_API_KEY is missing from environment variables."
        )

    print("Loading MIS notes...")

    documents = PyPDFLoader(PDF_PATH).load()

    print(f"Loaded {len(documents)} PDF pages.")

    # Split PDF into smaller chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=120,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = text_splitter.split_documents(documents)

    print(f"Created {len(chunks)} text chunks.")

    # Create embeddings
    embeddings = FastEmbedEmbeddings()

    # Create in-memory Qdrant database
    client = QdrantClient(location=":memory:")

    client.create_collection(
        collection_name="mis_notes",
        vectors_config=VectorParams(
            size=384,
            distance=Distance.COSINE
        )
    )

    # Create vector store
    vectorstore = QdrantVectorStore(
        client=client,
        collection_name="mis_notes",
        embedding=embeddings
    )

    # Store PDF chunks
    vectorstore.add_documents(chunks)

    print("MIS notes indexed successfully.")

    # Initialize NVIDIA model
    llm = ChatNVIDIA(
        model=os.getenv(
            "NVIDIA_MODEL",
            "nvidia/nemotron-3.5-lightning-30b-a3b"
        ),
        nvidia_api_key=api_key,
        temperature=0.2,
        max_completion_tokens=2500
    )

    # Create retriever
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 5}
    )

    # Create prompt
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an expert tutor for Management "
            "Information Systems (MIS). "
            "Answer the user's question using ONLY the "
            "information in the provided MIS notes context. "
            "Explain clearly, use headings or numbered steps "
            "when appropriate, and preserve the terminology "
            "used in the notes.\n"
            "Do not add facts that are not supported by the "
            "context. If the notes do not contain enough "
            "information to answer, say exactly: "
            "'I cannot find this information in the MIS notes.'"
            "\n\nMIS NOTES CONTEXT:\n{context}"
        ),
        ("human", "{question}")
    ])

    # Build RAG chain
    rag_chain = prompt | llm | StrOutputParser()

    return rag_chain, retriever


# --------------------------------------------------
# 3. QUERY RAG FUNCTION
# --------------------------------------------------

def query_rag(question: str, rag_chain, retriever):

    print("\n" + "=" * 60)
    print(f"Query: {question}")
    print("=" * 60)

    # Retrieve relevant documents
    retrieved_docs = retriever.invoke(question)

    print(
        f"\nRetrieved {len(retrieved_docs)} "
        "relevant context chunk(s):"
    )

    for i, doc in enumerate(retrieved_docs, start=1):

        raw_page = doc.metadata.get("page")

        page_num = (
            raw_page + 1
            if isinstance(raw_page, int)
            else "Unknown"
        )

        preview = (
            doc.page_content.strip()
            .replace("\n", " ")
            .encode("ascii", errors="replace")
            .decode("ascii")[:150]
        )

        print(f"[{i}] Page {page_num}: {preview}...")

    # Prepare context
    context = "\n\n".join(
        f"[Page "
        f"{doc.metadata.get('page', 0) + 1 if isinstance(doc.metadata.get('page'), int) else 'Unknown'}"
        f"]\n{doc.page_content}"
        for doc in retrieved_docs
    )

    # Generate answer
    print("\nGenerating MIS answer...")

    response = rag_chain.invoke({
        "context": context,
        "question": question
    })

    print("\nAnswer:")
    print(response)

    print("=" * 60)

    return response


# --------------------------------------------------
# 4. CREATE FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="MIS Notes RAG Application",
    description="Ask questions from MIS PDF notes using RAG.",
    version="1.0.0"
)


# Store RAG components for reuse within this instance
rag_chain = None
retriever = None


# Request model
class QuestionRequest(BaseModel):

    question: str


# --------------------------------------------------
# 5. HOME ENDPOINT
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "MIS Notes RAG API is running!",
        "status": "success",
        "docs": "/docs"
    }


# --------------------------------------------------
# 6. HEALTH CHECK ENDPOINT
# --------------------------------------------------

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "application": "MIS Notes RAG"
    }


# --------------------------------------------------
# 7. ASK QUESTION ENDPOINT
# --------------------------------------------------

@app.post("/ask")
def ask_question(request: QuestionRequest):

    global rag_chain, retriever

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Please enter a question."
        )

    try:

        # Initialize RAG system when first needed
        if rag_chain is None or retriever is None:

            print("Initializing RAG application...")

            rag_chain, retriever = build_rag_app()

        # Get answer
        answer = query_rag(
            question,
            rag_chain,
            retriever
        )

        return {
            "status": "success",
            "question": question,
            "answer": answer
        }

    except Exception as e:

        print(f"RAG API error: {str(e)}")

        raise HTTPException(
            status_code=500,
            detail="Unable to process your question. Check the deployment logs."
        )
