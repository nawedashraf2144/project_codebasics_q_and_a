import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import CSVLoader
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import RetrievalQA
from langchain_google_genai import GoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings


# Project paths and environment
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

CSV_FILE = BASE_DIR / "codebasics_faqs.csv"
VECTORDB_PATH = BASE_DIR / "faiss_index"

api_key = os.getenv("GOOGLE_API_KEY", "").strip()
if not api_key or api_key.lower() in {
    "your api key here",
    "your_api_key_here",
    "paste_your_new_gemini_api_key_here",
}:
    raise ValueError(
        "A real GOOGLE_API_KEY is required. Add it to the .env file "
        "in the same folder as main.py. Do not use a placeholder."
    )

# Gemini: temperature is omitted because Gemini 2.5 Flash uses fixed
# sampling defaults through this integration.
llm = GoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key,
)

# Local sentence-transformer embeddings; first run downloads the model.
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)


def create_vector_db():
    """Read the supplied FAQ CSV and create/update the local FAISS index."""
    if not CSV_FILE.exists():
        raise FileNotFoundError(f"FAQ CSV not found: {CSV_FILE}")

    # The uploaded Codebasics CSV is Windows-1252 encoded.
    loader = CSVLoader(
        file_path=str(CSV_FILE),
        source_column="prompt",
        encoding="cp1252",
    )
    documents = loader.load()

    if not documents:
        raise ValueError("The FAQ CSV contains no records.")

    # Keep each FAQ's prompt and response together in the indexed text.
    vectordb = FAISS.from_documents(documents, embeddings)
    vectordb.save_local(str(VECTORDB_PATH))
    return f"Knowledgebase created successfully from {len(documents)} FAQ records."


def get_qa_chain():
    """Load FAISS and return the retrieval-based question-answer chain."""
    index_file = VECTORDB_PATH / "index.faiss"
    if not index_file.exists():
        raise FileNotFoundError(
            "FAISS index not found. Click 'Create Knowledgebase' first."
        )

    vectordb = FAISS.load_local(
        str(VECTORDB_PATH),
        embeddings,
        allow_dangerous_deserialization=True,
    )

    retriever = vectordb.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="""You are a helpful Codebasics FAQ assistant.

Answer the user's question using only the FAQ context below.
Use the original FAQ response wording as much as possible.
If the context contains more than one FAQ that answers different
parts of the question, combine the relevant answers clearly.
Do not invent guarantees, policies, or details.
If the answer is not in the context, say: "I don't know."

FAQ CONTEXT:
{context}

QUESTION:
{question}

ANSWER:""",
    )

    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        input_key="query",
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt},
    )


if __name__ == "__main__":
    try:
        print(create_vector_db())
        qa_chain = get_qa_chain()
        result = qa_chain.invoke(
            {"query": "What is the duration of this bootcamp? Do you provide a job guarantee?"}
        )
        print("\nANSWER:\n", result["result"])
        print("\nSOURCES:")
        for doc in result["source_documents"]:
            print("-", doc.page_content)
    except Exception as exc:
        print(f"\nERROR: {exc}")

    print(chain("Do you have javascript course?"))
