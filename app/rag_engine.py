from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
import os

class RAGEngine:
    def __init__(self, persist_directory="chroma_store"):
        self.persist_directory = persist_directory
        self.vectorstore = None
        self.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    def load_documents(self, pdf_path):
        """Load and split the PDF into chunks"""
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"❌ PDF not found: {pdf_path}")

        loader = PyPDFLoader(pdf_path)
        documents = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        self.docs = text_splitter.split_documents(documents)
        print(f"✅ Loaded and split {len(self.docs)} document chunks.")

    def build_vectorstore(self):
        """Create or update the Chroma vector database"""
        if not hasattr(self, 'docs'):
            raise ValueError("❌ No documents loaded. Run load_documents() first.")

        self.vectorstore = Chroma.from_documents(
            self.docs,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )
        self.vectorstore.persist()
        print(f"✅ Vector store created at '{self.persist_directory}'.")

    def load_vectorstore(self):
        """Load the existing vectorstore"""
        self.vectorstore = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings
        )
        print("✅ Loaded existing vectorstore successfully.")
