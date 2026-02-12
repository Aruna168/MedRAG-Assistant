from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.llms import Ollama

def get_qa_pipeline():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectordb = Chroma(persist_directory="chroma_store", embedding_function=embeddings)

    retriever = vectordb.as_retriever(search_kwargs={"k": 3})
    llm = Ollama(model="mistral")  # You can replace with llama3, etc.

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        return_source_documents=True
    )
    return qa_chain

def query_rag(user_input: str):
    qa_chain = get_qa_pipeline()
    response = qa_chain(user_input)
    print("\n🧠 Answer:", response["result"])
    print("\n📚 Sources:")
    for doc in response["source_documents"]:
        print("-", doc.metadata.get("source", "unknown"))
