import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from langchain_unstructured import UnstructuredLoader
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.tools import tool
from langchain.agents import create_agent

PROJECT_ROOTS = {
    "fastapi": Path("data/fastapi"),
    "pydantic": Path("data/pydantic"),
}

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

persist_directory = "./chroma_db"
is_new_store = not os.path.exists(persist_directory)

vector_store = Chroma(
    collection_name="docs",
    embedding_function=embeddings,
    persist_directory=persist_directory,
)

if is_new_store:
    markdown_paths = [
        str(p)
        for root in PROJECT_ROOTS.values()
        for p in root.rglob("*.md")
    ]
    docs = UnstructuredLoader(file_path=markdown_paths, chunking_strategy="by_title").load()

    for doc in docs:
        file_path = Path(doc.metadata["source"])
        for project, root in PROJECT_ROOTS.items():
            try:
                rel = file_path.relative_to(root)
            except ValueError:
                continue
            doc.metadata={"project":project, "source": str(rel)}
    vector_store.add_documents(docs)

