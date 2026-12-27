import re
import glob
import time

from dotenv import load_dotenv
from langchain_cohere import CohereEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

load_dotenv()  # loads COHERE_API_KEY from .env

DATA_DIR = "data"
DB_DIR = "chroma_store"
BATCH_SIZE = 250  # Cohere trial keys allow 100K tokens/min; 250 chunks is roughly 62K


# 1. LOAD ---- read each transcript, throw away the VTT timestamps
def load_transcripts():

    docs = []
    for path in sorted(glob.glob(f"{DATA_DIR}/*.vtt")):
        lines = []
        for line in open(path):
            line = line.strip()
            if not line or line == "WEBVTT" or "-->" in line:
                continue
            lines.append(line)
        text = " ".join(lines)

        session = re.search(r"Session[ _]*(\d+)", path).group(1)

        docs.append(Document(page_content=text, metadata={"session": session}))

    return docs


# 2. BUILD ---- chunk, embed once, and keep it on disk so we don't re-embed
def load_store():
    embeddings = CohereEmbeddings(model="embed-v4.0")

    store = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)

    docs = load_transcripts()

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
    ).split_documents(docs)

    # resume from what is already stored, so a failed run never leaves a half-built index
    done = len(store.get(include=[])["ids"])
    for i in range(done, len(chunks), BATCH_SIZE):
        if i > done:
            time.sleep(60)
        store.add_documents(chunks[i : i + BATCH_SIZE])
        print(f"indexed {min(i + BATCH_SIZE, len(chunks))}/{len(chunks)} chunks", flush=True)

    return store


def build_retriever():
    return load_store().as_retriever(search_kwargs={"k": 5})


# 3. TRY IT ---- python src/retriever.py
if __name__ == "__main__":

    retriever = build_retriever()

    results = retriever.invoke("what is RAG?")
    
    for r in results:
        print(f"[Session {r.metadata['session']}] {r.page_content[:150]}...\n")