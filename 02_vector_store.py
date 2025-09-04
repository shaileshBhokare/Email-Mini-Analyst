from langchain_chroma import Chroma
from langchain_community.embeddings.sentence_transformer import SentenceTransformerEmbeddings
import pickle
from tqdm import tqdm
import os

# Configuration
CHUNKED_DATA_PATH = "./data/chunked_documents.pkl"
PERSIST_DIRECTORY = "./email_db"
BATCH_SIZE = 1000  # Process chunks in batches to manage memory

# 1. Load the chunked documents we saved from the previous step
print("Loading pre-processed chunked documents...")
with open(CHUNKED_DATA_PATH, 'rb') as f:
    chunked_documents = pickle.load(f)

print(f"Loaded {len(chunked_documents)} chunks.")

# 2. Initialize the embedding model and the vector store
print("Loading embedding model...")
embedding_function = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

# Clear the existing database if it exists (useful for re-runs)
if os.path.exists(PERSIST_DIRECTORY):
    # Let's be careful. Comment this out after the first run if you don't want to delete your progress.
    print("Removing existing database...")
    import shutil
    shutil.rmtree(PERSIST_DIRECTORY)

# Create a new ChromaDB instance. This will automatically create the directory.
print("Creating new vector database...")
vectorstore = Chroma.from_documents(
    documents=chunked_documents,  # This is all 1.5 million chunks. Let's do it in batches.
    embedding=embedding_function,
    persist_directory=PERSIST_DIRECTORY
)

# The .from_documents method is doing the batching internally, but let's be explicit for large datasets.
# We'll use a more manual method with progress bar.

# Initialize the database first
vectorstore = Chroma(
    persist_directory=PERSIST_DIRECTORY,
    embedding_function=embedding_function
)

# Now add documents in batches
print(f"Adding documents to vector database in batches of {BATCH_SIZE}...")
for i in tqdm(range(0, len(chunked_documents), BATCH_SIZE)):
    batch = chunked_documents[i:i+BATCH_SIZE]
    vectorstore.add_documents(documents=batch)
    # Persist after each batch to be safe
    vectorstore.persist()

print("Vector store created and persisted successfully!")
print(f"Database saved to: {PERSIST_DIRECTORY}")