from langchain_chroma import Chroma
from langchain_community.embeddings.sentence_transformer import SentenceTransformerEmbeddings
import pickle
import os

# Configuration - ONLY USE 1000 CHUNKS FOR TESTING
CHUNKED_DATA_PATH = "./data/chunked_documents.pkl"
PERSIST_DIRECTORY = "./email_db_small_test" # Use a different directory for the test

# 1. Load the chunked documents
print("Loading pre-processed chunked documents...")
with open(CHUNKED_DATA_PATH, 'rb') as f:
    all_chunked_documents = pickle.load(f)

# 2. TAKE ONLY A SMALL SUBSET FOR TESTING
test_subset = all_chunked_documents[:1000] # Only take the first 1000 chunks
print(f"Using a small subset of {len(test_subset)} chunks for testing.")

# 3. Initialize the embedding model and the vector store
print("Loading embedding model...")
embedding_function = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

# Clear the existing test database if it exists
if os.path.exists(PERSIST_DIRECTORY):
    import shutil
    shutil.rmtree(PERSIST_DIRECTORY)

# 4. Create the vector database from the small subset
print("Creating test vector database...")
vectorstore = Chroma.from_documents(
    documents=test_subset,
    embedding=embedding_function,
    persist_directory=PERSIST_DIRECTORY
)

print("Test vector store created and persisted successfully!")
print(f"Test database saved to: {PERSIST_DIRECTORY}")