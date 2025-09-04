from langchain_chroma import Chroma
from langchain_community.embeddings.sentence_transformer import SentenceTransformerEmbeddings
import pickle
from tqdm import tqdm
import os
import time

# Configuration
CHUNKED_DATA_PATH = "./data/chunked_documents.pkl"
PERSIST_DIRECTORY = "./email_db"
BATCH_SIZE = 500  # Reduced batch size for better memory management

# 1. Load the chunked documents we saved from the previous step
print("Loading pre-processed chunked documents...")
with open(CHUNKED_DATA_PATH, 'rb') as f:
    chunked_documents = pickle.load(f)

print(f"Loaded {len(chunked_documents)} chunks.")

# 2. Initialize the embedding model
print("Loading embedding model...")
embedding_function = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

# 3. Clear the existing database if it exists
if os.path.exists(PERSIST_DIRECTORY):
    print("Removing existing database...")
    import shutil

    shutil.rmtree(PERSIST_DIRECTORY)

# 4. Initialize a fresh Chroma client
print("Initializing fresh Chroma database...")
# This creates the database. We'll add documents to it in batches.
vectorstore = Chroma(
    persist_directory=PERSIST_DIRECTORY,
    embedding_function=embedding_function
)

# 5. Add documents in batches with detailed logging
total_batches = (len(chunked_documents) // BATCH_SIZE) + 1
print(f"Beginning to add {len(chunked_documents)} chunks in {total_batches} batches of {BATCH_SIZE}...")
print("This will take several hours. Please be patient.")
print("--------------------------------------------------")

start_time = time.time()
chunks_processed = 0

# Create a progress bar for batches
for batch_num in tqdm(range(0, len(chunked_documents), BATCH_SIZE), desc="Processing Batches", unit="batch"):
    batch = chunked_documents[batch_num:batch_num + BATCH_SIZE]

    # Calculate and log progress
    chunks_processed = min(batch_num + BATCH_SIZE, len(chunked_documents))
    percent_complete = (chunks_processed / len(chunked_documents)) * 100

    # Log every 10 batches or so to not spam the console too much
    if batch_num % (10 * BATCH_SIZE) == 0:
        elapsed_time = time.time() - start_time
        estimated_total_time = (elapsed_time / (batch_num + 1)) * total_batches if batch_num > 0 else 0
        eta_seconds = estimated_total_time - elapsed_time
        eta_str = time.strftime("%H hours, %M minutes", time.gmtime(eta_seconds))

        print(f"\nStatus: {chunks_processed}/{len(chunked_documents)} chunks ({percent_complete:.2f}%)")
        print(f"Elapsed: {time.strftime('%H:%M:%S', time.gmtime(elapsed_time))} | ETA: {eta_str}")

    # This is the actual work: add the batch of documents to the database
    vectorstore.add_documents(documents=batch)

    # In newer versions of Chroma, persistence is automatic.
    # We do NOT need to call vectorstore.persist() anymore.
    # This is the fix for the "AttributeError: 'Chroma' object has no attribute 'persist'" error.

# Final summary
end_time = time.time()
total_time = end_time - start_time
print("\n" + "=" * 50)
print("VECTOR DATABASE CREATION COMPLETE!")
print(f"Total chunks processed: {len(chunked_documents)}")
print(f"Total time taken: {time.strftime('%H hours, %M minutes, %S seconds', time.gmtime(total_time))}")
print(f"Average speed: {len(chunked_documents) / total_time:.2f} chunks/second")
print(f"Database saved to: {PERSIST_DIRECTORY}")
print("=" * 50)