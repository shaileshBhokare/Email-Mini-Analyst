import pandas as pd
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema.document import Document
from tqdm import tqdm  # For a nice progress bar

# 1. Load the CSV file
print("Loading Enron emails from CSV...")
df = pd.read_csv('./data/emails.csv')
print(f"Total emails in CSV: {len(df)}")


# 2. Parse the relevant columns. The 'message' column contains the full raw email.
def parse_raw_email(raw_email):
    """
    A simple parser to split the raw email string into headers and body.
    This is a basic version. You can make it more robust.
    """
    # Split the email into lines
    lines = raw_email.split('\n')

    # Find the split between headers and body (usually an empty line)
    try:
        split_index = lines.index('')
    except ValueError:
        # If no empty line, maybe the body starts after the 'X-File' header in this dataset
        split_index = 50  # Fallback: take first 50 lines as header

    headers = lines[:split_index]
    body = '\n'.join(lines[split_index + 1:])

    # Extract a few key headers by looking for them
    subject = ""
    from_ = ""
    to_ = ""

    for line in headers:
        if line.lower().startswith('subject:'):
            subject = line[8:].strip()
        if line.lower().startswith('from:'):
            from_ = line[5:].strip()
        if line.lower().startswith('to:'):
            to_ = line[3:].strip()

    return subject, from_, to_, body


# 3. Process emails in batches to avoid memory issues
chunk_size = 1000  # Process 1000 emails at a time
all_documents = []

print("Parsing emails and creating documents...")
for i in tqdm(range(0, len(df), chunk_size)):
    batch = df.iloc[i:i + chunk_size]
    batch_docs = []

    for _, row in batch.iterrows():
        # Parse the raw email string from the 'message' column
        subject, from_, to_, body = parse_raw_email(row['message'])

        # Create a unified text blob
        text_content = f"""
        FROM: {from_}
        TO: {to_}
        SUBJECT: {subject}
        BODY: {body}
        """
        # Create a LangChain Document with metadata
        batch_docs.append(Document(page_content=text_content, metadata={"subject": subject, "from": from_, "to": to_}))

    all_documents.extend(batch_docs)

print(f"Successfully created {len(all_documents)} Document objects.")

# 4. Chunk the documents
print("Splitting documents into chunks...")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunked_documents = text_splitter.split_documents(all_documents)

print(f"Split {len(all_documents)} emails into {len(chunked_documents)} chunks.")

# Optional: Save the chunked documents to a pickle file to avoid re-processing each time
import pickle

with open('./data/chunked_documents.pkl', 'wb') as f:
    pickle.dump(chunked_documents, f)
print("Saved chunked documents to './data/chunked_documents.pkl'")