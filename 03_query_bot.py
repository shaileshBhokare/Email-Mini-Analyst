from langchain_chroma import Chroma
from langchain_community.embeddings.sentence_transformer import SentenceTransformerEmbeddings
from langchain.prompts import PromptTemplate
from langchain_community.llms import LlamaCpp

# 1. Load the Vector Database
embedding_function = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma(persist_directory="./email_db", embedding_function=embedding_function)

# 2. Load a Local LLM (This is the biggest step - see note below)
# Download a model first. I suggest:
# https://huggingface.co/QuantFactory/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf?download=true
# Use the command: wget [the link above]
llm = LlamaCpp(
    model_path="./Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",  # Path to your downloaded model
    n_gpu_layers=1,  # Offload some layers to the GPU/Neural Engine for speed
    n_ctx=4096,  # Context window
    verbose=False,
)

# 3. Define a Prompt Template
prompt_template = PromptTemplate.from_template(
    """
    You are an AI assistant analyzing a private email database.
    Use only the following context to answer the question. Be concise.
    If you don't know the answer, say so.

    Context:
    {context}

    Question: {question}
    Answer:
    """
)


# 4. The Bot Logic
def ask_email_bot(question):
    # Retrieve relevant email chunks
    relevant_docs = vectorstore.similarity_search(question, k=5)
    context_text = "\n\n".join([doc.page_content for doc in relevant_docs])

    # Format the prompt with context and question
    formatted_prompt = prompt_template.format(context=context_text, question=question)

    # Send the prompt to the local LLM
    answer = llm.invoke(formatted_prompt)
    return answer


# 5. Simple Chat Loop
print("Email Analyst Bot is ready! Type 'exit' to quit.")
while True:
    query = input("\nYou: ")
    if query.lower() == 'exit':
        break
    response = ask_email_bot(query)
    print(f"\nBot: {response}")