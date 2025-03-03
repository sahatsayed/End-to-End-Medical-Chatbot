# first step
import os
from langchain.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import pickle
from langchain.document_loaders import DirectoryLoader, PyPDFLoader


from langchain_huggingface import HuggingFaceEmbeddings

from dotenv import load_dotenv

import pinecone as Pinecone

from langchain_pinecone import PineconeVectorStore
from tqdm import tqdm  # Progress bar

import pickle
from concurrent.futures import ThreadPoolExecutor

from joblib import Parallel, delayed  # For parallel processing
path = r"C:\Users\admin\End-to-end-Medical-Chatbot-using-Llama2-main"
os.chdir(path)

print("Current Working Directory:", os.getcwd())  # Verify the change
#second step

# Function to extract data and store it permanently
def load_pdf_file(data, save_path="extracted_data.pkl"):
    try:
        # Check if data is already stored
        with open(save_path, "rb") as f:
            print("Loading extracted data from cache...")
            return pickle.load(f)
    except FileNotFoundError:
        print("Extracting data from PDFs...")

        # Load PDF documents
        loader = DirectoryLoader(data, glob="*.pdf", loader_cls=PyPDFLoader)
        documents = loader.load()

        # Save extracted data permanently
        with open(save_path, "wb") as f:
            pickle.dump(documents, f)
        print("Extraction complete. Data saved for future use.")

        return documents


#3 step
# Load data (It will extract once and reuse later)
extracted_data = load_pdf_file(data="data/")
#Create text chunks
def text_split(extracted_data):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size = 500, chunk_overlap = 20)
    text_chunks = text_splitter.split_documents(extracted_data)

    return text_chunks
text_chunks = text_split(extracted_data)

#print(text_chunks)
#fge

#download embedding model
def download_hugging_face_embeddings():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return embeddings
embeddings = download_hugging_face_embeddings()
query_result = embeddings.embed_query("Hello world")
#print("Length", len(query_result))

#print(query_result)
# api wala kaam\
load_dotenv()
# uska aage ka
PINECONE_API_KEY=os.environ.get('PINECONE_API_KEY')
OPENAI_API_KEY=os.environ.get('OPENAI_API_KEY')
#index banane ka 



# APII wala kaam

os.environ["PINECONE_API_KEY"]= "pcsk_4hRC7j_Asg8DiY1sfAfamWJJ2hnx7wwRgQKvz1nLtRe2yV9Hk5DtbatcMFj2qfoNGAaJxd"
os.environ["OPENAI_API_KEY"]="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"
#sabse important

# Define file to store embeddings
EMBEDDINGS_FILE = "embeddings.pkl"

# Initialize Pinecone store
docsearch = PineconeVectorStore(index_name="cureforu-logistics-sma", embedding=embeddings)

# Extract text content
text_data = [doc.page_content for doc in text_chunks]

# Check if embeddings file exists
if os.path.exists(EMBEDDINGS_FILE):
    print("Loading embeddings from file...")
    with open(EMBEDDINGS_FILE, "rb") as f:
        docs_embeddings = pickle.load(f)
else:
    # Compute embeddings if not cached
    print("Computing embeddings in parallel...")
    docs_embeddings = Parallel(n_jobs=-1, backend="threading")(
        delayed(embeddings.embed_query)(text) for text in tqdm(text_data, desc="Embedding", unit="doc")
    )
    
    # Save embeddings to file
    with open(EMBEDDINGS_FILE, "wb") as f:
        pickle.dump(docs_embeddings, f)
    print("Embeddings saved to file.")

# Upload documents to Pinecone in parallel
print("Uploading documents to Pinecone...")
def upload_batch(start):
    batch = text_chunks[start:start+1000]
    docsearch.add_documents(batch)

with ThreadPoolExecutor() as executor:
    list(tqdm(executor.map(upload_batch, range(0, len(text_chunks), 1000)), total=len(text_chunks)//1000, desc="Uploading to Pinecone", unit="batch"))

print("Embeddings computed (or loaded) and documents uploaded successfully!")