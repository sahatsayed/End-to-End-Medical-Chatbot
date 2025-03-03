import pickle
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
#from langchain_huggingface import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

# Data Extraction from PDF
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
# Load data (It will extract once and reuse later)
#extracted_data = load_pdf_file(data="data/")

#split the data into text chunks
#Create text chunks
def text_split(extracted_data):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size = 500, chunk_overlap = 20)
    text_chunks = text_splitter.split_documents(extracted_data)

    return text_chunks

#Download the embeddings from Hugging Face
def download_hugging_face_embeddings():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return embeddings
