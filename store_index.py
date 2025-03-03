# iss file mei edit krna hai ki update krte time purane data ka loss na ho aur same index mei new data add ho jaye using chat gpt
from src.helper import load_pdf, text_split, download_hugging_face_embeddings
from pinecone.grpc import PineconeGRPC as Pinecone
from langchain_pinecone import PineconeVectorStore
from pinecone import ServerlessSpec
from dotenv import load_dotenv
import os

load_dotenv()

PINECONE_API_KEY = os.environ.get('PINECONE_API_KEY')
os.environ.get('PINECONE_API_KEY') = PINECONE_API_KEY


extracted_data = load_pdf_file(data="data/")
text_chunks = text_split(extracted_data)
embeddings = download_hugging_face_embeddings()

pc = Pinecone(api_key=PINECONE_API_KEY)

index_name= "cureforu-logistics-sma"
pc.create_index(
    name=index_name, 
    dimension=384, 
    metric="cosine", 
    spec=ServerlessSpec(
        cloud="aws",
        region="us-east-1",
    )
)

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