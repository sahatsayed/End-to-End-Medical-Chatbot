from flask import Flask, render_template, jsonify, request
from src.helper import download_hugging_face_embeddings
from langchain_pinecone import PineconeVectorStore
from langchain_groq import ChatGroq  # Import Groq integration
from groq import Groq #  groqq
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
from src.prompt import *
import os

app = Flask(__name__)

load_dotenv()
 
PINECONE_API_KEY = os.environ.get('PINECONE_API_KEY')
GROQ_API_KEY = os.environ.get('GROQ_API_KEY')

embeddings = download_hugging_face_embeddings()

index_name="cureforu-logistics-sma"

#embed each chunk and upsert the embeddings into your pi index
docsearch = PineconeVectorStore.from_existing_index(
    index_name="cureforu-logistics-sma",
    embedding=embeddings
)

retriever = docsearch.as_retriever(search_type = "similarity", search_kwargs={"k":3})
# MAx Tokens wala change
# 🔹 Function to determine max tokens dynamically
def get_max_tokens(query):
    """Dynamically adjust max_tokens based on query length."""
    query_length = len(query.split())  # Count words in the query

    if query_length < 10:   # Very short queries
        return 400  
    elif query_length < 50:  # Medium-length queries
        return 600  
    else:  # Complex or multi-part questions
        return 1000  

# Load the Groq model with dynamic max tokens
llm = ChatGroq(
    model_name="llama3-70b-8192",
    groq_api_key=GROQ_API_KEY,
    temperature=0.3,
    max_tokens=get_max_tokens("default"),  # Placeholder, will be updated dynamically
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

@app.route('/')
def index():
    return render_template('chat.html')

@app.route('/get', methods=["GET", "POST"])
def chat():
    msg = request.form["msg"]
    input = msg
    print(f"User Query: {input}")

    # 🔹 Dynamically update max tokens based on user input
    llm.max_tokens = get_max_tokens(msg)

    response = rag_chain.invoke({"input": msg})
    print("Response:", response["answer"])
    
    return str(response["answer"])
    # change for format
    # Ensure formatting is preserved with <br>
   # formatted_answer = response["answer"].replace("\n", "<br>")  

    #return jsonify({"response": formatted_answer})
 
if __name__ == '__main__':
    app.run(host="0.0.0.0", port=8080,debug=True)
