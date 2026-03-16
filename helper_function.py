from langchain_community.document_loaders import YoutubeLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaLLM 
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings

embeddings = OllamaEmbeddings(model = "all-minilm:l6-v2")
video_url = "https://www.youtube.com/watch?v=ssYt09bCgUY" 
def create_vector_db_from_youtube_url(video_url : str) -> FAISS:
    loader = YoutubeLoader.from_youtube_url(video_url)
    transcript = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap = 100)
    docs = text_splitter.split_documents(transcript)
    db = FAISS.from_documents(docs, embeddings)
    return db

def get_response_from_query(db, query, k = 4):
    docs = db.similarity_search(query, k = k)
    docs_page_content = " ".join([d.page_content for d in docs])

    llm = OllamaLLM(model = "qwen3:4b")
    prompt = PromptTemplate(
        input_variables = ['questions', 'docs'],
        template = """You are an Youtube assistant so please answer the questions based on the video transcript.
          Answer the question: {questions}
          By searching from the transcript document: {docs} 
          only use factual information from transcript to answer the question and if you dont know the answer just say you dont know nothing else"""
    )
    chain = prompt | llm | StrOutputParser() 

    response = chain.invoke({"questions": query, "docs": docs_page_content})
    response = response.replace("\n", " ")
    return response, docs
#print(create_vector_db_from_youtube_url(video_url))