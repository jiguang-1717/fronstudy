from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils import embedding_functions
import uuid
import os
import shutil

FILE_PATH= 'rag_study_01/chong_huo_le.txt'

LOCAL_MODEL_PATH = "C:/Users/guang/.cache/modelscope/hub/models/Qwen/Qwen3-Embedding-0.6B"

CHROMA_DB_PATH = 'rag_study_01/new_chroma_db'

def split_ebook_txt(file_path):
    # 加载整本电子书
    loader = TextLoader(file_path,encoding="utf-8")
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", "。", "！", "？", "，"],
        chunk_size=650,
        chunk_overlap = 140,
        length_function = len
        )
    chunks = splitter.split_documents(docs)
    return chunks

def creat_chroma(chunks):

    if os.path.exists(CHROMA_DB_PATH):
        shutil.rmtree(CHROMA_DB_PATH)

    chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

    sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=LOCAL_MODEL_PATH
    )

    collection = chroma_client.create_collection(
        name="ebook_collection",
        embedding_function=sentence_transformer_ef
    )
    
    total = len(chunks)
    batch_size = 10
    for start_idx in range(0,total,batch_size):
        end_idx = min(start_idx+batch_size,total)
        batch_chunks = chunks[start_idx:end_idx]

        batch_ids = []
        batch_documents = []
        batch_metadatas = []

        for i ,chunk in enumerate(batch_chunks):
            doc_id = str(uuid.uuid4())
            batch_ids.append(doc_id)
            batch_documents.append(chunk.page_content)
            batch_metadatas.append({"source":"ebook","chunk_index":i})

        collection.add(ids=batch_ids,documents=batch_documents,metadatas=batch_metadatas)
        print(f"✅ {start_idx + 1}的数据已经添加到向量库")

    # for i, chunk in enumerate(chunks):
    #     # 生成唯一ID
    #     doc_id = str(uuid.uuid4())
    #     collection.add(
    #         ids=[str(uuid.uuid4())],
    #         documents=[chunk.page_content],
    #         metadatas=[{"source": "ebook", "chunk_index": i}]
    #     )
    #     # 打印日志：当前处理到第几个块，以及对应的ID
    #     print(f"✅ 已添加第 {i+1}/{total} 个文本块 | ID: {doc_id} | 长度: {len(chunk.page_content)} 字符")



if __name__ == "__main__":
    print("开始加载电子书")
    chunks = split_ebook_txt(FILE_PATH)
    print(f"📑 文档已分为 {len(chunks)} 个文本块")
    creat_chroma(chunks=chunks)

