# chunk_embed.py (使用本地 Qwen3 模型)
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils import embedding_functions
import os
import uuid
import shutil


LOCAL_MODEL_PATH = "C:/Users/guang/.cache/modelscope/hub/models/Qwen/Qwen3-Embedding-0.6B"

def main():
    # --- 1. 文本分块 ---
    print("📂 正在加载电子书文本...")
    with open('chong_huo_le.txt', 'r', encoding='utf-8') as f:
        full_text = f.read()

    chunk_size, overlap = 500, 50
    chunks, start = [], 0
    while start < len(full_text):
        end = start + chunk_size
        chunks.append(full_text[start:end])
        start += chunk_size - overlap

    print(f"📑 文档已分为 {len(chunks)} 个文本块")

    # --- 2. 清理旧的向量数据库 ---
    db_path = "./chroma_db"
    if os.path.exists(db_path):
        shutil.rmtree(db_path)

    # --- 3. 创建向量数据库和集合 ---
    chroma_client = chromadb.PersistentClient(path=db_path)


    sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=LOCAL_MODEL_PATH
    )

    collection = chroma_client.create_collection(
        name="ebook_collection",
        embedding_function=sentence_transformer_ef
    )

    total = len(chunks)
    for i, chunk in enumerate(chunks):
        # 生成唯一ID
        doc_id = str(uuid.uuid4())
        collection.add(
            ids=[str(uuid.uuid4())],
            documents=[chunk],
            metadatas=[{"source": "ebook", "chunk_index": i}]
        )
        # 打印日志：当前处理到第几个块，以及对应的ID
        print(f"✅ 已添加第 {i+1}/{total} 个文本块 | ID: {doc_id} | 长度: {len(chunk)} 字符")

    print(f"💾 数据库已保存至: {os.path.abspath(db_path)}")

if __name__ == "__main__":
    main()