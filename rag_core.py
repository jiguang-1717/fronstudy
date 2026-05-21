from sentence_transformers import SentenceTransformer
import chromadb
from openai import OpenAI

# 全局实例
embedding_model = None
chroma_client = None
collection = None

def init_vector_env():
    global embedding_model,chroma_client,collection
    if embedding_model is None:
        LOCAL_MODEL_PATH = "C:/Users/guang/.cache/modelscope/hub/models/Qwen/Qwen3-Embedding-0.6B"
        embedding_model = SentenceTransformer(LOCAL_MODEL_PATH, local_files_only=True)
        chroma_client = chromadb.PersistentClient(path="./chroma_db")
        collection = chroma_client.get_collection("ebook_collection")
        print("向量环境加载完成")


def ask_question(question: str, k: int):
    print(f"正在检索{question}相关的剧情。。。")
    query_embedding = embedding_model.encode(question).tolist()
    results = collection.query(query_embeddings=[query_embedding], n_results=k)
    retrieved_chunks = results['documents'][0]
    
    if not retrieved_chunks:
        return '没有找到相关剧情！', []

    for i, (doc, meta, dist) in enumerate(zip(results['documents'][0],
                                          results['metadatas'][0],
                                          results['distances'][0])):
        print(f"\n结果 {i+1} (相似度得分: {dist:.4f}, 得分越小越相似):")
        print(f"元数据: {meta}")
        print(f"内容片段: {doc[:200]}...")

    context = "\n---\n".join(retrieved_chunks)
    prompt = f"""你获得了用户从一部小说中检索到的以下文本片段（可能分散在不同位置）。请根据这些片段，**尽可能还原出小说的主要情节**。
        要求：
        - 按时间顺序描述故事的开头、发展、转折和结局。
        - 如果缺少某部分信息，请明确说明“关于XX部分，检索到的片段未提供详细信息”。
        - 不要回答“无法回答”，除非所有片段都与问题完全无关。

        检索片段：
        {context}

        用户问题：{question}

        回答："""

    ds_client = OpenAI(
        api_key="sk-00b6a427969d4c84bd7fc334afd82099",
        base_url="https://api.deepseek.com"
    )
    response = ds_client.chat.completions.create(
        model="deepseek-v4-flash",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3
    )
    return response.choices[0].message.content, retrieved_chunks