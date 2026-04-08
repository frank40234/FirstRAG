import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
# 引入 Chroma 向量資料庫
from langchain_chroma import Chroma

# ==========================================
# 1. 讀取與切割文本 (複習之前的步驟)
# ==========================================
print("📂 1. 正在讀取並切割知識庫文件...")
loader = TextLoader("knowledge.txt", encoding="utf-8")
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=50,
    chunk_overlap=10,
    separators=["\n\n", "\n", "。", "，", " "]
)
chunks = text_splitter.split_documents(documents)
print(f"✅ 成功切出 {len(chunks)} 張小卡片！\n")

# ==========================================
# 2. 準備 Embedding 模型 (複習之前的步驟)
# ==========================================
print("⏳ 2. 正在載入 Embedding 模型...")
embeddings_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# ... 前面的程式碼保持不變 ...

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=50,
    chunk_overlap=10,
    separators=["\n\n", "\n", "。", "，", " "]
)
chunks = text_splitter.split_documents(documents)

# ==========================================
# 🧹 新增的過濾魔法：資料清洗 (Data Cleaning)
# ==========================================
# 我們用 Python 的列表推導式 (List Comprehension)
# 檢查每一張卡片，只要去掉頭尾空白後 (strip)，字數大於 5 個字的，才保留下來。
clean_chunks = [chunk for chunk in chunks if len(chunk.page_content.strip()) > 5]

print(f"✅ 原始切出 {len(chunks)} 張卡片，過濾垃圾卡片後，剩下 {len(clean_chunks)} 張有效卡片！\n")

# ... 中間載入 Embedding 模型的程式碼保持不變 ...

# ==========================================
# 3. 建立並儲存向量資料庫
# ==========================================
print("📦 3. 正在計算座標，並存入 ChromaDB 向量資料庫...")
persist_directory = "./chroma_db"

# ⚠️ 注意這裡！要把傳給資料庫的 documents 改成我們剛洗好的 clean_chunks
vector_db = Chroma.from_documents(
    documents=clean_chunks, 
    embedding=embeddings_model,
    persist_directory=persist_directory
)

print(f"\n🎉 大功告成！乾淨的向量知識庫已經建立。")