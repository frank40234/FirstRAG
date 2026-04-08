from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# ==========================================
# 1. 準備好同一個 Embedding 模型
# ==========================================
# ⚠️ 注意：檢索時使用的「翻譯官」，必須跟當初建立資料庫時是同一個！
# 否則座標系統會完全對不上。
print("⏳ 1. 正在載入 Embedding 模型...")
embeddings_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# ==========================================
# 2. 連線到我們剛剛建立的資料庫
# ==========================================
print("📂 2. 正在連線至本地端的 ChromaDB 向量資料庫...")
persist_directory = "./chroma_db"

# 這次我們不是用 from_documents，而是直接讀取現有的資料夾
vector_db = Chroma(
    persist_directory=persist_directory,
    embedding_function=embeddings_model
)

# ==========================================
# 3. 模擬使用者提問，並進行相似度搜尋
# ==========================================
# 你可以隨便修改這個問題，看看系統會抓出什麼卡片
query = "請告訴我什麼是 RAG？"
print(f"\n👤 使用者提問：「{query}」")

print("🔍 3. 正在資料庫中搜尋最相關的參考資料...\n")
# 執行相似度搜尋，k=2 代表我們請系統抓出「距離最近的 2 張卡片」
results = vector_db.similarity_search(query, k=2)

# ==========================================
# 4. 印出檢索結果
# ==========================================
print("🎉 搜尋完成！系統為你找到以下參考資料：")
print("=" * 50)

for i, doc in enumerate(results):
    print(f"【參考資料 {i+1}】")
    # doc.page_content 就是我們當初切好的卡片內容
    print(doc.page_content)
    print("-" * 50)