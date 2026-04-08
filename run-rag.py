import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# 1. 載入環境變數 (如果有 .env 的話)
load_dotenv()

# ==========================================
# ⚙️ 步驟 1：啟動大腦 (LLM) 與 圖書館 (ChromaDB)
# ==========================================
print("啟動系統中，請確認 LM Studio 的 Local Server 已開啟...\n")

# 初始化 LLM (指向 LM Studio)
llm = ChatOpenAI(
    base_url="http://127.0.0.1:1234/v1",
    api_key="lm-studio",
    temperature=0.3 # 溫度調低一點，讓它回答更嚴謹、不亂發揮
)

# 初始化 Embedding 與連接資料庫
embeddings_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
vector_db = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings_model
)

# ==========================================
# 🔍 步驟 2：接收問題並檢索資料 (Retrieval)
# ==========================================
query = "請根據資料庫告訴我，什麼是 RAG？"
print(f"👤 使用者：{query}")

# 找出最相關的 2 張卡片
results = vector_db.similarity_search(query, k=2)

# ==========================================
# 🪄 步驟 3：組合提示詞 (Augmentation)
# ==========================================
# 將找出來的多張卡片內容，合併成一段長文字
context_text = "\n".join([doc.page_content for doc in results])

# 撰寫給 LLM 的「開卷考試指令」
prompt = f"""請你作為一位專業的 AI 助教，根據以下的【參考資料】來回答使用者的【問題】。
請用繁體中文回答。如果參考資料中沒有相關資訊，就回答我不知道這個問題的答案，絕對不要自己編造。

【參考資料】
{context_text}

【問題】
{query}
"""

print("內部運作中：系統已將問題與參考資料打包，準備交給 LLM...")

# ==========================================
# 💬 步驟 4：生成最終回答 (Generation)
# ==========================================
# 把包裝好的指令發送給 LLM
response = llm.invoke(prompt)

print("\n" + "="*50)
print("🤖 AI 助教的最終回答：")
print(response.content)
print("="*50)