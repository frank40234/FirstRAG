import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# 1. 載入環境變數（打開保險箱）
# 這行會自動讀取同資料夾下的 .env 檔案，把它裡面的變數載入到系統中
load_dotenv()

# ==========================================
# ⚙️ 系統設定區：切換你的大腦引擎
# ==========================================
# 將 USE_LOCAL 設為 True  -> 使用本地端 LM Studio
# 將 USE_LOCAL 設為 False -> 使用雲端 OpenAI API
USE_LOCAL = True  

# 2. 根據設定，初始化語言模型 (LLM)
if USE_LOCAL:
    print("🔌 目前模式：使用 [本地端 LM Studio] 模型\n")
    llm = ChatOpenAI(
        base_url="http://127.0.0.1:1234/v1",  # 指向本地伺服器
        api_key="lm-studio",                  # 本地端不需要真實金鑰
        temperature=0.7
    )
else:
    print("☁️ 目前模式：使用 [雲端 OpenAI] 模型\n")
    # 當不指定 base_url 時，LangChain 預設會連線到 OpenAI 的官方伺服器。
    # 它會自動去環境變數中尋找名為 OPENAI_API_KEY 的金鑰來使用。
    llm = ChatOpenAI(
        model="gpt-4o-mini",                  # 指定你想使用的雲端模型名稱
        temperature=0.7
    )

# ==========================================
# 🚀 執行測試
# ==========================================
print("正在等待模型回應，請稍候...\n")

try:
    # 發送測試訊息
    response = llm.invoke("你好！請用一句話形容你自己。")
    
    print("🤖 模型回答：")
    print(response.content)

except Exception as e:
    # 如果連線失敗（例如沒開伺服器，或沒填真實 API Key），會在這裡報錯並提示
    print(f"❌ 發生錯誤：{e}")
    print("👉 請檢查：")
    print("1. 若使用本地端，確認 LM Studio 的 Local Server 是否已啟動？")
    print("2. 若使用雲端，確認 .env 檔案中的 OPENAI_API_KEY 是否正確？")