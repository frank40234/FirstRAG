# 引入 LangChain 內建的文字檔讀取工具
from langchain_community.document_loaders import TextLoader
# 引入 LangChain 最強大且常用的文字切割工具（它會聰明地按照段落、句子來切，不會隨便切斷單字）
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ==========================================
# 1. 讀取資料 (Document Loading)
# ==========================================
print("📂 正在讀取知識庫文件...")
# 指定我們要讀取的檔案，並設定編碼為 utf-8 避免中文亂碼
loader = TextLoader("knowledge.txt", encoding="utf-8")
documents = loader.load()

# 印出讀取到的內容長度（這時 documents 裡面只有 1 筆資料，就是整篇文章）
print(f"✅ 成功讀取文件！目前文件數量：{len(documents)} 筆\n")

# ==========================================
# 2. 文本切割 (Chunking)
# ==========================================
print("✂️ 正在進行文本切割...")

# 設定切割器
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=50,       # 為了方便示範，我們故意把區塊設得很小（50個字元切一刀）
                         # 實務上通常會設定 500~1000 左右
    chunk_overlap=10,    # 設定前後卡片要有 10 個字元的重疊，避免語意斷裂
    separators=["\n\n", "\n", "。", "，", " "] # 切割的優先順序：先找雙換行，找不到再找單換行，再找句號...確保句子盡量完整
)

# 執行切割動作，把剛剛讀進來的整篇文章，切成多張「小卡片 (chunks)」
chunks = text_splitter.split_documents(documents)

# ==========================================
# 3. 檢查切割結果
# ==========================================
print(f"✅ 切割完成！原本 1 篇文章被切成了 {len(chunks)} 張小卡片。\n")
print("🔍 讓我們來偷看一下前 3 張卡片的內容與重疊情況：")

# 跑迴圈印出前 3 張卡片來檢查
for i, chunk in enumerate(chunks[:3]):
    print("-" * 40)
    print(f"【卡片 {i+1}】 (字數: {len(chunk.page_content)})")
    print(chunk.page_content)
print("-" * 40)