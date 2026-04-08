from langchain_huggingface import HuggingFaceEmbeddings

# ==========================================
# 1. 初始化 Embedding 模型
# ==========================================
print("⏳ 正在準備 Embedding 模型...")
print("（如果是第一次執行，系統會自動從網路下載模型檔案，大約幾百 MB，請耐心等候）")

# 我們挑選了一款極度輕量、且支援多國語言（包含繁體中文）的開源模型
embeddings_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# ==========================================
# 2. 準備測試文字
# ==========================================
text1 = "蘋果公司的創辦人是史蒂夫·賈伯斯"
text2 = "我今天去菜市場買了三顆很甜的蘋果"

# ==========================================
# 3. 執行向量化 (將文字轉成數字座標)
# ==========================================
print("\n🪄 正在施展魔法，將文字轉換為向量...")
vector1 = embeddings_model.embed_query(text1)
vector2 = embeddings_model.embed_query(text2)

# ==========================================
# 4. 觀察神奇的結果
# ==========================================
print("\n✅ 轉換成功！")
print(f"👉 「{text1}」")
print(f"被轉換成了一個長度為 {len(vector1)} 維的數字陣列（這代表它在 {len(vector1)} 維空間中的座標）。")

# 因為幾百個數字印出來太長了，我們只偷看前 5 個維度的數字
print(f"偷看前 5 個座標數字: {vector1[:5]}\n")