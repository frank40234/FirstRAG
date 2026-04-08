# ==========================================
# 📦 第 0 區：套件大軍 (Imports)
# ==========================================
import streamlit as st          # 網頁前端框架：負責畫出所有你看得到的按鈕、文字和聊天室
import os                       # 作業系統工具：用來建立資料夾、刪除檔案等硬碟操作
import time                     # 時間工具：用來讓程式「暫停」幾秒，優化使用者的視覺體驗
import json                     # JSON 處理：用來讀取和寫入我們的「中英對應表」設定檔
import requests                 # 網路請求工具：用來偷偷打 API 給 LM Studio 問它有哪些模型
import re                       # 正則表達式 (Regular Expression)：超強的字串搜尋與替換工具

# 📊 資料處理三大神器
import pandas as pd             # 表格處理神器：輕鬆讀取 Excel/CSV 並轉成 Markdown 表格
from docx import Document       # Word 處理神器：用來讀取 .docx 裡面的段落與標題樣式
import pymupdf4llm              # PDF 處理神器：專為 LLM 設計，完美保留 PDF 表格與排版轉為 Markdown

import chromadb                 # 向量資料庫原生套件：用來直接指揮資料庫「建立/刪除」抽屜
from dotenv import load_dotenv  # 環境變數工具：用來讀取隱藏的 .env 檔案 (例如 API Key)

# 🦜 LangChain 相關套件 (連接 AI 的橋樑)
from langchain_openai import ChatOpenAI                                  # 用來跟 OpenAI 格式的大腦 (包含 LM Studio) 溝通
from langchain_huggingface import HuggingFaceEmbeddings                  # 用來載入將文字轉為「數學座標(向量)」的翻譯官模型
from langchain_chroma import Chroma                                      # LangChain 專用的 ChromaDB 操作介面
from langchain_text_splitters import RecursiveCharacterTextSplitter      # 基礎切割刀：根據字數長度來把文章切成小卡片
from langchain_text_splitters import MarkdownHeaderTextSplitter          # 智慧切割刀：根據 Markdown 的標題 (#) 來分段切割

# 載入 .env 檔案裡的機密資訊
load_dotenv()


# ==========================================
# 🎨 第 1 區：網頁外觀與基礎設定
# ==========================================
# st.set_page_config 必須是 Streamlit 執行後的第一個指令
st.set_page_config(page_title="企業級全能 RAG 助理", page_icon="🏢", layout="wide")
st.title("🏢 企業級全能 RAG 助理 (測試重新整理)")

# 系統啟動時，檢查有沒有 temp 資料夾，沒有的話就建一個，用來暫存使用者上傳的檔案
if not os.path.exists("temp"):
    os.makedirs("temp")


# ==========================================
# 🛠️ 第 2 區：專屬武器 (Regex 資料清洗機)
# ==========================================
# ==========================================
# 🛠️ 第 2 區：專屬武器 (Regex 資料清洗機)
# ==========================================
def enhance_markdown_hierarchy(text):
    """
    [究極強化版資料清洗過濾器]
    新增「破甲機制」：專門對付 pymupdf4llm 擅自加上的反引號 (`) 與清單符號 (-)
    """
    lines = text.split('\n')
    enhanced_lines = []

    for line in lines:
        stripped_line = line.strip()

        # 1. 濾除跨頁雜訊
        if not stripped_line: continue 
        if re.match(r'^[-_]{3,}$', stripped_line): continue
        if re.match(r'^文件編號[:：].*', stripped_line): continue
        if re.match(r'^-\s*\d+\s*-$', stripped_line) or re.match(r'^\d+-\d+$', stripped_line): continue

        # ==========================================
        # 🛡️ 2. 破甲機制：脫掉外衣，看看裡面是不是數字
        # ==========================================
        # 先把反引號 (`) 拿掉
        test_line = stripped_line.replace('`', '')
        # 再把開頭的空白、減號 (-)、星號 (*)、井字號 (#) 暫時剝除
        test_line = re.sub(r'^[\s\-#\*]+', '', test_line)

        # ==========================================
        # 🎯 3. 重新套用我們標準的 Markdown 標題
        # ==========================================
        # 情況 1：三層數字 (例如 3.3.1)
        if re.match(r'^(\d+\.\d+\.\d+)\.?\s*', test_line):
            line = f"### {test_line}"
            
        # 情況 2：雙層數字 (例如 3.3)
        elif re.match(r'^(\d+\.\d+)\.?\s*', test_line):
            line = f"## {test_line}"
            
        # 情況 3：單層數字 (例如 3.)
        elif re.match(r'^(\d+)\.\s*', test_line):
            line = f"# {test_line}"
            
        # 情況 4：中文法規 (例如 第一條：)
        elif re.match(r'^第[一二三四五六七八九十百]+條[:：]?\s*', test_line):
            line = f"# {test_line}"
            
        # 情況 5：中文與阿拉伯數字括號 (例如 (一) 或 (1))
        # 💡 這裡我偷偷幫你加上了 \d，這樣阿拉伯數字括號也能抓到了！
        elif re.match(r'^\([\d一二三四五六七八九十]+\)\s*', test_line):
            line = f"#### {test_line}"
            
        else:
            # 如果不是標題，我們只拿掉醜醜的反引號，保留它原本的樣子
            line = stripped_line.replace('`', '')

        enhanced_lines.append(line)

    return '\n'.join(enhanced_lines)

# ==========================================
# ⚙️ 第 3 區：核心設定與資料庫管理員
# ==========================================
MAPPING_FILE = "collection_mapping.json" # 定義存放「中英文對應表」的檔案名稱

def load_mapping():
    """讀取中英對應表，如果檔案不存在，就建立一個預設的並回傳"""
    if os.path.exists(MAPPING_FILE):
        with open(MAPPING_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"預設知識庫": "default_collection"}

def save_mapping(mapping):
    """將最新的中英對應表寫入 JSON 檔案儲存"""
    with open(MAPPING_FILE, "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=5)

def get_local_models():
    """去問 LM Studio 現在載入了哪些模型 (供前端選單使用)"""
    try:
        response = requests.get("http://127.0.0.1:1234/v1/models", timeout=2)
        if response.status_code == 200:
            # 將抓到的模型 ID 變成一個串列回傳
            return [model["id"] for model in response.json().get("data", [])]
    except: 
        pass 
    return ["⚠️ LM Studio 未啟動"]

# 初始化 ChromaDB 的「最高級管理員」，他有權力刪除整個資料夾
chroma_client = chromadb.PersistentClient(path="./chroma_db")

@st.cache_resource
def get_embeddings():
    """載入把文字變成數學座標的翻譯官 (@st.cache_resource 確保只載入一次不浪費資源)"""
    return HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

@st.cache_resource
def get_llm(model_name):
    """根據使用者選擇的模型名稱，啟動 LLM 大腦"""
    if model_name.startswith("⚠️"): return None
    # 💡 若要改接 Ollama，請將 base_url 換成 "http://127.0.0.1:11434/v1"
    return ChatOpenAI(base_url="http://127.0.0.1:1234/v1", api_key="lm-studio", model=model_name, temperature=0.3)


# ==========================================
# 🗂️ 第 4 區：側邊欄 (設定與檔案上傳)
# ==========================================
with st.sidebar:
    st.header("⚙️ 系統設定")
    
    # 4-1. 模型選擇
    selected_model = st.selectbox("🧠 選擇本地大腦模型", get_local_models())
    llm = get_llm(selected_model) # 實際啟動大腦

    st.divider()
    
    # 4-2. 資料集 (抽屜) 切換
    collection_map = load_mapping() # 載入對應表
    # 讓使用者選中文名稱
    selected_display_name = st.selectbox("📂 選擇資料集", list(collection_map.keys()))
    # 後台偷抓英文 ID
    current_collection_id = collection_map[selected_display_name]
    
    # 讓 LangChain 連線到使用者選定的那個資料庫抽屜
    vector_db = Chroma(client=chroma_client, collection_name=current_collection_id, embedding_function=get_embeddings())

    # ==========================================
    # 新增與刪除資料集功能
    # ==========================================
    with st.expander("➕ 新增資料集"):
        new_display_name = st.text_input("1. 輸入顯示名稱 (例如：2024 財務報表)")
        new_collection_id = st.text_input("2. 輸入資料庫 ID (全英文/數字/底線)")
        
        if st.button("建立"):
            if new_display_name and new_collection_id:
                try:
                    chroma_client.create_collection(new_collection_id) # 建立實體資料庫
                    collection_map[new_display_name] = new_collection_id # 更新對應表
                    save_mapping(collection_map) # 存檔
                    
                    st.success(f"🎉 成功建立資料集：{new_display_name}！")
                    time.sleep(1.5) # 暫停 1.5 秒讓使用者看到成功訊息
                    st.rerun()      # 重整網頁
                except Exception as e:
                    st.error(f"建立失敗：{e} (ID可能已存在或格式錯誤)")
            else:
                st.warning("請填寫完整資訊！")

    with st.expander("🗑️ 刪除整個資料集"):
        st.warning(f"警告：這將清空【{selected_display_name}】！")
        if st.button("確認刪除資料集"):
            try:
                chroma_client.delete_collection(current_collection_id) # 刪除實體資料庫
                del collection_map[selected_display_name]              # 從對應表移除
                save_mapping(collection_map)                           # 存檔
                st.success("刪除成功！")
                time.sleep(1.5)
                st.rerun()
            except Exception as e:
                st.error(f"刪除失敗：{e}")
    # ==========================================

    st.divider()
    st.header(f"🗂️ 【{selected_display_name}】管理")
    
    # 4-3. 檔案上傳與處理核心邏輯
    uploaded_file = st.file_uploader("上傳 PDF, Word, Excel, CSV", type=["pdf", "docx", "txt", "xlsx", "csv"])
    
    if uploaded_file and st.button("🧠 處理並學習"):
        with st.spinner("正在進行 Regex 清洗與學習中..."):
            
            # [步驟 A] 先把檔案存到實體的 temp 資料夾裡
            temp_path = os.path.join("temp", uploaded_file.name)
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            # 抓出副檔名來決定怎麼處理
            ext = uploaded_file.name.split(".")[-1].lower()
            md_content = "" # 準備一個空字串來裝 Markdown 格式的內文

            # [步驟 B] 各種格式轉為 Markdown 的翻譯蒟蒻
            if ext == "pdf":
                md_content = pymupdf4llm.to_markdown(temp_path) # PDF 轉 MD
            elif ext in ["xlsx", "csv"]:
                # Excel/CSV 轉 MD 表格
                df = pd.read_excel(temp_path) if ext == "xlsx" else pd.read_csv(temp_path)
                md_content = df.to_markdown(index=False)
            elif ext == "docx":
                # Word 轉 MD (簡易版，抓取內文)
                doc = Document(temp_path)
                md_content = "\n\n".join([para.text for para in doc.paragraphs])
            elif ext == "txt":
                # TXT 直接讀
                with open(temp_path, "r", encoding="utf-8") as f:
                    md_content = f.read()

            # [步驟 C] 進入 Regex 洗衣機！把醜陋的數字編號強制變成標準 Markdown 標題
            cleaned_md_content = enhance_markdown_hierarchy(md_content)

            st.session_state["debug_md"] = cleaned_md_content



            # [步驟 D] 開始切卡片

# [步驟 D] 開始切卡片 - 第一刀：根據標題切
            # 🛑 終極修復：我們只切 H1 和 H2！讓 H3 和 H4 乖乖待在 H2 的肚子裡不要被切散！
            headers_to_split = [
                ("#", "H1_章節"), 
                ("##", "H2_條文")
                # 故意拿掉 H3 和 H4，不讓它們被切斷
            ]
            md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split)
            md_header_splits = md_splitter.split_text(cleaned_md_content)
            
            # [步驟 E] 開始切卡片 - 第二刀：根據長度切
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            final_chunks = text_splitter.split_documents(md_header_splits)
            
            # [步驟 F] 貼標籤、標題紋身與存檔
            for chunk in final_chunks:
                chunk.metadata["source"] = uploaded_file.name
                
                # 標題紋身術 (因為前面只切了 H1, H2，所以這裡也只要抓這兩個)
                header_tags = []
                if "H1_章節" in chunk.metadata: header_tags.append(chunk.metadata["H1_章節"])
                if "H2_條文" in chunk.metadata: header_tags.append(chunk.metadata["H2_條文"])

                if header_tags:
                    path_str = " > ".join(header_tags) 
                    chunk.page_content = f"【所屬章節：{path_str}】\n{chunk.page_content}"
                # ------------------------------------------
            
            # 把所有卡片塞進資料庫
            vector_db.add_documents(final_chunks)
            os.remove(temp_path) # 砍掉暫存檔，保持乾淨
            
            # 顯示成功，暫停一秒讓使用者看到，然後重整網頁
            st.success(f"✅ 學習完成！共新增 {len(final_chunks)} 張精準卡片。")
            time.sleep(1)
            st.rerun()
    if "debug_md" in st.session_state:
        with st.expander("🕵️ 導師除錯模式：查看最後一次轉換的 Markdown 純文字"):
            st.info("這是 AI 實際看到的資料長相。就算網頁重整，這個面板也不會消失囉！")
            st.text_area("清洗後的 Markdown", st.session_state["debug_md"], height=400)
    # 👆👆👆 新增結束 👆👆👆

    # 4-4. 已學習檔案清單與單一檔案刪除功能
    st.subheader("🗑️ 已學習檔案")
    # 去資料庫偷看現在所有的卡片背後 (metadatas) 寫了哪些檔名
    db_data = vector_db.get(include=["metadatas"])
    
    if db_data and db_data["metadatas"]:
        # 用 set(集合) 過濾出所有不重複的檔名
        unique_files = set(m["source"] for m in db_data["metadatas"] if m)
        
        for f_name in unique_files:
            c1, c2 = st.columns([7, 3]) # 排版：檔名佔 7，按鈕佔 3
            c1.markdown(f"📄 `{f_name}`")
            # 點擊刪除時，命令資料庫把所有 source = 該檔名的卡片全部銷毀
            if c2.button("刪除", key=f"del_{f_name}"):
                vector_db._collection.delete(where={"source": f_name})
                st.rerun()
    else: 
        st.info("尚無資料")


# ==========================================
# 💬 第 5 區：主畫面 (聊天室與 RAG 檢索)
# ==========================================
# 5-1. 準備對話紀錄的記憶體空間
if "messages" not in st.session_state: 
    st.session_state.messages = []

# 把過去的對話歷史，一條一條畫到畫面上
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]): 
        st.markdown(msg["content"])

# 5-2. 接收使用者的輸入
if user_input := st.chat_input("請輸入問題..."):
    # 防呆機制：沒選模型或模型沒開，不給問
    if not llm:
        st.error("大腦未啟動！請檢查左側設定。")
        st.stop()
    
    # 把使用者的問題存起來並顯示
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"): 
        st.markdown(user_input)

    # 5-3. AI 回答區
    with st.chat_message("assistant"):
        with st.spinner("檢索知識庫中..."):
            
            # [RAG 核心 1] 檢索 (Retrieval)
            # 拿著使用者的問題，去資料庫找前 5 名最像的卡片
            docs = vector_db.similarity_search(user_input, k=5)
            # 把這 5 張卡片的內文，用換行符號合併成一大段文字
            context = "\n\n".join([d.page_content for d in docs])
            
            # [RAG 核心 2] 提示詞工程 (Prompt Engineering)
            # 嚴格限制 AI 只能用我們給的資料回答
            prompt = f"請僅根據以下參考資料回答問題。若資料中沒有，請說不知道。\n\n【參考資料】\n{context}\n\n【問題】\n{user_input}"
            
            try:
                # [RAG 核心 3] 生成 (Generation)
                res = llm.invoke(prompt)
                ans = res.content
                st.markdown(ans) # 把回答印出來
                
                # 做一個摺疊面板，讓使用者可以點開看 AI 到底是參考了哪些文字
                with st.expander("查看參考來源"): 
                    st.info(context)
                    
                # 把 AI 的回答存進歷史紀錄
                st.session_state.messages.append({"role": "assistant", "content": ans})
            except Exception as e:
                # 如果呼叫模型時發生意外 (例如斷網、API Key 錯誤)，顯示紅字錯誤
                st.error(f"錯誤：{e}")