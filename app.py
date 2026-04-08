import streamlit as st
import os
import requests
import chromadb # ✨ 終極升級：引入 ChromaDB 原生管理工具
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

st.set_page_config(page_title="我的企業級 RAG 助理", page_icon="🏢", layout="wide")
st.title("🏢 企業級動態 RAG 助理 (完全體)")

if not os.path.exists("temp"):
    os.makedirs("temp")

# ==========================================
# ⚙️ 步驟 1：動態功能與資料庫管理 (✨ 終極升級)
# ==========================================
# 1. 自動去問 LM Studio 現在有哪些模型可用？
def get_local_models():
    try:
        # 呼叫 LM Studio 隱藏的 API
        response = requests.get("http://127.0.0.1:1234/v1/models", timeout=2)
        if response.status_code == 200:
            models = response.json().get("data", [])
            return [model["id"] for model in models]
    except:
        pass
    return ["⚠️ LM Studio 未啟動或無模型"]

# 2. 建立 ChromaDB 的「圖書館管理員 (Client)」
# 這個管理員可以幫我們看現在有幾個抽屜、新增抽屜、或砸爛抽屜
chroma_client = chromadb.PersistentClient(path="./chroma_db")

@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

@st.cache_resource
def get_llm(model_name):
    if model_name.startswith("⚠️"):
        return None
    # 動態傳入使用者選定的 model_name！
    return ChatOpenAI(base_url="http://127.0.0.1:1234/v1", api_key="lm-studio", model=model_name, temperature=0.3)

def get_vector_db(collection_name):
    return Chroma(
        client=chroma_client, # 使用我們的圖書館管理員
        collection_name=collection_name,
        embedding_function=get_embeddings()
    )

# ==========================================
# 🎛️ 步驟 2：左側邊欄 - 動態系統設定
# ==========================================
with st.sidebar:
    st.header("⚙️ 系統設定")

    # ✨ 終極升級：動態讀取 LM Studio 模型
    available_models = get_local_models()
    selected_model = st.selectbox("🧠 選擇本地大腦模型", available_models)
    
    # 初始化 LLM
    llm = get_llm(selected_model) if selected_model else None

    st.divider()
    
    # ✨ 終極升級：動態讀取資料庫抽屜
    st.header("📚 知識庫 (資料集) 管理")
    
    # 取得目前所有真實存在的 Collection 名稱
    existing_collections = [c.name for c in chroma_client.list_collections()]
    if not existing_collections:
        # 如果是空的，幫他建一個預設的
        chroma_client.create_collection("default_collection")
        existing_collections = ["default_collection"]
        
    selected_group = st.selectbox("📂 選擇當前使用的資料集", existing_collections)
    vector_db = get_vector_db(selected_group)
    
    # --- 新增資料集功能 ---
    with st.expander("➕ 新增資料集"):
        new_collection_name = st.text_input("輸入新資料集名稱 (請用全英文/數字)")
        if st.button("建立"):
            if new_collection_name and new_collection_name not in existing_collections:
                try:
                    chroma_client.create_collection(new_collection_name)
                    st.success(f"已建立：{new_collection_name}！請重新整理網頁。")
                    st.rerun() # 建立後自動重整網頁
                except Exception as e:
                    st.error(f"建立失敗：{e}")
            else:
                st.warning("名稱不可為空或已存在！")
                
    # --- 刪除資料集功能 ---
    with st.expander("🗑️ 刪除當前資料集"):
        st.warning(f"警告：這將會清空【{selected_group}】內的所有資料！")
        if st.button("確認刪除"):
            try:
                chroma_client.delete_collection(selected_group)
                st.success("刪除成功！請重新整理網頁。")
                st.rerun() # 刪除後自動重整網頁
            except Exception as e:
                st.error(f"刪除失敗：{e}")

    st.divider()
    
    # 檔案上傳區
    st.header(f"🗂️ 上傳至【{selected_group}】")
    uploaded_file = st.file_uploader("上傳文件 (PDF, Word, TXT)", type=["pdf", "docx", "txt"])
    
    if uploaded_file and st.button("🧠 處理並學習"):
        with st.spinner("正在解析與學習文件中..."):
            temp_file_path = os.path.join("temp", uploaded_file.name)
            with open(temp_file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            file_extension = uploaded_file.name.split(".")[-1].lower()
            if file_extension == "pdf":
                loader = PyPDFLoader(temp_file_path)
            elif file_extension == "docx":
                loader = Docx2txtLoader(temp_file_path)
            elif file_extension == "txt":
                loader = TextLoader(temp_file_path, encoding="utf-8")
            else:
                st.error("不支援的格式")
                st.stop()
                
            documents = loader.load()
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
            chunks = text_splitter.split_documents(documents)
            clean_chunks = [chunk for chunk in chunks if len(chunk.page_content.strip()) > 10]
            
            vector_db.add_documents(clean_chunks)
            os.remove(temp_file_path)
            st.success(f"✅ 學習完成！共新增 {len(clean_chunks)} 張卡片至 {selected_group}。")

# ==========================================
# 💬 步驟 3：右側聊天室介面
# ==========================================
if "current_group" not in st.session_state or st.session_state.current_group != selected_group:
    st.session_state.messages = []
    st.session_state.current_group = selected_group

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_query := st.chat_input(f"在【{selected_group}】中搜尋並發問..."):
    if not llm:
        st.error("⚠️ 大腦模型未連線，請確認 LM Studio 狀態！")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("思考中..."):
            results = vector_db.similarity_search(user_query, k=3)
            context_text = "\n".join([doc.page_content for doc in results])
            
            system_prompt = f"""你是一位專業的 AI 助教。
請你「僅根據」下方提供的【參考資料】來回答【問題】。
如果找不到答案，請回答「抱歉，資料庫中沒有相關資訊。」。

【參考資料】
{context_text}

【問題】
{user_query}
"""
            ai_reply = ""
            try:
                response = llm.invoke(system_prompt)
                ai_reply = response.content
                st.markdown(ai_reply)
            except Exception as e:
                error_msg = f"模型呼叫失敗：{e}"
                st.error(error_msg)
                ai_reply = error_msg
            
            with st.expander("👀 點擊查看 AI 的參考來源"):
                st.info(context_text if context_text else "無參考資料")

    st.session_state.messages.append({"role": "assistant", "content": ai_reply})