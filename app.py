import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import streamlit as st
import tempfile
from pathlib import Path
from agent import Agent
from config import Config
from memory.chat_memory import MemoryManager
from vector_db.qdrant_db import QdrantDBClient
from langchain_core.messages import HumanMessage, AIMessage
import time


class StreamlitApp:
    def __init__(self):
        self.title = "RAGent Chatbot"
        
        # Initialize components
        self.agent = Agent()
        self.memory = MemoryManager()
        self.qdrant_client = QdrantDBClient()
        
        # Initialize session state
        if "messages" not in st.session_state:
            st.session_state.messages = []
        if "uploaded_files" not in st.session_state:
            st.session_state.uploaded_files = []
        if "processing_status" not in st.session_state:
            st.session_state.processing_status = None

    def build_ui(self):
        # Custom CSS
        st.markdown(self._get_css(), unsafe_allow_html=True)
        
        # Header
        st.markdown(f"<h1 class='main-title'>💬 {self.title}</h1>", unsafe_allow_html=True)
        
        # Layout
        col1, col2 = st.columns([3, 7])
        
        with col1:
            self.build_upload_section()
        
        with col2:
            self.build_chat_section()

    def _get_css(self):
        return """
        <style>
        .main-title {
            text-align: center;
            color: #1f77b4;
            margin-bottom: 2rem;
        }
        .upload-section {
            background-color: #f0f2f6;
            padding: 1.5rem;
            border-radius: 10px;
            border: 2px dashed #ccc;
        }
        .progress-bar {
            background-color: #e0e0e0;
            border-radius: 10px;
            margin: 10px 0;
        }
        .progress-fill {
            background-color: #4CAF50;
            height: 20px;
            border-radius: 10px;
            text-align: center;
            color: white;
            line-height: 20px;
        }
        .success-message {
            background-color: #d4edda;
            color: #155724;
            padding: 10px;
            border-radius: 5px;
            margin: 10px 0;
        }
        .error-message {
            background-color: #f8d7da;
            color: #721c24;
            padding: 10px;
            border-radius: 5px;
            margin: 10px 0;
        }
        .chat-message {
            padding: 1rem;
            border-radius: 10px;
            margin: 0.5rem 0;
        }
        .user-message {
            background-color: #e3f2fd;
            border-left: 4px solid #2196F3;
        }
        .assistant-message {
            background-color: #f3e5f5;
            border-left: 4px solid #9C27B0;
        }
        </style>
        """

    def build_upload_section(self):
        st.markdown("### 📂 Upload Files")
        st.markdown("Supported formats: pdf, docx, xlsx, pptx, csv, txt, json")
        
        uploaded_files = st.file_uploader(
            "Drag & drop files here",
            type=[ext.lstrip('.') for ext in Config.FILE_EXTENSIONS],
            accept_multiple_files=True,
            label_visibility="collapsed"
        )
        
        if st.button("Upload Files", key="upload_btn", use_container_width=True):
            if uploaded_files:
                self.upload_and_process(uploaded_files)
            else:
                st.error("Please select files to upload")

        # Display processing status
        if st.session_state.processing_status:
            status = st.session_state.processing_status
            if status["type"] == "progress":
                self._display_progress_bar(status["percent"], status["current"], status["total"])
            elif status["type"] == "success":
                st.success(status["message"])
            elif status["type"] == "error":
                st.error(status["message"])

    def _display_progress_bar(self, percent, current, total):
        st.markdown(f"**Processing files... ({current}/{total})**")
        progress_html = f"""
        <div class="progress-bar">
            <div class="progress-fill" style="width: {percent}%">{percent}%</div>
        </div>
        """
        st.markdown(progress_html, unsafe_allow_html=True)

    def build_chat_section(self):
        st.markdown("### 🤖 Ask Your Question")
        
        # Display chat messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        
        # Chat input
        if prompt := st.chat_input("Type your question here..."):
            # Add user message to chat history
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Get assistant response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response = self.run_agent(prompt)
                st.markdown(response)
            
            # Add assistant response to chat history
            st.session_state.messages.append({"role": "assistant", "content": response})

    def run_agent(self, query):
        session_id = Config.SESSION_ID

        # Get history
        past_messages = self.memory.get(session_id)

        # Run agent
        response = self.agent.run(query)

        # Convert response to string
        if isinstance(response, dict) and "output" in response:
            answer = response["output"]
        else:
            answer = str(response)

        # Save user + assistant message to memory
        self.memory.add(session_id, HumanMessage(content=query))
        self.memory.add(session_id, AIMessage(content=answer))

        return f"🤖 {answer}"

    def upload_and_process(self, uploaded_files):
        if not uploaded_files:
            st.session_state.processing_status = {
                "type": "error",
                "message": "No files selected"
            }
            return

        total = len(uploaded_files)
        failed_files = []

        for i, file in enumerate(uploaded_files):
            # Create a temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.name).suffix) as tmp_file:
                tmp_file.write(file.getvalue())
                file_path = tmp_file.name

            try:
                # Load, chunk, and insert to vector DB
                file_chunks = self.qdrant_client.load_and_chunk_docs(file_path)
                self.qdrant_client.insert_chunks(file_chunks)
                
                # Clean up temporary file
                os.unlink(file_path)

            except Exception as e:
                failed_files.append(file.name)
                st.session_state.processing_status = {
                    "type": "progress",
                    "percent": int((i + 1) / total * 100),
                    "current": i + 1,
                    "total": total,
                    "message": f"⚠️ Skipped file {i + 1}/{total}: {file.name} - {str(e)}"
                }
                st.rerun()
                continue

            # Update progress
            percent = int((i + 1) / total * 100)
            st.session_state.processing_status = {
                "type": "progress",
                "percent": percent,
                "current": i + 1,
                "total": total,
                "message": f"📄 Processed {i + 1}/{total} file(s)..."
            }
            st.rerun()
            time.sleep(0.5)  # Small delay to show progress

        success_count = total - len(failed_files)
        final_msg = f"✅ {success_count}/{total} file(s) processed and stored in DB!"

        if failed_files:
            failed_list = "\n".join(f"❌ {f}" for f in failed_files)
            final_msg += f"\n\n⚠️ Failed to process:\n{failed_list}"

        st.session_state.processing_status = {
            "type": "success",
            "message": final_msg
        }
        st.rerun()


def main():
    st.set_page_config(
        page_title="RAGent Chatbot",
        page_icon="💬",
        layout="wide"
    )
    
    app = StreamlitApp()
    app.build_ui()


if __name__ == "__main__":
    main()