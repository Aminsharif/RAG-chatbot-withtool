import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import warnings
from config import Config
from llm.groq_llm import GroqLLM
from memory.chat_memory import MemoryManager
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage, SystemMessage
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from retriever.qdrant_retriever import QdrantRetriever

warnings.filterwarnings("ignore", category=DeprecationWarning)

class RAGPipeline:
    def __init__(self):
        self.retriever = QdrantRetriever()
        self.memory = MemoryManager()
        self.llm = GroqLLM().get_llm()
        self.prompt = self._load_prompt(Config.RAG_PROMPT)
        self.chain = self._create_simple_lcel_chain()
    
    def _create_simple_lcel_chain(self):
        """Simple and reliable LCEL chain"""
        
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)
        
        # Basic chain without memory in the chain itself
        # We'll handle memory in the ask() method
        return (
            {
                "context": self.retriever | format_docs,
                "input": RunnablePassthrough(),  # Use 'input' instead of 'question'
                "chat_history": RunnableLambda(lambda x: self._get_chat_history_string())
            }
            | self.prompt
            | self.llm
            | StrOutputParser()
        )
    
    def _get_chat_history_string(self) -> str:
        """Get chat history as formatted string"""
        session_id = Config.SESSION_ID
        history_messages = self.memory.get(session_id)
        return self.messages_to_string(history_messages)
    
    def _load_prompt(self, path: str) -> ChatPromptTemplate:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Prompt file not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            system_prompt = f.read()

        # Create the prompt template with the exact variable names it expects
        return ChatPromptTemplate.from_messages([
            ("system", system_prompt),  # This should contain {chat_history} and {context}
            ("human", "{input}")
        ])
    
    def messages_to_string(self, messages: list[BaseMessage]) -> str:
        """Convert message history to string format"""
        if not messages:
            return ""
            
        history = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                role = "User"
            elif isinstance(msg, AIMessage):
                role = "Assistant"
            elif isinstance(msg, SystemMessage):
                role = "System"
            else:
                role = "Unknown"
            history.append(f"{role}: {msg.content}")
        return "\n".join(history)
    
    def ask(self, query: str) -> str:
        """
        Ask a question using the RAG pipeline with memory
        """
        session_id = Config.SESSION_ID
        
        try:
            # Invoke the chain
            response = self.chain.invoke(query)
            
            # Save to memory after successful response
            self.memory.add(session_id, HumanMessage(content=query))
            self.memory.add(session_id, AIMessage(content=response))
            
            return response
            
        except Exception as e:
            return f"Error processing your question: {str(e)}"

if __name__ == "__main__":
    rag = RAGPipeline()
    
    query1 = "I am sharif. What is the full form of K12HSN?"
    query2 = "What is my name"
    
    print("Testing RAG Pipeline with LCEL...")
    print("=" * 50)
    
    response1 = rag.ask(query1)
    print(f"Q1: {query1}")
    print(f"A1: {response1}")
    print("-" * 50)
    
    response2 = rag.ask(query2)
    print(f"Q2: {query2}")
    print(f"A2: {response2}")