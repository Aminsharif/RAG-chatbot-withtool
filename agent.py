import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import warnings
import re
from config import Config
from dotenv import load_dotenv
from llm.groq_llm import GroqLLM
from tool_registry import ToolRegistry
from memory.chat_memory import MemoryManager
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
warnings.filterwarnings("ignore", category=DeprecationWarning)

load_dotenv()



# Simple usage version
class Agent:
    def __init__(self, max_iterations: int = 3):
        self.llm = GroqLLM().get_llm()
        self.registry = ToolRegistry()
        self.tools = self.registry.all()
        self.memory = MemoryManager()
        self.max_iterations = max_iterations
        self.system_prompt = self.load_prompt(Config.AGENT_PROMPT)

    def load_prompt(self, path: str) -> str:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    def get_chat_history(self) -> str:
        """Get formatted chat history from memory"""
        session_id = Config.SESSION_ID
        history_messages = self.memory.get(session_id)
        
        if not history_messages:
            return ""
        
        formatted_history = []
        for msg in history_messages:
            if isinstance(msg, HumanMessage):
                formatted_history.append(f"User: {msg.content}")
            elif isinstance(msg, AIMessage):
                formatted_history.append(f"Assistant: {msg.content}")
        
        return "\n".join(formatted_history)

    def run_tool(self, tool_name: str, tool_input: str) -> str:
        """Run a tool by name"""
        tool = self.registry.get_tool(tool_name)
        return tool.run(tool_input) if tool else f"Tool {tool_name} not found"

    def run(self, query: str) -> str:
        """Simple agent run method"""
        session_id = Config.SESSION_ID
        
        # Get chat history
        chat_history = self.get_chat_history()
        
        # Build prompt with tools and history
        tool_descriptions = "\n".join([f"- {tool.name}: {tool.description}" for tool in self.tools.values()])
        
        prompt = f"""
                {self.system_prompt}

                Conversation History:
                {chat_history}

                Available Tools:
                {tool_descriptions}

                Current Question: {query}

                Think step by step and use tools if needed. Provide your final answer.
            """
        
        try:
            response = self.llm.invoke(prompt).content
            
            # Save to memory
            self.memory.add(session_id, HumanMessage(content=query))
            self.memory.add(session_id, AIMessage(content=response))
            
            return response
        except Exception as e:
            error_msg = f"Error: {str(e)}"
            self.memory.add(session_id, HumanMessage(content=query))
            self.memory.add(session_id, AIMessage(content=error_msg))
            return error_msg


# Test the agent
if __name__ == "__main__":
    # Use the simple agent for basic testing
    agent = Agent()
    
    print("🛠️ AVAILABLE TOOLS:")
    for tool_name, tool in agent.tools.items():
        print(f"  🔹 {tool_name}: {tool.description}")
    
    # Test queries - no need to manage history manually
    test_queries = [
        "What is 15 * 8?",
        "Can you tell me about artificial intelligence?",
        "What's the weather in London?",
        "What is the full form of K12HSN?"
    ]
    
    for i, query in enumerate(test_queries):
        print(f"\n{'#' * 80}")
        print(f"🧪 QUERY {i+1}: {query}")
        print(f"{'#' * 80}")
        
        response = agent.run(query)
        print(f"✅ RESPONSE: {response}")
        
        # Show current conversation
        print(f"\n💬 CONVERSATION HISTORY:")
        print(agent.get_chat_history())