from typing import Dict, List
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

class MemoryManager:
    def __init__(self):
        self.sessions: Dict[str, List[BaseMessage]] = {}

    def get(self, session_id:str = "default") -> List[BaseMessage]:
        if session_id not in self.sessions:
            self.sessions[session_id] = []
        return self.sessions[session_id]

    def add(self, session_id: str, message: BaseMessage):
        """Appends a message to the session memory."""
        if session_id not in self.sessions:
            self.sessions[session_id] = []
        self.sessions[session_id].append(message)
    
    def clear(self, session_id:str = "default"):
        if session_id in self.sessions:
            self.sessions[session_id] = []

    def list_session(self) -> List[str]:
        return list(self.sessions.keys())
    
if __name__ == "__main__":
    memory = MemoryManager()

    memory.add("add1", HumanMessage(content="What is langchain"))
    memory.add("add1", AIMessage(content="langchain is a framework"))

    print("\n chat history for add1")
    for msg in memory.get("add1"):
        role = "User" if isinstance(msg, HumanMessage) else "Assistant"
        print(f"role: {role}, messages: {msg.content}")

    print(memory.list_session())

    memory.clear("add1")
    print(memory.get("add1"))