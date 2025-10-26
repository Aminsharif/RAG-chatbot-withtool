import os
from dotenv import load_dotenv
load_dotenv()

from config import Config
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage

class GroqLLM:
    def __init__(self):
        self.groq_api_key =  os.getenv("GROQ_API_KEY")
        if not self.groq_api_key:
            raise ValueError("Groq api key not found in environment variable")
        
        self.model_name = Config.LLM_MODEL
        self.temperature = Config.TEMPERATURE
        self.groq_client = self._initialize_client()
    
    def _initialize_client(self):
        return ChatGroq(
            model=self.model_name, 
            api_key=self.groq_api_key, 
            temperature=self.temperature
            )
    
    def get_llm(self):
        return self.groq_client
    
if __name__ == "__main__":
    groq_llm = GroqLLM()
    llm = groq_llm.get_llm()
    response = llm.invoke([HumanMessage(content="explain langsmith with 3 sentence")])
    print("groq response: \n", response.content)