import os
from config import Config
from tools.base_tool import BaseTool
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from dotenv import load_dotenv
load_dotenv()

class LLMInstructionTool(BaseTool):
    def __init__(self):
        super().__init__(
            name = "llm_instruction", 
            description = (
                "Handles creative and instructional tasks using an LLM. "
                "Use this tool for tasks like summarizing, rewriting, poem generation, storytelling, or following general instructions "
                "when no specific tool is applicable."
            )
        )
        self.llm = ChatGroq(
            model = Config.LLM_MODEL, 
            api_key = os.getenv("GROQ_API_KEY"), 
            temperature = Config.TEMPERATURE,
        )
    def run(self, input_data: str) -> str:
        if not input_data.strip():
            return "Error: Empty input for LLM Tool"
        
        try:
            response = self.llm.invoke([HumanMessage(content=input_data)])
            return response.content.strip()
        except Exception as e:
            return f"Failed to run LLM tool: {str(e)}"

# === For standalone testing ===
if __name__ == "__main__":
    tool = LLMInstructionTool()
    test_input = "Rewrite this in a more formal tone.. Hey there! Just wanted to say thanks for your help yesterday. It really meant a lot."
    result = tool.run(test_input)
    print(result)
