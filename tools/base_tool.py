from abc import ABC, abstractmethod

class BaseTool(ABC):
    """Abastract base class for all tools"""

    def __init__(self, name: str, description: str):
        """
        Initializes a tool with a name and descrption
        :param name: Name of tool(converted to lowercase for consistency)
        :param description: A brief description of tool.
        """

        if not isinstance(name, str):
            raise ValueError("Tool name must be a string.")
        
        self._name = name.lower() # Ensuring consistant tool name lowercase
        self._description = description

    @property
    def name(self)-> str:
        """Return the tool name"""
        return self._name
    
    @property
    def description(self) -> str:
        """Retun the Description"""
        return self._description
    
    @abstractmethod
    def run(self, query: str) -> str:
        """
        Abstract method that must be implemented by all tools.

        :param query: The input query for the tool.
        :return: The tool's response as a string.
        """
        pass
    