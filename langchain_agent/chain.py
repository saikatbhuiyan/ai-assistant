"""
The chain, written with LCEL's pipe operator: each step's output is the next
one's input.

    {"question": ...} -> prompt -> messages -> model -> AIMessage -> parser -> str
"""

from langchain_core.output_parsers import StrOutputParser

from langchain_agent.model import model
from langchain_agent.prompt import prompt

chain = prompt | model | StrOutputParser()
