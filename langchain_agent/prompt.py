"""The prompt template: the messages stay the same, only the question changes."""

from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are an AI agent engineering teacher."),
        ("human", "{question}"),
    ]
)
