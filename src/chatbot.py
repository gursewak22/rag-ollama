"""
Main chatbot module using Ollama (fully offline).
"""

from typing import List, Tuple
from dataclasses import dataclass

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from src.retriever import Retriever
from src.vector_store import VectorStore
from src.config import config
from src.web_search import WebSearcher


@dataclass
class ChatResponse:
    """Structured chat response."""
    answer: str
    sources: List[Document]
    context_used: str


class RAGChatbot:
    """RAG-powered chatbot using Ollama."""

    SYSTEM_PROMPT = """You are a helpful assistant for question-answering tasks.
Use the following pieces of retrieved context to answer the question.
If you don't know the answer, say that you don't know.
Be concise and accurate.

Context:
{context}"""

    SYSTEM_PROMPT_WITH_WEB = """You are a helpful assistant for question-answering tasks.
Use the following pieces of retrieved context to answer the question.
The context includes both local documents and web search results.
If you don't know the answer, say that you don't know.
Be concise and accurate. When using web search results, mention that the information comes from the web.

Context:
{context}"""

    def __init__(
        self,
        model_name: str = None,
        temperature: float = None,
        enable_web_search: bool = False,
    ):
        self.model_name = model_name or config.LLM_MODEL
        self.temperature = temperature if temperature is not None else config.TEMPERATURE
        self.retriever = Retriever()
        self.enable_web_search = enable_web_search
        self.web_searcher = WebSearcher() if enable_web_search else None
        self._llm = None
    
    @property
    def llm(self):
        """Lazy initialization of LLM."""
        if self._llm is None:
            self._llm = ChatOllama(
                model=self.model_name,
                temperature=self.temperature,
            )
        return self._llm
    
    def chat(self, question: str) -> ChatResponse:
        """Generate a response to a question using RAG with LCEL."""
        # Retrieve relevant context and sources
        context, sources = self.retriever.get_context_for_query(question)

        # Build prompt template
        prompt = ChatPromptTemplate.from_messages([
            ("system", self.SYSTEM_PROMPT),
            ("human", "{input}"),
        ])

        # Create LCEL chain: prompt | llm | output parser
        rag_chain = (
            {"context": lambda _: context, "input": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )

        # Get response
        answer = rag_chain.invoke(question)

        return ChatResponse(
            answer=answer,
            sources=sources,
            context_used=context,
        )
    
    def simple_chat(self, question: str) -> ChatResponse:
        """Simpler chat without full chain (more control)."""
        # Get context from local documents
        context, sources = self.retriever.get_context_for_query(question)

        # Add web search results if enabled
        web_context = ""
        if self.enable_web_search and self.web_searcher:
            try:
                web_results = self.web_searcher.search_and_summarize(question, num_results=3)
                if web_results and "No web search results found" not in web_results:
                    web_context = f"\n\nWeb Search Results:\n{web_results}"
            except Exception as e:
                print(f"Web search error: {e}")

        # Combine contexts
        combined_context = context + web_context if web_context else context

        # Choose appropriate prompt
        system_prompt = self.SYSTEM_PROMPT_WITH_WEB if web_context else self.SYSTEM_PROMPT

        # Build prompt
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}"),
        ])

        # Format and invoke
        messages = prompt.format_messages(context=combined_context, input=question)
        response = self.llm.invoke(messages)

        return ChatResponse(
            answer=response.content,
            sources=sources,
            context_used=combined_context,
        )


if __name__ == "__main__":
    print("Testing RAG Chatbot with Ollama...")
    print(f"Model: {config.LLM_MODEL}")
    print("Make sure Ollama is running!\n")
    
    chatbot = RAGChatbot()
    
    question = "What is this document about?"
    print(f"Q: {question}")
    print("-" * 40)
    
    response = chatbot.simple_chat(question)
    print(f"A: {response.answer}")
    print(f"\nSources: {[doc.metadata.get('source') for doc in response.sources]}")
