import os
from math import ceil
from typing import Any, Optional, Union

# --- DEFINITIVE PATCH START ---
# Silencing the Python 3.12 compatibility error in the multiprocess module
import multiprocess.resource_tracker

_original_stop_locked = multiprocess.resource_tracker.ResourceTracker._stop_locked

def _safe_stop_locked(self):
    try:
        _original_stop_locked(self)
    except AttributeError as e:
        if "_recursion_count" in str(e):
            pass  # Ignore the Python 3.12 RLock error safely
        else:
            raise

multiprocess.resource_tracker.ResourceTracker._stop_locked = _safe_stop_locked
# --- DEFINITIVE PATCH END ---

from dotenv import load_dotenv
from langchain_classic.chains.summarize import load_summarize_chain
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from newspaper import Article

load_dotenv()


def _stable_token_ids(text: str) -> list[int]:
    """Approximate token IDs without external tokenizer dependencies.

    Uses ~4 characters per token as a practical estimate for prompt sizing.
    """
    estimated_tokens = max(1, ceil(len(text) / 4))
    return list(range(estimated_tokens))


def _chain_result_to_parts(
    chain_result: Union[str, dict[str, Any]],
) -> tuple[str, list[Document]]:
    """Map-reduce chains return a dict with output_text and input_documents (LC 0.2+)."""
    if isinstance(chain_result, dict):
        text = chain_result.get("output_text") or chain_result.get("text") or ""
        docs = chain_result.get("input_documents") or []
        return (str(text).strip(), list(docs))
    return (str(chain_result).strip(), [])


class NewsArticleSummarizer:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "llama-3.1-8b-instant",
    ):
        """
        Args:
            api_key: Groq API key (optional if GROQ_API_KEY is set in the environment)
            model_name: Groq chat model id
        """
        self.model_type = "groq"
        self.model_name = model_name

        key = api_key or os.getenv("GROQ_API_KEY")
        if not key:
            raise ValueError(
                "Groq API key is required: pass api_key=... or set GROQ_API_KEY in the environment"
            )
        os.environ["GROQ_API_KEY"] = key
        
        # Initialize the language model
        self.llm = ChatGroq(
            model_name=model_name,
            temperature=0,
            max_retries=2,
            custom_get_token_ids=_stable_token_ids,
        )

        # Initialize text splitter for handling long articles efficiently
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=2000, chunk_overlap=200, length_function=len
        )

    def fetch_article(self, url: str) -> Optional[Article]:
        """
        Fetch and parse article content using the newspaper3k library.
        """
        try:
            article = Article(url)
            article.download()
            article.parse()
            return article
        except Exception as e:
            print(f"Error fetching article: {e}")
            return None

    def create_documents(self, text: str) -> list[Document]:
        """
        Convert plain text into LangChain Document objects.
        """
        texts = self.text_splitter.split_text(text)
        docs = [Document(page_content=t) for t in texts]
        return docs

    def summarize(self, url: str, summary_type: str = "detailed") -> dict:
        """
        Main pipeline to fetch, process, and summarize the article.
        """
        # Fetch the article from the given URL
        article = self.fetch_article(url)
        if not article:
            return {"error": "Failed to fetch article"}

        # Convert the article text into chunks
        docs = self.create_documents(article.text)

        # Define map and combine prompts based on the requested summary type
        if summary_type == "detailed":
            map_prompt_template = """Write a detailed summary of the following text:
            "{text}"
            DETAILED SUMMARY:"""

            combine_prompt_template = """Write a detailed summary of the following text that combines the previous summaries:
            "{text}"
            FINAL DETAILED SUMMARY:"""
        else:  # concise summary
            map_prompt_template = """Write a concise summary of the following text:
            "{text}"
            CONCISE SUMMARY:"""

            combine_prompt_template = """Write a concise summary of the following text that combines the previous summaries:
            "{text}"
            FINAL CONCISE SUMMARY:"""

        # Create LangChain PromptTemplates
        map_prompt = PromptTemplate(
            template=map_prompt_template, input_variables=["text"]
        )

        combine_prompt = PromptTemplate(
            template=combine_prompt_template, input_variables=["text"]
        )

        # Create and execute the map-reduce summarization chain
        chain = load_summarize_chain(
            llm=self.llm,
            chain_type="map_reduce",
            map_prompt=map_prompt,
            combine_prompt=combine_prompt,
            verbose=os.environ.get("NEWS_SUMMARIZER_VERBOSE", "").lower()
            in ("1", "true", "yes"),
        )

        chain_out = chain.invoke(docs)
        summary_text, source_docs = _chain_result_to_parts(chain_out)

        # Return the structured result
        return {
            "title": article.title,
            "authors": article.authors,
            "publish_date": article.publish_date,
            "summary": summary_text,
            "source_documents": source_docs,
            "url": url,
            "model_info": {"type": self.model_type, "name": self.model_name},
        }


def _print_summary_result(summary: dict, label: str) -> None:
    """Helper function to print the summary results to the console."""
    print(f"\n{label} Summary:")
    print("-" * 50)
    if "error" in summary:
        print(f"Error: {summary['error']}")
        return
    
    print(f"Title: {summary['title']}")
    print(f"Authors: {', '.join(summary['authors'])}")
    print(f"Published: {summary['publish_date']}")
    print(
        f"Model: {summary['model_info']['type']} - {summary['model_info']['name']}"
    )
    print(f"Summary:\n{summary['summary']}")
    
    chunks = summary.get("source_documents") or []
    if chunks:
        print("\nFirst chunk (map input):")
        print(chunks[0].page_content)
        if len(chunks) > 1:
            print("\nSecond chunk (map input):")
            print(chunks[1].page_content)


def main():
    url = "https://www.artificialintelligence-news.com/news/us-china-ai-chip-race-cambricons-first-profit-lands/"

    summarizer = NewsArticleSummarizer(
        api_key=os.getenv("GROQ_API_KEY"),
        model_name="llama-3.1-8b-instant",
    )

    print("\nGenerating summary...")
    result = summarizer.summarize(url, summary_type="detailed")
    _print_summary_result(result, "Article")


if __name__ == "__main__":
    main()