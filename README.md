# News article summarizer (Groq)

`news_summarizer.py` downloads a news article from a URL with [newspaper3k](https://github.com/codelucas/newspaper), splits the body into chunks, and summarizes it with a LangChain **map–reduce** chain backed by **Groq** (`ChatGroq`).

## What the script does

1. **Python 3.12 + `multiprocess`:** On import, wraps `multiprocess.resource_tracker.ResourceTracker._stop_locked` so shutdown does not crash when `RLock` lacks `_recursion_count` (see [Common issues](#common-issues)).
2. Loads environment variables from `.env` via `load_dotenv()` (default: current working directory).
3. Builds a `NewsArticleSummarizer` with your Groq key and model name (default `llama-3.1-8b-instant`).
4. Fetches and parses the article with newspaper3k (`Article`).
5. Splits text with `RecursiveCharacterTextSplitter` (chunk size **2000**, overlap **200**; `length_function=len` so chunk size is in **characters**).
6. Registers **`custom_get_token_ids`** on `ChatGroq` with a small local estimator (**~4 characters per token**, `ceil(len(text) / 4)`), so LangChain avoids the Hugging Face GPT-2 tokenizer fallback and map–reduce collapse uses a reasonable token length without extra packages.
7. Runs `load_summarize_chain` with `chain_type="map_reduce"`, custom map/combine prompts, and `verbose` when `NEWS_SUMMARIZER_VERBOSE` is set.
8. Normalizes the chain result with `_chain_result_to_parts` into a plain **`summary`** string plus optional **`source_documents`** (map-step chunks).

## Prerequisites

- Python 3.10+ (tested with 3.12).
- Network access for downloading the article and calling Groq.
- A [Groq](https://console.groq.com/) API key.

## Environment variables

Create `.env` in this directory (or ensure `load_dotenv()` can find it from your working directory):

```env
GROQ_API_KEY=your_groq_api_key_here
```

Optional:

```env
NEWS_SUMMARIZER_VERBOSE=true
```

When set to `1`, `true`, or `yes` (case-insensitive), the map–reduce chain runs with `verbose=True` so LangChain prints intermediate steps.

## Install dependencies

From this directory:

```bash
pip install -U \
  python-dotenv \
  newspaper3k \
  lxml-html-clean \
  langchain-classic \
  langchain-groq \
  langchain-core \
  langchain-text-splitters
```

`langchain-groq` pulls in compatible `langchain-core` versions; keep installs aligned if you see import errors. The LangChain stack may install **`multiprocess`** transitively; the script does not list it separately.

## Run the example

```bash
python news_summarizer.py
```

The built-in `main()` uses a fixed sample URL, constructs `NewsArticleSummarizer` with `GROQ_API_KEY` from the environment, calls `summarize(..., summary_type="detailed")`, and prints via `_print_summary_result`.

## Use in your own code

```python
from news_summarizer import NewsArticleSummarizer

summarizer = NewsArticleSummarizer(
    api_key=None,  # or pass explicitly; otherwise uses GROQ_API_KEY from the environment
    model_name="llama-3.1-8b-instant",
)
out = summarizer.summarize("https://example.com/article", summary_type="detailed")
```

`summary_type` can be `"detailed"` or `"concise"`; the map and combine prompts switch accordingly.

### Return value of `summarize`

On success, you get a dictionary with:

| Key | Meaning |
|-----|--------|
| `title` | Article title |
| `authors` | List of author strings |
| `publish_date` | Parsed publish datetime or `None` |
| `summary` | Final summary text (from `output_text` / `text` when the chain returns a dict) |
| `source_documents` | List of `Document` chunks used in the map step (may be empty) |
| `url` | The URL you passed in |
| `model_info` | `{"type": "groq", "name": "<model_name>"}` |

On fetch failure:

```python
{"error": "Failed to fetch article"}
```

## Common issues

- **`Groq API key is required`** — Set `GROQ_API_KEY` in `.env` or pass `api_key=` into `NewsArticleSummarizer` (see the `ValueError` message in code).
- **Article download or parse errors** — Check the URL, network, and that `newspaper3k` / `lxml-html-clean` are installed.
- **LangChain import errors** — Install the stack above; `load_summarize_chain` lives in `langchain-classic`.
- **`ValueError: A single document was longer than the context length`** — Usually means LangChain’s token estimate for a collapsed prompt is too large relative to the model context. The script uses a **heuristic** token count (`~4` chars per token); if this still happens for very long combine steps, try a shorter article, smaller `chunk_size`, or a model with a larger context window.
- **Python 3.12 + `multiprocess` at exit (`_recursion_count`)** — `multiprocess.resource_tracker.ResourceTracker._stop_locked` calls `_recursion_count()` on `RLock`, which is missing on 3.12. The script replaces `_stop_locked` with a wrapper that calls the original implementation and **ignores** `AttributeError` whose message mentions `_recursion_count`. That avoids the noisy “Exception ignored in … `ResourceTracker.__del__`” traceback on exit. It does not change summarization results. (Monkeypatching `_thread.RLock` is not viable on 3.12 because that type is immutable.)
