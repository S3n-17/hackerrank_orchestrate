# Support Triage Agent

This is a terminal-based AI agent for triaging support tickets across HackerRank, Claude, and Visa ecosystems.

## Installation

1. Install Python 3.8+
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Set environment variables for API keys (optional - agent works with rule-based fallback):
   - `OPENAI_API_KEY` for OpenAI API
   - `ANTHROPIC_API_KEY` for Anthropic Claude

## Usage

Run the agent:
```bash
python main.py
```

This will process `../support_tickets/support_tickets.csv` and write outputs to `../support_tickets/output.csv`.

## Architecture

- **Retrieval**: Loads and indexes 774+ support documents from the corpus
- **Classification**: 
  - LLM-powered analysis (if API keys provided) with RAG
  - Rule-based fallback using keyword matching and document retrieval
- **Decision**: Intelligent escalation for sensitive/security issues
- **Response Generation**: Context-aware responses using retrieved corpus

## Features

- **Corpus-Aware**: Uses retrieved support documents for better categorization
- **Security-First**: Automatically escalates sensitive issues (passwords, billing, security)
- **Fallback Robust**: Works without API keys using rule-based classification
- **Deterministic**: Consistent results for reproducibility

## Dependencies

- openai (optional)
- anthropic (optional)
- pandas
- numpy
- python-dotenv</content>
<parameter name="filePath">c:\Users\senju\Downloads\hr_proj\code\README_new.md