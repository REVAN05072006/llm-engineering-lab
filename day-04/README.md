# Day 4 — Gemini API Migration

## Objective
Migrate the four Day 3 prompt-engineering experiments
from the OpenAI API to Google's Gemini API.

## Experiments
1. Zero-shot prompting
2. Few-shot prompting
3. Structured-output prompting
4. Untrusted-input handling

## Technology
- Python
- Google GenAI SDK
- python-dotenv

## Setup

Install dependencies:

    pip install -r requirements.txt

Create a local .env file:

    GEMINI_API_KEY=your_api_key
    GEMINI_MODEL=your_model

Run:

    python prompt_patterns.py

## Security
API credentials are stored locally in .env.
The .env file is excluded from Git.
