# 🚀 Advanced Autonomous Researcher v3.0

An intelligent, multi-agent research assistant built with **LangGraph**, **LangChain**, and **Python**. This tool autonomously plans research, gathers data from the web using **Tavily**, critiques its own findings, and compiles a professional PDF report.

It supports **OpenAI (GPT-4o)** and **Google Gemini** models dynamically.

---

## ✨ Features

* **🧠 Autonomous Planning:** Breaks down complex topics into specific, parallel search queries.
* **🕵️ Parallel Research:** Uses `asyncio` to execute multiple search agents simultaneously for speed.
* **🧐 Self-Correction:** A "Reviewer" agent critiques the draft. If it's insufficient, the system re-plans and researches again.
* **📄 PDF Generation:** Robust conversion from Markdown to a formatted PDF using `ReportLab` and `BeautifulSoup`.
* **🔌 Model Agnostic:** Choose between OpenAI (GPT-4o) or Google Gemini (Flash/Pro) at runtime.
* **💾 Memory:** Uses LangGraph state management to maintain context across revisions.

---

## 🛠️ Prerequisites

You will need API keys for the following services:

1.  **OpenAI API Key** (Optional, if using GPT-4o)
2.  **Google Gemini API Key** (Optional, if using Gemini)
3.  **Tavily API Key** (Required for web search) - [Get one here](https://tavily.com/)

---

## 📦 Installation

1.  **Clone or Download** this repository.

2.  **Create a Virtual Environment** (Recommended):
    ```bash
    python -m venv venv
    # Windows
    venv\Scripts\activate
    # Mac/Linux
    source venv/bin/activate
    ```

3.  **Install Dependencies**:
    ```bash
    pip install langchain langchain-openai langchain-google-genai langgraph tavily-python reportlab beautifulsoup4 markdown pydantic python-dotenv
    ```

---

## ⚙️ Configuration

Create a `.env` file in the root directory of the project and add your API keys:

```env
# Required for Search
TAVILY_API_KEY=tvly-xxxxxxxxxxxxxxxxx

# At least one LLM key is required
OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxxxx
GOOGLE_API_KEY=AIzaSyxxxxxxxxxxxxxxx