# ⚡ NexusGit AI: Chat with GitHub Repositories

![NexusGit AI Dashboard](dashboard.png)

A professional Streamlit application that allows you to chat with any GitHub repository using Retrieval Augmented Generation (RAG). Powered by [LangChain](https://github.com/langchain-ai/langchain).

## ✨ Features

- **Multi-Backend Support**: Use OpenAI (GPT-4/GPT-3.5) or run locally with Ollama (Llama-3, etc.).
- **Modern Chat UI**: Native Streamlit chat experience with message history.
- **Easy Configuration**: Sidebar for API keys, model selection, and repository management.
- **Private Repo Support**: Securely use your GitHub Personal Access Token to index codebases.
- **Windows Optimized**: Uses `FAISS` and `LangChain` to ensure compatibility without requiring C++ Build Tools.

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/NexusGitAI.git
cd NexusGitAI
```

### 2. Install Dependencies
It is recommended to use a virtual environment.
```bash
pip install -r requirements.txt
```

### 3. Setup Environment Variables (Optional)
Copy `.env.example` to `.env` and fill in your keys for a smoother experience.
```bash
cp .env.example .env
```

### 4. Run the Application
```bash
streamlit run app.py
```

## 🛠️ Usage

1. **Select Backend**: Choose between OpenAI (Cloud) or Ollama (Local).
2. **Configure**: Provide your API Key or Ollama URL.
3. **GitHub Token**: A [Personal Access Token](https://github.com/settings/tokens) is required for the repository loader.
4. **Load Repository**: Enter the GitHub repository path (e.g., `owner/repo`) and click **Load Repository**.
5. **Chat**: Once indexing is complete, ask any question about the codebase in the chat input!

## 🔧 Prerequisites

- **Python 3.9+**
- **Ollama (Optional)**: If you want to run models locally, ensure [Ollama](https://ollama.com/) is installed and running.

## 📝 License
This project is licensed under the MIT License.
