# PDF Chat with AWS Bedrock

A Retrieval-Augmented Generation (RAG) application that allows you to chat with your PDF documents using AWS Bedrock's LLMs.

## 🌟 Features

- 📄 Process multiple PDF documents
- 🤖 Multiple AI models: Amazon Titan and Meta Llama3
- 🔍 Semantic search using FAISS vector store
- 💬 Interactive chat interface with Streamlit
- 🔒 Secure credential management with .env

## 🏗️ Architecture

```
├── app.py                  # Streamlit UI
├── bedrock_config.py       # AWS Bedrock configuration
├── data_processing.py      # PDF loading and vector store
├── rag_chain.py           # RAG chain setup
├── requirements.txt       # Python dependencies
├── .env                   # Environment variables (not in git)
├── .gitignore            # Git ignore file
├── data/                 # PDF files directory
└── faiss_index/          # Vector store (auto-generated)
```

## 📋 Prerequisites

- Python 3.9 - 3.11
- AWS Account with Bedrock access
- AWS credentials configured

## 🚀 Installation

1. **Clone the repository**
```bash
git clone <your-repo-url>
cd RAG_AWS
```

2. **Create virtual environment**
```bash
python -m venv venv
# On Windows
venv\Scripts\activate
# On Mac/Linux
source venv/bin/activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Configure AWS credentials**

Create a `.env` file in the project root:
```env
AWS_ACCESS_KEY_ID=your_access_key_here
AWS_SECRET_ACCESS_KEY=your_secret_key_here
AWS_DEFAULT_REGION=us-east-1
```

Or configure using AWS CLI:
```bash
aws configure
```

5. **Request Bedrock model access**
- Go to AWS Console → Amazon Bedrock
- Navigate to "Model access"
- Request access to:
  - Amazon Titan Text models
  - Meta Llama3 models (optional)

## 📖 Usage

1. **Add PDF files**
   - Create a `data/` folder in the project root
   - Place your PDF files in the `data/` folder

2. **Run the application**
```bash
streamlit run app.py
```

3. **Use the interface**
   - Click "Update Vector Store" in the sidebar to process PDFs
   - Enter your question in the text input
   - Choose between Titan or Llama3 models
   - View the AI-generated response

## 🔧 Configuration

### Changing Models

Edit `bedrock_config.py` to use different models:

```python
# Available Titan models
model_id="amazon.titan-text-express-v1"
model_id="amazon.titan-text-premier-v1:0"

# Available Llama models
model_id="meta.llama3-70b-instruct-v1:0"
model_id="meta.llama3-8b-instruct-v1:0"
```

### Adjusting Chunk Size

Edit `data_processing.py`:

```python
def split_documents(documents, chunk_size=10000, chunk_overlap=1000):
```

### Modifying Prompt

Edit `rag_chain.py`:

```python
PROMPT_TEMPLATE = """
Your custom prompt here...
"""
```

## 📁 Project Structure

- **app.py**: Streamlit frontend interface
- **bedrock_config.py**: AWS Bedrock client and model configuration
- **data_processing.py**: PDF loading, text splitting, and vector store management
- **rag_chain.py**: RAG chain creation and query processing

## 🔐 Security Notes

- Never commit `.env` file to Git
- Keep AWS credentials secure
- Use IAM roles when deploying to production
- Review AWS Bedrock pricing before heavy use

## 🐛 Troubleshooting

### No module named 'langchain_aws'
```bash
pip install langchain-aws
```

### Model access denied
- Request model access in AWS Bedrock Console
- Wait 15-30 minutes for approval

### Region error
- Ensure AWS region is set in `.env` or AWS config
- Use regions where Bedrock is available (us-east-1, us-west-2, ap-south-1)

### FAISS index not found
- Click "Update Vector Store" button first
- Ensure PDF files are in the `data/` folder

## 📊 Cost Estimation

AWS Bedrock charges based on:
- Input tokens
- Output tokens
- Model type

Approximate costs (as of 2024):
- Titan Text: $0.0003 - $0.0008 per 1K tokens
- Llama3 70B: $0.00195 per 1K tokens

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📝 License

This project is licensed under the MIT License.

## 🙏 Acknowledgments

- AWS Bedrock
- LangChain
- Streamlit
- FAISS

## 📧 Contact

For questions or support, please open an issue on GitHub.