# Enterprise RAG System

A production-ready Retrieval-Augmented Generation (RAG) system for enterprise policy queries using Azure OpenAI and FAISS vector search.

## Features

- **Azure OpenAI Integration**: Uses GPT models for intelligent query understanding and answer generation
- **Vector Search**: FAISS-based semantic search for retrieving relevant policies
- **FastAPI Backend**: RESTful API with async support
- **Modular Architecture**: Clean separation of concerns for RAG pipeline and API layer
- **Docker Ready**: Production-grade containerization
- **Enterprise Policies**: Pre-loaded sample policies for work hours, leave, and security

## Architecture

```
Enterprise RAG System
├── Data Loading (data.txt)
├── Embedding Generation (Azure OpenAI)
├── Vector Indexing (FAISS)
├── Semantic Search
├── Context Retrieval
└── Answer Generation (Azure OpenAI)
```

## Prerequisites

### For Local Development

- Python 3.11+
- Azure OpenAI account with deployment
- API keys and endpoints

### For Docker

- Docker installed and running
- Docker Compose (optional)

## Setup Instructions

### 1. Clone or Copy Project

```bash
cd enterprise-rag
```

### 2. Configure Environment Variables

Create a `.env` file by copying the example:

```bash
cp .env.example .env
```

Edit `.env` with your Azure OpenAI credentials:

```env
# Required
AZURE_OPENAI_API_KEY=your-api-key-here
AZURE_OPENAI_ENDPOINT=https://your-resource-name.openai.azure.com/
AZURE_OPENAI_DEPLOYMENT=gpt-4  # or gpt-35-turbo
AZURE_EMBEDDING_DEPLOYMENT=text-embedding-ada-002

# Optional
LOG_LEVEL=INFO
FAISS_INDEX_PATH=./faiss_index.bin
MAX_TOKENS=2000
TEMPERATURE=0.7
```

#### Getting Azure OpenAI Credentials

1. Go to [Azure Portal](https://portal.azure.com)
2. Create or navigate to your OpenAI resource
3. Get API key from "Keys and Endpoint" section
4. Copy your endpoint URL (format: `https://resource-name.openai.azure.com/`)
5. Create deployments for:
   - Chat model (GPT-4 or GPT-3.5-turbo)
   - Embedding model (text-embedding-ada-002)

### 3. Install Dependencies (Local)

```bash
# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Running the Application

### Local Execution

```bash
# Make sure .env is configured and venv is activated

# Option 1: Run FastAPI app directly
python app.py

# Option 2: Use uvicorn directly
uvicorn app:app --reload --host 0.0.0.0 --port 8000

# The API will be available at http://localhost:8000
```

### First Run

On first run, the system will:
1. Load policies from `data.txt`
2. Generate embeddings using Azure OpenAI
3. Build and save FAISS index to `faiss_index.bin`

⏱️ **Note**: Initial index building takes 2-5 minutes depending on data size and Azure API latency.

### Docker Execution

#### Build Image

```bash
# Build the Docker image
docker build -t enterprise-rag:latest .
```

#### Run Container

```bash
# Run with environment variables
docker run -d \
  -p 8000:8000 \
  -e AZURE_OPENAI_API_KEY=your-key \
  -e AZURE_OPENAI_ENDPOINT=your-endpoint \
  -e AZURE_OPENAI_DEPLOYMENT=gpt-4 \
  -e AZURE_EMBEDDING_DEPLOYMENT=text-embedding-ada-002 \
  --name enterprise-rag \
  enterprise-rag:latest

# Or use .env file
docker run -d \
  -p 8000:8000 \
  --env-file .env \
  --name enterprise-rag \
  enterprise-rag:latest
```

#### Docker Compose

Create `docker-compose.yml`:

```yaml
version: '3.8'

services:
  rag-api:
    build: .
    ports:
      - "8000:8000"
    env_file:
      - .env
    environment:
      - PYTHONUNBUFFERED=1
    volumes:
      - ./faiss_index.bin:/app/faiss_index.bin
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/"]
      interval: 30s
      timeout: 10s
      retries: 3
```

Run with compose:

```bash
docker-compose up -d
```

## API Endpoints

### 1. Health Check

```bash
GET /
```

Response:
```json
{
  "status": "healthy",
  "message": "Enterprise RAG API is running"
}
```

### 2. Ask Policy Question (GET)

```bash
GET /ask?q=What%20are%20the%20work%20hours?
```

Response:
```json
{
  "query": "What are the work hours?",
  "answer": "According to company policy, standard working hours are Monday to Friday from 9:00 AM to 5:00 PM...",
  "sources": [
    {
      "text": "Standard Working Hours: Monday to Friday: 9:00 AM to 5:00 PM...",
      "relevance_score": 0.45
    }
  ]
}
```

### 3. Ask Policy Question (POST)

```bash
POST /ask
Content-Type: application/json

{
  "query": "What is the maternity leave policy?"
}
```

### 4. Search for Policies

```bash
GET /search?q=leave%20policy
```

Response:
```json
{
  "query": "leave policy",
  "results": [
    {
      "text": "Annual Leave: Years 0-2: 15 days per year...",
      "similarity_score": 0.42,
      "full_text": "..."
    }
  ]
}
```

### 5. System Information

```bash
GET /info
```

Response:
```json
{
  "status": "running",
  "documents_loaded": 24,
  "index_built": true,
  "api_version": "1.0.0",
  "deployment": "gpt-4"
}
```

## Testing the API

### Using curl

```bash
# Health check
curl http://localhost:8000/

# Ask a question
curl "http://localhost:8000/ask?q=What%20are%20the%20work%20hours?"

# Search policies
curl "http://localhost:8000/search?q=security%20policy"

# Get system info
curl http://localhost:8000/info
```

### Using Python

```python
import requests

BASE_URL = "http://localhost:8000"

# Ask a question
response = requests.get(
    f"{BASE_URL}/ask",
    params={"q": "What is the annual leave policy?"}
)
print(response.json())

# Post query
response = requests.post(
    f"{BASE_URL}/ask",
    json={"query": "What is the security policy?"}
)
print(response.json())
```

## Project Structure

```
enterprise-rag/
├── app.py                 # FastAPI application
├── rag.py                 # RAG engine and logic
├── data.txt              # Enterprise policies data
├── requirements.txt      # Python dependencies
├── .env.example          # Environment variables template
├── .gitignore           # Git ignore rules
├── Dockerfile            # Docker configuration
├── README.md             # This file
└── faiss_index.bin       # Generated FAISS index (created on first run)
```

## Configuration

### Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `AZURE_OPENAI_API_KEY` | Yes | Azure OpenAI API key |
| `AZURE_OPENAI_ENDPOINT` | Yes | Azure OpenAI endpoint URL |
| `AZURE_OPENAI_DEPLOYMENT` | Yes | GPT model deployment name |
| `AZURE_EMBEDDING_DEPLOYMENT` | Yes | Embedding model deployment name |
| `LOG_LEVEL` | No | Logging level (default: INFO) |
| `FAISS_INDEX_PATH` | No | Path to FAISS index file (default: ./faiss_index.bin) |
| `MAX_TOKENS` | No | Max tokens in response (default: 2000) |
| `TEMPERATURE` | No | Temperature for generation (default: 0.7) |

## Performance Tuning

### For Large Datasets

1. **Increase chunk size** in `rag.py` `_chunk_text()` method
2. **Use GPU-accelerated FAISS**: Install `faiss-gpu` instead of `faiss-cpu`
3. **Implement caching** for frequent queries
4. **Use FAISS GPU indexes** for faster search

### For Production

1. Use FAISS with GPUs
2. Implement query caching layer
3. Set up load balancing (multiple instances)
4. Use managed Azure services (App Service, Container Instances)
5. Implement rate limiting
6. Add authentication (Azure AD, API keys)

## Troubleshooting

### Azure Connection Issues

```
Error: Failed to connect to Azure OpenAI endpoint
```

**Solution**:
- Verify API key is correct
- Check endpoint URL format
- Ensure Azure resource is active
- Check firewall/network rules

### FAISS Index Not Loading

```
Error: Could not load existing index
```

**Solution**:
```bash
# Rebuild index
python -c "from rag import initialize_rag; initialize_rag(rebuild_index=True)"
```

### Out of Memory During Index Building

**Solution**:
- Reduce chunk size in `_chunk_text()`
- Use `faiss-gpu` for better memory management
- Process documents in batches

### Slow Embedding Generation

**Solution**:
- Use higher-tier Azure OpenAI deployment
- Implement batch embedding
- Cache embeddings

## Security Considerations

1. **Never commit `.env` files** with real credentials
2. **Use Azure Key Vault** for production credentials
3. **Enable authentication** on the API endpoint
4. **Use HTTPS** in production
5. **Implement rate limiting** to prevent abuse
6. **Run container as non-root** (already configured)
7. **Keep dependencies updated**: `pip install --upgrade -r requirements.txt`

## Production Deployment

### Azure App Service

```bash
# Install Azure CLI
npm install -g @azure/cli

# Login to Azure
az login

# Create resource group
az group create --name rg-enterprise-rag --location eastus

# Create App Service plan
az appservice plan create --name rag-plan --resource-group rg-enterprise-rag --sku B2 --is-linux

# Create web app
az webapp create --resource-group rg-enterprise-rag --plan rag-plan --name enterprise-rag --runtime "python|3.11"

# Deploy from local Git
git remote add azure <your-azure-git-url>
git push azure main
```

### Azure Container Instances

```bash
# Build and push to ACR (Azure Container Registry)
az acr build --registry <registry-name> --image enterprise-rag:latest .

# Deploy container
az container create \
  --resource-group rg-enterprise-rag \
  --name enterprise-rag \
  --image <registry-name>.azurecr.io/enterprise-rag:latest \
  --environment-variables AZURE_OPENAI_API_KEY=<key> \
  --ports 8000 \
  --cpu 2 --memory 4
```

## Development

### Code Structure

- **`rag.py`**: Core RAG logic
  - `EnterpriseRAG`: Main class with all RAG methods
  - `load_data()`: Load and chunk documents
  - `get_embedding()`: Generate embeddings
  - `build_faiss_index()`: Create vector index
  - `search()`: Retrieve relevant documents
  - `generate_answer()`: Create answers with context

- **`app.py`**: FastAPI application
  - `/`: Health check
  - `/ask`: Query endpoint
  - `/search`: Document search
  - `/info`: System information
  - Exception handling & lifecycle management

### Adding Custom Data

1. Edit `data.txt` with your policies
2. Rebuild FAISS index:
   ```bash
   python -c "from rag import initialize_rag; initialize_rag(rebuild_index=True)"
   ```

### Extending the System

- Implement database storage for documents
- Add authentication to endpoints
- Implement query logging and analytics
- Add streaming responses
- Support for multiple document formats (PDF, DOCX)

## License

This project is provided as-is for enterprise use.

## Support

For issues or questions, contact your enterprise IT team or cloud deployment team.

## References

- [Azure OpenAI Documentation](https://learn.microsoft.com/en-us/azure/ai-services/openai/)
- [FAISS Documentation](https://faiss.ai/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Python OpenAI SDK](https://github.com/openai/openai-python)