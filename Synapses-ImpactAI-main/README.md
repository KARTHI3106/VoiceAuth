# VoiceAuth - AI Voice Detection API

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109+-green.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-red.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

**Production-grade REST API for AI-generated voice detection across 5 Indian languages**

[Features](#features) • [Quick Start](#quick-start) • [API Usage](#api-usage) • [Deployment](#deployment)

</div>

---


## Features

**Binary Classification** - Detects AI_GENERATED vs HUMAN voices with confidence scores

**Multi-Language Support** - Tamil, English, Hindi, Malayalam, Telugu

**Secure** - API key authentication with rate limiting

**Explainable** - Human-readable explanations for each classification

**Production Ready** - Docker, health checks, structured logging

**High Performance** - GPU acceleration support, optimized inference

---

## Quick Start

### Prerequisites

- Python 3.11+
- FFmpeg (for audio processing)
- CUDA (optional, for GPU acceleration)

### Installation

```bash
# Clone repository
git clone https://github.com/your-repo/voiceauth.git
cd voiceauth

# Windows Setup
setup_local.bat

# Mac/Linux Setup
chmod +x setup_local.sh run_server.sh
./setup_local.sh
```

### Generate API Key

```bash
python scripts/generate_api_key.py --save
```

### Run the Server

```bash
# Development mode
uvicorn app.main:app --reload --port 8000

# Production mode
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Verify Installation

```bash
curl http://localhost:8000/api/health
```

---

## API Usage

### Authentication

All detection requests require an API key in the header:

```
x-api-key: your_api_key_here
```

### Detect Voice

**Endpoint:** `POST /api/voice-detection`

**Request:**

```bash
curl -X POST http://localhost:8000/api/voice-detection \
  -H "Content-Type: application/json" \
  -H "x-api-key: sk_test_123456789" \
  -d '{
    "language": "Tamil",
    "audioFormat": "mp3",
    "audioBase64": "SUQzBAAAAAAAI1RTU0UAAAAPAAADTGF2ZjU2LjM2LjEwMAAAAAAA..."
  }'
```

**Response:**

```json
{
  "status": "success",
  "language": "Tamil",
  "classification": "AI_GENERATED",
  "confidenceScore": 0.91,
  "explanation": "Unnatural pitch consistency and robotic speech patterns detected"
}
```

### Supported Languages

| Language  | Code      |
| --------- | --------- |
| Tamil     | Tamil     |
| English   | English   |
| Hindi     | Hindi     |
| Malayalam | Malayalam |
| Telugu    | Telugu    |

### Error Responses

```json
{
  "status": "error",
  "message": "Invalid API key or malformed request"
}
```

| Status | Description                |
| ------ | -------------------------- |
| 400    | Invalid audio data         |
| 401    | Missing or invalid API key |
| 422    | Validation error           |
| 429    | Rate limit exceeded        |
| 500    | Internal server error      |
| 503    | Model not loaded           |

---

## Endpoints

| Method | Endpoint               | Auth | Description              |
| ------ | ---------------------- | ---- | ------------------------ |
| POST   | `/api/voice-detection` | ✅   | Detect AI vs human voice |
| GET    | `/api/health`          | ❌   | Health check             |
| GET    | `/api/ready`           | ❌   | Readiness check          |
| GET    | `/api/languages`       | ❌   | List supported languages |
| GET    | `/docs`                | ❌   | OpenAPI documentation    |

---

## Deployment

### Docker

```bash
# Build and run
docker-compose up -d

# View logs
docker-compose logs -f api

# Stop
docker-compose down
```

### Environment Variables

| Variable              | Default                  | Description              |
| --------------------- | ------------------------ | ------------------------ |
| `API_KEYS`            | -                        | Comma-separated API keys |
| `MODEL_NAME`          | `facebook/wav2vec2-base` | HuggingFace model        |
| `DEVICE`              | `auto`                   | `cpu`, `cuda`, or `auto` |
| `RATE_LIMIT_REQUESTS` | `100`                    | Requests per minute      |
| `LOG_LEVEL`           | `INFO`                   | Logging level            |

---

## Project Structure

```
voiceauth/
├── app/
│   ├── api/              # API routes and middleware
│   ├── ml/               # ML model and inference
│   ├── models/           # Pydantic schemas
│   ├── services/         # Business logic
│   ├── utils/            # Utilities
│   └── main.py           # FastAPI application
├── scripts/              # Utility scripts
├── tests/                # Test suite
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Development

```bash
# Install dev dependencies
pip install -r requirements-dev.txt

# Run tests
pytest tests/ -v

# Format code
black app/ tests/

# Lint
ruff check app/
```

---

## Tech Stack

- **Framework:** FastAPI
- **ML Model:** Wav2Vec2ForSequenceClassification
- **Audio Processing:** pydub, librosa
- **Rate Limiting:** slowapi + Redis
- **Logging:** structlog

---

## License

MIT License - see [LICENSE](LICENSE) for details.

---

<div align="center">
<sub>Built for AI Voice Detection Challenge • February 2026</sub>
</div>
