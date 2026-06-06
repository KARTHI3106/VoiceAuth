# VoiceAuth - Technology Stack Reference

## 🎯 Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                        CLIENT                                │
│                  (Any HTTP Client/cURL)                      │
└─────────────────────────────┬───────────────────────────────┘
                              │ HTTPS + API Key
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                      FASTAPI SERVER                          │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐  │
│  │ Rate Limiter│  │ Auth Guard  │  │ Error Handler       │  │
│  └─────────────┘  └─────────────┘  └─────────────────────┘  │
│                                                              │
│  ┌───────────────────────────────────────────────────────┐  │
│  │                  VOICE DETECTION API                   │  │
│  │  POST /api/voice-detection                            │  │
│  └───────────────────────────────────────────────────────┘  │
└─────────────────────────────┬───────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                      ML INFERENCE LAYER                      │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐  │
│  │Audio Process│  │ Wav2Vec2    │  │ Explainability      │  │
│  │MP3→WAV→Tensor│  │ Classifier  │  │ Service             │  │
│  └─────────────┘  └─────────────┘  └─────────────────────┘  │
└──���──────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                      INFRASTRUCTURE                          │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐  │
│  │   Redis     │  │   Docker    │  │   GPU (Optional)    │  │
│  │ Rate Limits │  │ Deployment  │  │   CUDA Inference    │  │
│  └─────────────┘  └─────────────┘  └─────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

---

## 🐍 Python Backend Stack

### Core Framework
| Package | Version | Purpose |
|---------|---------|---------|
| Python | 3.11+ | Runtime environment |
| FastAPI | ≥0.109.0 | Async web framework |
| Uvicorn | ≥0.27.0 | ASGI server |
| Pydantic | ≥2.5.0 | Data validation & serialization |
| pydantic-settings | ≥2.1.0 | Environment configuration |

### Machine Learning
| Package | Version | Purpose |
|---------|---------|---------|
| torch | ≥2.1.0 | Deep learning framework |
| torchaudio | ≥2.1.0 | Audio processing for PyTorch |
| transformers | ≥4.36.0 | HuggingFace Transformers (Wav2Vec2) |
| librosa | ≥0.10.1 | Audio analysis & feature extraction |
| soundfile | ≥0.12.1 | Audio file I/O |
| numpy | ≥1.24.0 | Numerical computing |
| scipy | ≥1.11.0 | Scientific computing |

### Audio Processing
| Package | Version | Purpose |
|---------|---------|---------|
| pydub | ≥0.25.1 | Audio format conversion (MP3→WAV) |
| ffmpeg-python | ≥0.2.0 | FFmpeg bindings |

### Security & Authentication
| Package | Version | Purpose |
|---------|---------|---------|
| python-jose[cryptography] | ≥3.3.0 | JWT/API key handling |
| passlib[bcrypt] | ≥1.7.4 | Password/key hashing |

### Rate Limiting & Caching
| Package | Version | Purpose |
|---------|---------|---------|
| slowapi | ≥0.1.9 | API rate limiting |
| redis | ≥5.0.0 | Rate limit storage & caching |

### Utilities
| Package | Version | Purpose |
|---------|---------|---------|
| python-dotenv | ≥1.0.0 | Environment variable loading |
| structlog | ≥24.1.0 | Structured logging |
| tenacity | ≥8.2.0 | Retry logic |
| httpx | ≥0.26.0 | Async HTTP client |

---

## 🧠 ML Model Selection

### Primary Model: Wav2Vec2ForSequenceClassification

**Why Wav2Vec2?**

| Factor | Wav2Vec2 | LFM 2.5/Qwen | Whisper |
|--------|----------|--------------|---------|
| **Audio Native** | ✅ Yes | ❌ Text-focused | ✅ Yes |
| **Classification Support** | ✅ Built-in | ❌ Not designed for | ⚠️ Requires adaptation |
| **Multi-language** | ✅ Excellent | ✅ Good | ✅ Excellent |
| **Inference Speed** | ✅ Fast | ⚠️ Variable | ⚠️ Slower |
| **Fine-tuning** | ✅ Well documented | ⚠️ Complex | ⚠️ Complex |
| **Community Support** | ✅ Extensive | ⚠️ Limited | ✅ Good |

### Model Options

1. **facebook/wav2vec2-base** (Recommended for hackathon)
   - 95M parameters
   - Fast inference
   - Good accuracy after fine-tuning
   - Works on CPU and GPU

2. **facebook/wav2vec2-large-xlsr-53**
   - 315M parameters
   - Better cross-lingual performance
   - Requires GPU for practical use
   - Best for production

3. **microsoft/wavlm-base**
   - Alternative architecture
   - Similar performance
   - Good for comparison

### Why NOT Other Models?

**LFM 2.5 / Qwen:**
- These are Large Language Models (text-focused)
- Not designed for audio classification
- Would require audio→text→classification pipeline (adds latency)
- Overkill for binary classification

**Custom Training from Scratch:**
- Requires massive dataset (10,000+ samples per class)
- Time-consuming (weeks of training)
- Not feasible for hackathon timeline

---

## 🔧 Development Tools

### Code Quality
| Tool | Version | Purpose |
|------|---------|---------|
| black | ≥24.1.0 | Code formatting |
| ruff | ≥0.1.0 | Fast linting |
| mypy | ≥1.8.0 | Type checking |
| pre-commit | ≥3.6.0 | Git hooks |

### Testing
| Tool | Version | Purpose |
|------|---------|---------|
| pytest | ≥7.4.0 | Testing framework |
| pytest-asyncio | ≥0.23.0 | Async test support |
| pytest-cov | ≥4.1.0 | Coverage reporting |
| httpx | ≥0.26.0 | API testing client |

---

## 🐳 Infrastructure

### Containerization
| Tool | Version | Purpose |
|------|---------|---------|
| Docker | ≥24.0 | Container runtime |
| Docker Compose | ≥2.20 | Multi-container orchestration |

### Base Images
- **Python**: `python:3.11-slim`
- **Redis**: `redis:7-alpine`

### System Dependencies
```bash
# Required for audio processing
apt-get install ffmpeg libsndfile1
```

---

## 📊 Performance Considerations

### Hardware Requirements

**Minimum (CPU-only):**
- 4 CPU cores
- 8GB RAM
- 10GB storage

**Recommended (GPU):**
- 4 CPU cores
- 16GB RAM
- NVIDIA GPU (8GB+ VRAM)
- 20GB storage

### Expected Performance

| Metric | CPU (i7) | GPU (RTX 3080) |
|--------|----------|----------------|
| Inference Time (10s audio) | ~500ms | ~50ms |
| Throughput | ~120 req/min | ~600 req/min |
| Memory Usage | ~2GB | ~4GB (VRAM) |

---

## 🔒 Security Stack

### API Security
- **API Key Authentication**: Custom middleware
- **Rate Limiting**: SlowAPI + Redis backend
- **Input Validation**: Pydantic strict mode
- **CORS**: Configurable origins

### Data Security
- **No Audio Storage**: Process in memory only
- **TLS/HTTPS**: Required for production
- **Secrets Management**: Environment variables

---

## 📦 Package Installation

### Quick Install (Development)
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt

# Install FFmpeg (required)
# Ubuntu/Debian
sudo apt-get install ffmpeg

# macOS
brew install ffmpeg

# Windows
# Download from https://ffmpeg.org/download.html
```

### Docker Install (Production)
```bash
docker-compose up -d
```

---

## 🌐 API Specification

### Endpoint Summary

| Method | Endpoint | Auth | Rate Limit |
|--------|----------|------|------------|
| POST | /api/voice-detection | ✅ API Key | 60/min |
| GET | /api/health | ❌ Public | 100/min |
| GET | /api/ready | ❌ Public | 100/min |
| GET | /api/languages | ❌ Public | 100/min |

### Request Format
```json
{
  "language": "Tamil | English | Hindi | Malayalam | Telugu",
  "audioFormat": "mp3",
  "audioBase64": "<base64-encoded-mp3>"
}
```

### Response Format
```json
{
  "status": "success",
  "language": "Tamil",
  "classification": "AI_GENERATED | HUMAN",
  "confidenceScore": 0.91,
  "explanation": "Unnatural pitch consistency..."
}
```

---

## 🔄 Data Flow

```
1. CLIENT sends POST request
   │
   ▼
2. RATE LIMITER checks request count
   │ (Redis lookup)
   ▼
3. AUTH MIDDLEWARE validates API key
   │ (Constant-time comparison)
   ▼
4. REQUEST VALIDATION (Pydantic)
   │ - Validate language enum
   │ - Validate base64 format
   │ - Validate audio format
   ▼
5. AUDIO PROCESSOR
   │ - Decode base64 → bytes
   │ - Convert MP3 → WAV
   │ - Resample to 16kHz
   │ - Normalize amplitude
   ▼
6. ML PREPROCESSING
   │ - Apply Wav2Vec2 feature extractor
   │ - Create attention mask
   │ - Convert to tensor
   ▼
7. MODEL INFERENCE
   │ - Run Wav2Vec2ForSequenceClassification
   │ - Get logits
   │ - Apply softmax
   ▼
8. EXPLAINABILITY
   │ - Analyze features
   │ - Generate explanation
   ▼
9. RESPONSE BUILDER
   │ - Format JSON response
   │ - Add correlation ID
   ▼
10. LOGGING
    │ - Log request/response
    │ - Track metrics
    ▼
11. CLIENT receives response
```

---

## 🚀 Deployment Options

### Option 1: Docker (Recommended)
```bash
docker-compose up -d
```

### Option 2: Bare Metal
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 4
```

### Option 3: Cloud Platforms
- **AWS**: ECS/EKS with GPU instances
- **GCP**: Cloud Run or GKE
- **Azure**: Container Instances or AKS
- **Railway/Render**: Quick deployment (CPU only)

---

## 📚 References

- [Wav2Vec2 Paper](https://arxiv.org/abs/2006.11477)
- [HuggingFace Wav2Vec2 Docs](https://huggingface.co/docs/transformers/model_doc/wav2vec2)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Audio Deepfake Detection Survey](https://arxiv.org/abs/2308.14970)

---

*Tech Stack Reference for VoiceAuth*
*Hackathon Edition - February 2026*