# Deployment Guide

This guide provides instructions for deploying the VoiceAuth API to Hugging Face Spaces or Render.

## Hugging Face Spaces (Recommended)

Hugging Face Spaces provides persistent Docker hosting suitable for ML applications.

### Prerequisites

1.  Locate `Dockerfile.hf` in the project root.
2.  Rename `Dockerfile.hf` to `Dockerfile`.
    - This configuration uses port 7860 as required by Hugging Face Spaces.

### Deployment Steps

1.  **Create Space**
    - Navigate to [huggingface.co/spaces](https://huggingface.co/spaces).
    - Create a new Space.
    - Select **Docker** as the SDK.
    - Set visibility to **Public**.

2.  **Upload Code**
    - Upload all project files to the Space (drag and drop or git push).
    - Ensure `Dockerfile` (formerly `Dockerfile.hf`) is included.

3.  **Configure Environment**
    - Go to the **Settings** tab.
    - Add a new secret under **Variables and secrets**:
      - Name: `API_KEYS`
      - Value: `your_api_key` (from local .env)

4.  **Verification**
    - Wait for the build to complete (indicated by "Running" status).
    - The API endpoint will be: `https://USERNAME-SPACE_NAME.hf.space/api/voice-detection`

## Render (Alternative)

Render provides standard container hosting. Note that the free tier has limited RAM (512MB), which may be insufficient for the Wav2Vec2 model.

### Deployment Steps

1.  Create a **Web Service** on [render.com](https://render.com).
2.  Connect the repository.
3.  Select **Docker** runtime.
4.  Add Environment Variable: `API_KEYS`.

## Summary

- Use `Dockerfile.hf` (renamed to `Dockerfile`) for Hugging Face.
- Ensure `API_KEYS` is set in the environment variables.
- The API will remain active without requiring a local machine.
