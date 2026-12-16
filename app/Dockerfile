FROM python:3.12-slim

WORKDIR /service/app
COPY requirements.txt ./
# CPU-сборка PyTorch, иначе sentence-transformers ставит тяжёлый CUDA-пакет.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt
COPY src/ ./src/

EXPOSE 8000
CMD ["python", "-m", "src.main"]
