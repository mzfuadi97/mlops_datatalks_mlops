FROM python:3.9-slim

WORKDIR /app

COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

COPY src/ src/
COPY data/ data/

EXPOSE 7860

CMD ["sh", "-c", "uvicorn src.predict:app --host 0.0.0.0 --port ${PORT:-7860}"]
