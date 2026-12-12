# Detector as a service:  docker build -t intent .  &&  docker run -p 8000:8000 -v $PWD/data:/app/data -v $PWD/.cache:/app/.cache intent
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV PYTHONUTF8=1
EXPOSE 8000
CMD ["python", "cli.py", "serve", "--host", "0.0.0.0", "--port", "8000"]
