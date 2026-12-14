FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt fastapi uvicorn jinja2 python-multipart

COPY src/ ./src/
COPY templates/ ./templates/

EXPOSE 8000

CMD ["uvicorn", "src.web_app:app", "--host", "0.0.0.0", "--port", "8000"]