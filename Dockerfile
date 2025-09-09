FROM python:3.11-slim

# Evita bytecode y buffering
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Dependencias del sistema para python-docx (libxml2/libxslt suelen estar ya)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Requisitos
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Código
COPY . .

# Exponer puerto (Cloud Run ignora EXPOSE, pero no molesta)
EXPOSE 8080

# FastAPI con Uvicorn en 0.0.0.0:8080
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
