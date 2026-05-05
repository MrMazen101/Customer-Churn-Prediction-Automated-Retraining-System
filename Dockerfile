# استخدمنا 3.10 عشان المكتبات تنزل جاهزة من غير ما تتبني من الصفر
FROM python:3.10-slim

WORKDIR /app


RUN apt-get update && apt-get install -y libgomp1 build-essential gcc && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]