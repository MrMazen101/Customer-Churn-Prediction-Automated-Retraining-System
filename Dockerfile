FROM python:3.11-slim

# السطر السحري اللي هيحل المشكلة
RUN apt-get update && apt-get install -y libgomp1

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ ./src/
COPY models/ ./models/
COPY config.yaml .

# CMD غالباً عندك مكتوب كده أو شبهه
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]