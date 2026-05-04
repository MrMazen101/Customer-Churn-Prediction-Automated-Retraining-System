# 1. هنستخدم نسخة بايثون خفيفة
FROM python:3.11-slim

# 2. هنحدد مسار الشغل جوه الكونتينر
WORKDIR /app

# 3. هننسخ ملف المكتبات الأول ونسطبه (عشان نوفر وقت لو عملنا بيلد تاني)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. هننسخ باقي ملفات المشروع (الكود والموديل والـ config)
COPY src/ ./src/
COPY models/ ./models/
COPY config.yaml .

# 5. هنفتح البورت 8000
EXPOSE 8000

# 6. الكوماند اللي هيشغل السيرفر أول ما الكونتينر يقوم
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]