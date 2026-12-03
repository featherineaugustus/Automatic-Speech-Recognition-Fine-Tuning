FROM python:3.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FLASK_APP=asr/asr_api.py

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY asr/asr_api.py asr/

EXPOSE 8001

CMD ["flask", "run", "--host=0.0.0.0", "--port=8001"]
