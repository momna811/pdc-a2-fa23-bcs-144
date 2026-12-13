
FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PORT=5000

COPY app/requirements.txt ./requirements.txt

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY app/main.py ./main.py
COPY app/model.py ./model.py

# These three files are supplied by the completed Kaggle training.
COPY model.pt ./model.pt
COPY metrics.json ./metrics.json
COPY classes.txt ./classes.txt

EXPOSE 5000

CMD ["gunicorn", "--workers", "1", "--threads", "2", "--timeout", "300", "--bind", "0.0.0.0:5000", "main:app"]
