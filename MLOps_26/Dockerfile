# Новое: контейнер повторяет команду uvicorn из ml_service_lesson/README.md.
FROM python:3.12.7-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py pipeline.py eval.jsonl ./
COPY dags/ ./dags/
ENV PROJECT_STATE=/state OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
