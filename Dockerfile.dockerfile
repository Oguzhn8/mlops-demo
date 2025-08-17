FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# copy code
COPY app app
COPY pipeline pipeline
# train at build time (simple demo); for “real” we’ll switch to runtime fetch
RUN python -m pipeline.train
# run
EXPOSE 8000
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]