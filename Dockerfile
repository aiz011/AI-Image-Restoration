FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Download official DnCNN/Zero-DCE weights at build time so first request is fast.
RUN python download_weights.py || true
EXPOSE 5000
CMD ["gunicorn", "-w", "1", "--threads", "4", "--timeout", "300", "-b", "0.0.0.0:5000", "flask_app:app"]
