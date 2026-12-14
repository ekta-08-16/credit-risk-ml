FROM python:3.14.7-slim


#FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH"
WORKDIR /home/user/app
COPY --chown=user requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY --chown=user src/ src/
COPY --chown=user app/ app/
COPY --chown=user models/ models/
EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-10000}"]