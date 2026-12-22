FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY receptionist receptionist
RUN pip install --no-cache-dir ".[postgres]" && useradd --create-home app && mkdir -p /data/models && chown -R app /data
USER app
ENV MODELS_DIR=/data/models DATABASE_URL=sqlite:////data/receptionist.db
VOLUME /data
EXPOSE 8000
# The first start downloads the speech models (about 1.5 GB) into the volume.
CMD ["sh", "-c", "if [ \"${SPEECH:-local}\" = local ]; then python -m receptionist.models; fi; exec uvicorn --factory receptionist.api:create_app --host 0.0.0.0 --port 8000"]
