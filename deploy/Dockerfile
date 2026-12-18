FROM python:3.13-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY pyproject.toml ./
COPY src/ src/
COPY web/ web/
RUN python -m pip install --no-cache-dir ".[web]" && useradd --create-home reviewer
USER reviewer
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "pagetoframe.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
