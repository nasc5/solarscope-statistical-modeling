FROM python:3.15-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN groupadd --system app && useradd --system --gid app --create-home app
COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt
COPY projects ./projects
COPY DATA_AND_VALIDATION.md SECURITY.md ./
RUN mkdir -p /app/data /app/projects/solarscope/artifacts && chown -R app:app /app
USER app
ENTRYPOINT ["python", "-m", "projects.solarscope.src.train"]
CMD ["--help"]
