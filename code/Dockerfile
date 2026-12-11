FROM python:3.12.11-slim-bookworm
WORKDIR study
COPY pyproject.toml requirements.txt ./
COPY code ./code
COPY design ./design
RUN python -m pip install --no-cache-dir .
CMD ["python", "-m", "strata", "--help"]
