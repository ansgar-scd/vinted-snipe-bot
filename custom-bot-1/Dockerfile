FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt

COPY config.yaml ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps .

VOLUME ["/app/data"]

CMD ["python", "-m", "vinted_snipe.main", "--config", "config.yaml"]
