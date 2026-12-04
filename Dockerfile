# IA-ESP early-warning system: runs the experiment at build time, serves the web app at runtime.
#   docker build -t iaesp .                  (downloads the US dataset, full run)
#   docker build --build-arg QUICK=1 -t iaesp .   (1,200-firm sample of the US data, ~2 min)
#   docker run -p 8000:8000 iaesp            -> http://localhost:8000
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
WORKDIR /app

COPY pyproject.toml README.md ./
COPY research/iaesp ./research/iaesp
COPY app ./app
COPY research/tests/fixtures/us_sample.csv ./sample/us_sample.csv
RUN pip install --no-cache-dir .

ARG QUICK=0
RUN if [ "$QUICK" = "1" ]; then iaesp run --data sample/us_sample.csv --quick --no-ablation --out /app/outputs; \
    else iaesp run --dataset us --out /app/outputs; fi

RUN useradd --create-home app && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["iaesp", "serve", "--out", "/app/outputs", "--host", "0.0.0.0", "--port", "8000"]
