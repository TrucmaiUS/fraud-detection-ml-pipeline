FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

FROM base AS serving
COPY requirements/serving.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements.txt
# Bootstrap environment only; the serving application is not implemented yet.
CMD ["python", "--version"]

FROM base AS experiment
COPY requirements/experiment.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements.txt
COPY requirements/analysis.txt /tmp/analysis.txt
RUN python -m pip install --no-cache-dir -c /tmp/requirements.txt -r /tmp/analysis.txt \
    && python -m pip check
CMD ["python", "--version"]
