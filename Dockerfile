# Server build of the Form 3 studio. Needs APP_PASSWORD set on the host and,
# to keep uploaded documents across restarts, BLOB_READ_WRITE_TOKEN (Vercel Blob).
FROM node:22-slim AS codex
RUN npm install -g @openai/codex@0.179.0

FROM python:3.10-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# The same language files the studio is run with locally (tessdata 4.1.0).
RUN mkdir /tessdata && cd /tessdata \
    && for lang in eng mar osd; do \
         curl -fsSLO https://github.com/tesseract-ocr/tessdata/raw/4.1.0/$lang.traineddata || exit 1; \
       done

# The Codex CLI writes the chatbot's answers, signed in with a ChatGPT login.
# The login is never part of this image: the host passes it as the secret
# CODEX_AUTH_JSON, and it is written to a private file at start.
COPY --from=codex /usr/local/bin/node /usr/local/bin/node
COPY --from=codex /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s /usr/local/lib/node_modules/@openai/codex/bin/codex.js /usr/local/bin/codex && codex --version

WORKDIR /app
COPY requirements.txt .
# A server has no screen, so it takes the headless OpenCV, and the language
# files come from above instead of the large tessdata packages.
RUN grep -vE '^(opencv-python|tessdata)' requirements.txt > server-requirements.txt \
    && pip install --no-cache-dir -r server-requirements.txt opencv-python-headless==4.13.0.92

COPY rera_pipeline rera_pipeline
COPY web web

ENV TESSDATA_PREFIX=/tessdata RERA_DATA_ROOT=/tmp/data CODEX_HOME=/tmp/data/codex SINGLE_DOCUMENT=1 PORT=80 PYTHONUNBUFFERED=1

# Refuses to start without a password, so the documents are never left open.
CMD ["sh", "-c", "test -n \"$APP_PASSWORD\" || { echo 'Set APP_PASSWORD first.'; exit 1; }; umask 077; mkdir -p \"$CODEX_HOME\"; if [ -n \"$CODEX_AUTH_JSON\" ]; then printf %s \"$CODEX_AUTH_JSON\" > \"$CODEX_HOME/auth.json\"; unset CODEX_AUTH_JSON; fi; exec uvicorn web.app:app --host 0.0.0.0 --port ${PORT:-10000}"]
