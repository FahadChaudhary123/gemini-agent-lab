# The chat app (server.py) as a container, for a hosting platform.
# Secrets are NOT in the image: set them as the platform's variables:
#   GEMINI_API_KEY   your key
#   APP_USERS        output of:  python auth.py export
# Login is required automatically (HOST=0.0.0.0); documents are not shared.
FROM python:3.14-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 \
    HOST=0.0.0.0 PORT=8000

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
# Run as a normal user, not root: a bug in the app can't take over the container.
RUN useradd --create-home app && mkdir -p data documents && chown -R app:app /app
USER app

EXPOSE 8000
CMD ["python", "server.py"]
