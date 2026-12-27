# Builds the web page. Only the built files are taken from it below, so Node and
# its packages don't end up in the image
FROM node:24-slim AS page

WORKDIR /frontend

COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci

COPY frontend .
RUN npm run build


FROM python:3.14-slim

WORKDIR /app

# Before the code: Docker reuses this step until requirements.txt changes, so a
# change in the code doesn't install everything again
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Only what .dockerignore lets through
COPY . .
COPY --from=page /frontend/dist frontend/dist

# Not root, so a program that's broken into can do less
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

# 0.0.0.0, because 127.0.0.1 in a container can't be reached from outside it
CMD ["python", "-m", "agent_api.main", "--host", "0.0.0.0"]
