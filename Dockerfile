FROM python:3.14-slim

WORKDIR /app

# Before the code: Docker reuses this step until requirements.txt changes, so a
# change in the code doesn't install everything again
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Only what .dockerignore lets through
COPY . .

# Not root, so a program that's broken into can do less
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

# 0.0.0.0, because 127.0.0.1 in a container can't be reached from outside it
CMD ["python", "-m", "agent_api.main", "--host", "0.0.0.0"]
