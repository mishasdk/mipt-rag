FROM python:3.12-slim

WORKDIR /service
COPY app/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY app/ ./app/

EXPOSE 8000
WORKDIR /service/app
CMD ["python", "-m", "src.main"]
