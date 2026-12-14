FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY bt_core ./bt_core
COPY web ./web
ENV BT_RESULTS=/results BT_SCENARIOS=/scenarios BT_WORKERS=8
EXPOSE 8050
CMD ["gunicorn", "-w", "1", "--threads", "4", "-b", "0.0.0.0:8050", "--chdir", "web", "app:app"]
