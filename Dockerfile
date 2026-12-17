# --- Stage 1: Build the React / Vite frontend ---
FROM node:22-alpine AS frontend-builder
WORKDIR /app/frontend

COPY frontend/package*.json ./
# Skip Windows-only optional native bindings (e.g. @rolldown/binding-win32-x64-msvc) on Linux
RUN npm install --omit=optional

COPY frontend/ ./
RUN npm run build

# --- Stage 2: Nginx frontend & /api reverse-proxy ---
FROM nginx:1.27-alpine AS frontend
COPY --from=frontend-builder /app/frontend/dist /usr/share/nginx/html
RUN printf 'server {\n\
    listen 80;\n\
    client_max_body_size 50M;\n\
    root /usr/share/nginx/html;\n\
    index index.html;\n\
\n\
    location /api/ {\n\
        proxy_pass http://backend:5000/api/;\n\
        proxy_http_version 1.1;\n\
        proxy_set_header Host $host;\n\
        proxy_set_header X-Real-IP $remote_addr;\n\
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;\n\
        proxy_read_timeout 300s;\n\
    }\n\
\n\
    location / {\n\
        try_files $uri $uri/ /index.html;\n\
    }\n\
}\n' > /etc/nginx/conf.d/default.conf
EXPOSE 80

# --- Stage 3: Python Flask backend runtime ---
FROM python:3.12-slim AS backend
WORKDIR /app/backend

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ ./
COPY --from=frontend-builder /app/frontend/dist /app/frontend/dist

RUN mkdir -p /app/backend/data /app/backend/data/sessions /app/backend/uploads

EXPOSE 5000
CMD ["python", "app.py"]
