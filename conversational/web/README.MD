# Asistente de Voz Conversacional Local (Pipecat + React)

## Arranque rápido

1. **Backend (en tu entorno `.venv312`):**
   ```bash
   cd voice-assistant-web/backend
   pip install -r requirements.txt
   LLM_MODEL=gemma3:4b python server.py


2. **Frontend:**
   ```bash
   rm -rf node_modules package-lock.json
   npm cache clean --force
   npm install vite@latest @vitejs/plugin-react@latest react@latest react-dom@latest lucide-react@latest --save
   npm install -D typescript@latest @types/react@latest @types/react-dom@latest
   npm run dev
   http://localhost:5173
