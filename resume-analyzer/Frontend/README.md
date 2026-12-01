# Phase 9.1 — CareerPilot React Frontend

A Vite + React UI that connects to your existing **Phase 8.11 FastAPI backend**. This is a local-development frontend, not a public production deployment.

## Requirements
- Node.js 20.19+ or 22.12+ and npm (Vite 6 also supports older Node 18, but current LTS is recommended).
- Your Phase 8.11 backend running on `http://127.0.0.1:8000` with its MySQL database.

## Setup (Windows PowerShell / VS Code)
1. Extract the ZIP to a new `frontend` folder **beside** your backend folder. Do not overwrite `main.py` or `models.py`.
2. Terminal 1: start backend: `uvicorn main:app --reload` (from backend folder).
3. Terminal 2: `cd frontend`, then `npm install`, then `npm run dev`.
4. Open `http://127.0.0.1:5173`.
5. Enter your existing roadmap ID (for example `2`) and click the refresh icon.

Vite proxies `/api/*` to `http://127.0.0.1:8000/*`, avoiding browser CORS issues during local development. If backend port differs, edit `vite.config.js`.

## Pages
- Dashboard: roadmap completion, skill assessment summary, quick actions.
- Resume Analyzer: PDF analysis, resume/job matching, create 30-day roadmap.
- Learning Roadmap: show 30 tasks, mark days completed.
- Skill Assessment: start a 3-question assessment, submit answers, view score.
- Mock Interview: start interview, answer questions, review feedback.
- Career Guidance: generate and display personalized recommendations.

## Important limitations
- No login or user isolation. **Do not deploy publicly** or expose personal resumes until authentication and authorization are implemented in Phase 10.
- The backend's question bank is curated; assessment feedback and interview scores are limited practice indicators.
- The frontend displays raw API responses for analysis and recommendations; richer presentation will be added in later Phase 9 steps.
- If a session is refreshed mid-assessment, restart the assessment; session restoration is not yet implemented.
- The assessment UI advances by `answered_count`, based on the backend's fixed question ordering.

## Build
`npm run build` creates the production static assets in `dist/` (does not deploy them).
