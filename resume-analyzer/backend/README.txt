PHASE 8.11 — PERSONALIZED CAREER RECOMMENDATIONS

1. Back up your working Phase 8.10 backend and MySQL database.
2. Replace main.py and models.py with these files. Keep database.py and .env.
3. Run: uvicorn main:app --reload
4. Open: http://127.0.0.1:8000/docs
5. POST /agent/career/recommendations
   {"roadmap_id": 2, "save_history": true}
6. GET /agent/career/roadmap/2/history
7. GET /agent/career/recommendations/{recommendation_id}

New table: career_recommendations (created at startup by SQLAlchemy create_all).
The report combines roadmap skills, saved quiz results and completed mock interviews.
No Gemini API call is needed; this phase uses transparent Python rules.
Only latest completed assessment/interview per skill is used.
An assessment score is based on three questions. Interview scoring is based
on keyword coverage, not validated technical correctness.
Missing assessment data is shown as null, not treated as zero.
Creating a report does NOT alter roadmap progress.

IMPORTANT: No authentication yet. Use locally; do not expose these endpoints
publicly until user ownership and access control are implemented.
Syntax checked; live MySQL integration must be tested on your machine.
