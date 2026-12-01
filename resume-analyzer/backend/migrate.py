from sqlalchemy import inspect, text

def migrate(engine):
    # Existing rows stay unassigned and invisible to ordinary accounts.
    for table in ('resume_analyses','learning_roadmaps','agent_executions'):
        if 'user_id' not in {c['name'] for c in inspect(engine).get_columns(table)}:
            with engine.begin() as conn:
                conn.execute(text(f'ALTER TABLE {table} ADD COLUMN user_id INTEGER NULL REFERENCES users(id)'))
                conn.execute(text(f'CREATE INDEX ix_{table}_user_id ON {table} (user_id)'))
