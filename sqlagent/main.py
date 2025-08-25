# app/main.py
import os
import re
import json
from typing import List, Dict, Any, Optional
from pydantic import BaseModel
from sqlalchemy import text, create_engine
from sqlalchemy.exc import SQLAlchemyError
from urllib.parse import quote_plus
import requests
from dotenv import load_dotenv
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

load_dotenv()

# Database Configuration

DATABASE_URL = os.getenv("DATABASE_URL")

# LLM Configuration  
LLM_API_URL = "https://api.openai.com/v1/chat/completions"
LLM_API_KEY = os.getenv("LLM_API_KEY")

# Row limit for safety
ROW_LIMIT  = int(os.environ.get("ROW_LIMIT", "1000"))
# Simple allowlist config (could be loaded from a file)
ALLOWED_SCHEMA = {
    "AspNetUsers": [
        "Id", "FullName", "UserName", "NormalizedUserName", "Email", "NormalizedEmail",
        "EmailConfirmed", "PasswordHash", "SecurityStamp", "ConcurrencyStamp", "PhoneNumber",
        "PhoneNumberConfirmed", "TwoFactorEnabled", "LockoutEnd", "LockoutEnabled",
        "AccessFailedCount"
    ],
    "Bookings": [
        "Id", "UserId", "ResourceId", "StatusId", "Date", "IsDeleted",
        "CreatedBy", "CreatedAt", "LastModifiedBy", "LastModifiedAt"
    ],
    "BookingSlots": [
        "Id", "BookingId", "SlotId", "IsDeleted"
    ],
    "BookingStatuses": [
        "Id", "Name", "IsDeleted"
    ],
    "Resources": [
        "Id", "Name", "TypeId", "IsActive", "Capacity", "OpenAt", "CloseAt",
        "IsDeleted", "CreatedBy", "CreatedAt", "LastModifiedBy", "LastModifiedAt"
    ],
    "ResourceTypes": [
        "Id", "Name", "IsDeleted"
    ],
    "Slots": [
        "Id", "StartTime", "EndTime", "IsActive", "IsDeleted",
        "CreatedBy", "CreatedAt", "LastModifiedBy", "LastModifiedAt"
    ]
}

SCHEMA = '''
Tables:
AspNetUsers(Id, FullName, Email, UserName)
Bookings(Id, UserId→AspNetUsers.Id, ResourceId→Resources.Id, StatusId→BookingStatuses.Id, Date)
Resources(Id, Name, TypeId→ResourceTypes.Id, IsActive, Capacity)
BookingSlots(Id, BookingId→Bookings.Id, SlotId→Slots.Id)
Slots(Id, StartTime, EndTime)
BookingStatuses(Id, Name)
ResourceTypes(Id, Name)
'''

if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL is required")

engine = create_engine(DATABASE_URL, connect_args={"timeout": 30})


class PromptRequest(BaseModel):
    prompt: str
    chart_type: str = "bar"     # 'bar', 'line', 'pie', etc.
    x_column_hint: Optional[str] = None   # optional hint for chart x-axis
    y_column_hint: Optional[str] = None   # optional hint for chart y-axis
    top_k: int = 50

def extract_sql(text: str) -> str:
    # If SQL is inside ```sql ... ```
    match = re.search(r"```sql\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    # Otherwise just return the first SELECT...; found
    match = re.search(r"(SELECT .*?;)", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text.strip()

# Helper: provider-agnostic LLM call (example using a generic POST)
def call_llm_make_sql(prompt: str, schema_hint: str, max_tokens: int = 512) -> str:
    system_instructions = f"""You are a SQL generator. Return ONLY executable SQL code. 
    No explanations, no markdown, no comments. Just pure SQL ending with a semicolon. 
    The data is stored on MSSQL Server Database. 
    
    The schema to work on:
    {schema_hint}

    IMPORTANT: Always return exactly 2 columns for chart generation:
    - First column: Category/Label (string/date)  
    - Second column: Count/Value (number)

    CRITICAL RULES:
    1. If your query would normally return only 1 column of data, DO NOT return the actual data. 
       Instead, convert it to a COUNT query: SELECT 'Total [Entity]' as Category, COUNT(*) as Count FROM [Table]

    2. If your query returns multiple columns from the same table, ensure at least one column is NUMERIC.
       If both columns are text/string, convert to COUNT query instead.
       
    3. For queries with 2 columns where one is numeric (like COUNT, SUM, AVG), proceed normally.
."""

    user_prompt = f"""
    SQL for: {prompt}
    """

    full_payload = {
        "model": "gpt-4o-mini",
        "messages": [
            {"role": "system", "content": system_instructions},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens
    }

    headers = {"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"}
    resp = requests.post(LLM_API_URL, headers=headers, json=full_payload, timeout=30)

    if resp.status_code != 200:
        raise RuntimeError(f"LLM error: {resp.status_code} - {resp.text}")

    data = resp.json()
    sql = ""
    if "choices" in data and len(data["choices"]) > 0:
        sql = data["choices"][0]["message"]["content"]

    return extract_sql(sql)



# SQL validation
def is_safe_sql(sql: str, allowed_schema: dict) -> bool:
    # Disallow forbidden statements
    forbidden = ["INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE", "--"]
    up = sql.upper()
    for f in forbidden:
        if f in up:
            return False

    # Basic SELECT only check
    if not up.strip().startswith("SELECT"):
        return False

    # Check that referenced tables/columns exist in allowed_schema
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", sql)
    found_tables = set()
    for t in allowed_schema.keys():
        if re.search(rf"\b{re.escape(t)}\b", sql, re.IGNORECASE):
            found_tables.add(t)

    if not found_tables:
        return False

    return True
def enforce_row_limit(sql: str, row_limit: int) -> str:
    """Ensure SQL has TOP N or LIMIT. We'll try to inject TOP N if absent."""
    up = sql.upper()
    # naive: if there's "SELECT" not followed by "TOP"
    if re.search(r"SELECT\s+TOP\s+\d+", up):
        return sql
    # if SELECT DISTINCT -> handle
    sql = re.sub(r"(?i)^SELECT\s+", f"SELECT TOP {row_limit} ", sql, count=1)
    return sql

def to_chartjs_format(rows: List[Dict[str, Any]], chart_type: str, x_hint=None, y_hint=None):
    # Basic automatic conversion: if rows are list of {x:..., y:...} or tabular: choose first two columns
    if not rows:
        return {"labels": [], "datasets": []}
    cols = list(rows[0].keys())
    if x_hint and x_hint in cols and y_hint and y_hint in cols:
        x_col, y_col = x_hint, y_hint
    elif len(cols) >= 2:
        x_col, y_col = cols[0], cols[1]
    else:
        x_col = cols[0]
        y_col = cols[0]
    labels = [r[x_col] for r in rows]
    data = [r[y_col] for r in rows]
    dataset = {"label": y_col, "data": data}
    return {"type": chart_type, "labels": labels, "datasets": [dataset]}


@app.route("/api/reports/generate", methods=["POST"])
def generate_report():
    try:
        # 1. Get request body
        data = request.get_json()
        
        if not data:
            return jsonify({"error": "No JSON data provided"}), 400

        # 2. Build PromptRequest object with proper handling of optional fields
        x_hint = data.get("x_column_hint")
        y_hint = data.get("y_column_hint")
        
        req = PromptRequest(
            prompt=data.get("prompt", ""),
            chart_type=data.get("chart_type", "bar"),
            x_column_hint=x_hint if x_hint and x_hint.strip() else None,
            y_column_hint=y_hint if y_hint and y_hint.strip() else None,
            top_k=data.get("top_k", 50)
        )

        # 3. Build schema hint
        schema_hint = SCHEMA

        # 4. Call LLM to produce SQL
        sql = call_llm_make_sql(req.prompt, schema_hint)

        # 5. Validate SQL
        if not is_safe_sql(sql, ALLOWED_SCHEMA):
            return jsonify({"error": "Generated SQL is not allowed or unsafe."}), 400

        # 6. Enforce row limit
        sql = enforce_row_limit(sql, ROW_LIMIT)

        # 7. Execute SQL
        with engine.connect() as conn:
            result = conn.execute(text(sql))
            rows = [dict(row._mapping) for row in result.fetchall()]

        # 8. Format for Chart.js
        chart_payload = to_chartjs_format(
            rows, req.chart_type, req.x_column_hint, req.y_column_hint
        )

        return jsonify({
            "chart": chart_payload,
            "rows_count": len(rows),
            "sql": sql
        })

    except SQLAlchemyError as ex:
        return jsonify({"error": f"Database error: {str(ex)}\nSQL: {sql}"}), 500
    except Exception as ex:
        return jsonify({"error": str(ex)}), 500

@app.route("/api/reports/health", methods=["GET"])
def health_check():
    """Health check endpoint"""
    return jsonify({"status": "healthy", "service": "SQL Agent API"}), 200

if __name__ == "__main__":
    app.run(debug=True)