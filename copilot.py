"""Part D (Task 5): Retention Copilot combining SQLite, churn model, segments, and RAG."""

import json
import os
import sqlite3
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

import mock_llm
from features import FEATURE_COLS, SNAPSHOT_DATE, build_subscriber_features
from llm_client import call_llm, reset_stats
from part_d import build_policy_collection, retrieve_from_collection

DB_PATH = os.path.join("data", "tataplay.db")
POL_DIR = os.path.join("data", "policies")
OUT_DIR = "outputs"


class RetentionBrief(BaseModel):
    """Validated retention brief returned by the LLM for one subscriber."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def _derive_risk_band(prob: float) -> str:
    """Map churn probability to High / Medium / Low risk band."""
    if prob >= 0.40:
        return "High"
    if prob >= 0.20:
        return "Medium"
    return "Low"


def _load_resources():
    """Load shared model, lookup tables, and policy vector collection once."""
    model = joblib.load(os.path.join(OUT_DIR, "churn_model.joblib"))
    priority_df = pd.read_csv(os.path.join(OUT_DIR, "retention_priority.csv"))
    segments_df = pd.read_csv(os.path.join(OUT_DIR, "segments.csv"))
    policy_col, _ = build_policy_collection(size=400, overlap=60, name="copilot_policies")
    valid_policy_files = {
        f for f in os.listdir(POL_DIR) if f.endswith(".txt")
    }
    return model, priority_df, segments_df, policy_col, valid_policy_files


_RESOURCES = None


def _get_resources():
    """Lazy-initialize resources for build_brief(subscriber_id)."""
    global _RESOURCES
    if _RESOURCES is None:
        _RESOURCES = _load_resources()
    return _RESOURCES


def build_brief(subscriber_id: str) -> dict:
    """Build and validate a grounded retention brief for one subscriber."""
    model, priority_df, segments_df, policy_col, valid_policy_files = _get_resources()

    # (i) Read subscriber and recharges up to 2026-03-31 from SQLite via SQL
    with sqlite3.connect(DB_PATH) as conn:
        sub_df = pd.read_sql_query(
            "SELECT * FROM subscribers WHERE subscriber_id = ?",
            conn,
            params=(subscriber_id,),
        )
        rech_df = pd.read_sql_query(
            """
            SELECT * FROM recharges
            WHERE subscriber_id = ? AND recharge_date <= ?
            """,
            conn,
            params=(subscriber_id, SNAPSHOT_DATE.strftime("%Y-%m-%d")),
        )
        sql_summary = pd.read_sql_query(
            """
            SELECT
                s.tenure_months,
                COALESCE(SUM(CASE WHEN r.status = 'failed' THEN 1 ELSE 0 END), 0) AS n_failed_6m
            FROM subscribers s
            LEFT JOIN recharges r
                ON s.subscriber_id = r.subscriber_id
                AND r.recharge_date <= ?
            WHERE s.subscriber_id = ?
            GROUP BY s.subscriber_id, s.tenure_months
            """,
            conn,
            params=(SNAPSHOT_DATE.strftime("%Y-%m-%d"), subscriber_id),
        )

    sub_df = sub_df.replace({None: np.nan})
    feat_df = build_subscriber_features(sub_df, rech_df, SNAPSHOT_DATE)
    tenure_months = int(sql_summary["tenure_months"].iloc[0])
    n_failed = int(sql_summary["n_failed_6m"].iloc[0])

    # (ii) Re-score with saved joblib pipeline and assert agreement to 4 decimals
    rescore_prob = float(model.predict_proba(feat_df[FEATURE_COLS])[0, 1])
    match_row = priority_df.loc[priority_df["subscriber_id"] == subscriber_id]
    if not match_row.empty:
        file_prob = float(match_row["churn_probability"].iloc[0])
        assert abs(rescore_prob - file_prob) < 1e-4, (
            f"Probability mismatch for {subscriber_id}: file={file_prob}, rescore={rescore_prob}"
        )
    risk_band = _derive_risk_band(rescore_prob)

    # (iii) Segment name from outputs/segments.csv
    seg_row = segments_df.loc[segments_df["subscriber_id"] == subscriber_id]
    segment_name = str(seg_row["segment_name"].iloc[0])

    # (iv) Retrieve top 3 policy chunks
    query = (
        f"retention offer for a {risk_band} risk subscriber with "
        f"{tenure_months} months tenure and {n_failed} failed recharges"
    )
    hits = retrieve_from_collection(policy_col, query, k=3)
    policy_ctx = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)

    # (v) Build prompt and call model with parse-and-retry + consistency checks
    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "RETENTION BRIEF. Reply with one JSON object only and use only the policy context.\n"
            "{format_instructions}",
        ),
        (
            "human",
            "FACTS:\n"
            "subscriber_id: {subscriber_id}\n"
            "risk_band: {risk_band}\n"
            "tenure_months: {tenure_months}\n"
            "failed_recharges_6m: {failed_recharges_6m}\n"
            "segment: {segment}\n\n"
            "POLICY CONTEXT:\n"
            "{policy_context}",
        ),
    ]).partial(format_instructions=parser.get_format_instructions())

    prompt_val = prompt.invoke({
        "subscriber_id": subscriber_id,
        "risk_band": risk_band,
        "tenure_months": int(tenure_months),
        "failed_recharges_6m": int(n_failed),
        "segment": segment_name,
        "policy_context": policy_ctx,
    })
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    messages = [
        {"role": role_map.get(m.type, m.type), "content": m.content}
        for m in prompt_val.to_messages()
    ]

    brief_obj = None
    for attempt in range(3):
        raw = call_llm(messages)
        try:
            candidate = parser.parse(raw)
            if candidate.subscriber_id != subscriber_id:
                raise OutputParserException(
                    f"subscriber_id mismatch: expected {subscriber_id}, got {candidate.subscriber_id}"
                )
            if candidate.risk_band != risk_band:
                raise OutputParserException(
                    f"risk_band mismatch: expected {risk_band}, got {candidate.risk_band}"
                )
            if candidate.policy_source not in valid_policy_files:
                raise OutputParserException(
                    f"Invalid policy_source: {candidate.policy_source}"
                )
            brief_obj = candidate
            break
        except OutputParserException as exc:
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})

    if brief_obj is None:
        raise RuntimeError(f"Failed to validate retention brief for {subscriber_id}")

    facts = {
        "subscriber_id": subscriber_id,
        "churn_probability": round(rescore_prob, 6),
        "risk_band": risk_band,
        "tenure_months": tenure_months,
        "failed_recharges_6m": n_failed,
        "segment": segment_name,
    }
    return {"facts": facts, "brief": json.loads(brief_obj.model_dump_json())}


def main() -> None:
    """Run build_brief for all 15 priority subscribers and write retention_briefs.jsonl."""
    print("=" * 60)
    print("TASK 5: THE RETENTION COPILOT")
    print("=" * 60)

    mock_llm.reset()
    reset_stats()

    _, priority_df, _, _, _ = _get_resources()
    out_path = os.path.join(OUT_DIR, "retention_briefs.jsonl")
    records = []
    with open(out_path, "w", encoding="utf-8") as f:
        for sid in priority_df["subscriber_id"]:
            item = build_brief(sid)
            records.append(item)
            f.write(json.dumps(item) + "\n")

    risk_counts = pd.Series([r["brief"]["risk_band"] for r in records]).value_counts()
    action_counts = pd.Series([r["brief"]["recommended_action"] for r in records]).value_counts()
    source_counts = pd.Series([r["brief"]["policy_source"] for r in records]).value_counts()

    print(f"Generated {len(records)} valid retention briefs -> {out_path}")
    print("\nCounts per risk_band:")
    print(risk_counts.to_string())
    print("\nCounts per recommended_action:")
    print(action_counts.to_string())
    print("\nCounts per policy_source:")
    print(source_counts.to_string())
    print("\nBriefs summary:")
    for r in records:
        fa = r["facts"]
        br = r["brief"]
        print(
            f"  {fa['subscriber_id']} | prob={fa['churn_probability']:.4f} | "
            f"band={br['risk_band']:6s} | ten={fa['tenure_months']:2d} | fail={fa['failed_recharges_6m']} | "
            f"src={br['policy_source']} | action={br['recommended_action']}"
        )


if __name__ == "__main__":
    main()
