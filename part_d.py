"""Part D (Tasks 1-4): LLM Client, Prompting, Validation, and RAG Policy Assistant."""

import json
import os
import re
from typing import Literal, Optional

import chromadb
import pandas as pd
from chromadb.utils import embedding_functions
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

import mock_llm
from llm_client import STATS, call_llm, reset_stats

RAW_DIR = os.path.join("data", "raw")
POL_DIR = os.path.join("data", "policies")
OUT_DIR = "outputs"

ALLOWED_LABELS = ["billing", "signal", "plan_change", "cancellation"]


class TicketRecord(BaseModel):
    """Validated structured extraction schema for a support ticket."""

    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def lc_call_llm(prompt_value) -> str:
    """Adapt a LangChain PromptValue into OpenAI-style messages and call call_llm."""
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    messages = [
        {"role": role_map.get(m.type, m.type), "content": m.content}
        for m in prompt_value.to_messages()
    ]
    return call_llm(messages)


def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    """Split text into overlapping character windows without trailing redundant chunks."""
    chunks = []
    start = 0
    step = size - overlap
    while start + overlap < len(text):
        chunks.append(text[start : start + size])
        start += step
    return chunks


def build_policy_collection(
    size: int = 400, overlap: int = 60, name: str = "policy_chunks"
):
    """Build an in-memory ChromaDB cosine collection of policy chunks."""
    client = chromadb.Client()
    try:
        client.delete_collection(name)
    except Exception:
        pass
    ef = embedding_functions.ONNXMiniLM_L6_V2()
    collection = client.create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=ef,
    )
    ids, docs, metas = [], [], []
    counts = {}
    for fname in sorted(os.listdir(POL_DIR)):
        if not fname.endswith(".txt"):
            continue
        with open(os.path.join(POL_DIR, fname), "r", encoding="utf-8") as f:
            text = f.read().strip()
        chunks = chunk_text(text, size=size, overlap=overlap)
        counts[fname] = len(chunks)
        for idx, ch in enumerate(chunks):
            ids.append(f"{fname}__c{idx}")
            docs.append(ch)
            metas.append({"source": fname, "chunk": idx})
    collection.add(ids=ids, documents=docs, metadatas=metas)
    return collection, counts


def retrieve_from_collection(collection, query: str, k: int = 3) -> list[dict]:
    """Retrieve top-k chunks with cosine similarity (1 - distance)."""
    res = collection.query(query_texts=[query], n_results=k)
    hits = []
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        hits.append({
            "source": meta["source"],
            "similarity": float(1.0 - dist),
            "text": doc,
        })
    return hits


def run_task1_demos() -> None:
    """Task 1: Demonstrate 401/404 handling, length finish_reason, statelessness, and 429 retries."""
    print("=" * 60)
    print("TASK 1: RELIABLE CHAT API CLIENT DEMONSTRATIONS")
    print("=" * 60)

    # (a) 401 no Authorization header, 404 wrong URL
    mock_llm.reset()
    r401 = mock_llm.post(
        mock_llm.URL,
        headers={"Content-Type": "application/json"},
        json={"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
    )
    mock_llm.reset()
    r404 = mock_llm.post(
        "https://openrouter.ai/api/v1/wrong_endpoint",
        headers={"Authorization": "Bearer test", "Content-Type": "application/json"},
        json={"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
    )
    print(f"(a) Missing Authorization status={r401.status_code}, Wrong URL status={r404.status_code}")

    # (b) max_tokens=3 -> finish_reason="length"
    mock_llm.reset()
    reset_stats()
    trunc_text = call_llm([{"role": "user", "content": "Hello!"}], max_tokens=3)
    print(f"(b) max_tokens=3 -> finish_reason={STATS['last_finish_reason']!r}, text={trunc_text!r}")

    # (c) Statelessness: single turn vs multi-turn history
    mock_llm.reset()
    ans_alone = call_llm([{"role": "user", "content": "What is my name?"}])
    mock_llm.reset()
    ans_with_turn = call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Nice to meet you, Asha."},
        {"role": "user", "content": "What is my name?"},
    ])
    print(f"(c) Alone: {ans_alone!r}")
    print(f"    With prior turn: {ans_with_turn!r}")

    # (d) 30 simple calls in a loop -> 3 rate-limited responses recovered, 33 post calls
    mock_llm.reset()
    reset_stats()
    for i in range(30):
        call_llm([{"role": "user", "content": f"Ping {i}"}])
    print(
        f"(d) 30 calls completed: rate_limits_recovered={STATS['rate_limits']}, "
        f"total_post_calls={STATS['post_calls']}"
    )


def run_task2_classification() -> None:
    """Task 2: Prompt design and few-shot ticket classification on 146 readable tickets."""
    print("\n" + "=" * 60)
    print("TASK 2: PROMPT DESIGN AND FEW-SHOT CLASSIFICATION")
    print("=" * 60)

    tickets = pd.read_csv(os.path.join(RAW_DIR, "tickets.csv"))
    readable = tickets.loc[tickets["text"] != "..."].copy().reset_index(drop=True)
    examples_df = pd.read_csv(os.path.join(RAW_DIR, "few_shot_examples.csv"))

    weak_sys = "TICKET CLASSIFIER. Classify the ticket."
    zero_sys = (
        "TICKET CLASSIFIER. You are a support desk triage assistant for Tata Play. "
        "Classify each subscriber ticket into exactly one of the four allowed labels: "
        "billing, signal, plan_change, cancellation. "
        "Respond with only the label. Do not create new labels."
    )
    examples_block = "\n".join(
        f"Ticket: {row.text}\nLabel: {row.label}" for row in examples_df.itertuples()
    )
    few_sys = zero_sys + "\n\nExamples:\n" + examples_block

    results = {}
    for name, sys_msg in [
        ("weak", weak_sys),
        ("zero_shot", zero_sys),
        ("few_shot", few_sys),
    ]:
        mock_llm.reset()
        reset_stats()
        prompt = ChatPromptTemplate.from_messages([
            ("system", sys_msg),
            ("human", "{ticket_text}"),
        ])
        chain = prompt | lc_call_llm | StrOutputParser()
        preds = [chain.invoke({"ticket_text": t}).strip() for t in readable["text"]]
        results[name] = preds

        valid_count = sum(p in ALLOWED_LABELS for p in preds)
        correct_count = sum(
            p == true for p, true in zip(preds, readable["true_category"])
        )
        acc = correct_count / len(readable) * 100
        print(
            f"  {name:10s}: valid={valid_count}/{len(readable)}, "
            f"correct={correct_count}/{len(readable)} ({acc:.2f}%), "
            f"rate_limits_recovered={STATS['rate_limits']}"
        )

    out_df = pd.DataFrame({
        "ticket_id": readable["ticket_id"],
        "true_category": readable["true_category"],
        "zero_shot": results["zero_shot"],
        "few_shot": results["few_shot"],
    })
    out_path = os.path.join(OUT_DIR, "ticket_classification.csv")
    out_df.to_csv(out_path, index=False)
    print(f"\nWrote {out_path} ({len(out_df)} rows)")

    wrong = readable.loc[out_df["few_shot"] != out_df["true_category"]].copy()
    wrong["few_shot"] = out_df.loc[wrong.index, "few_shot"]
    print("\nTickets misclassified by few_shot:")
    for row in wrong.itertuples():
        print(
            f"  {row.ticket_id} | true={row.true_category} | pred={row.few_shot} | text={row.text!r}"
        )


def run_task3_extraction() -> None:
    """Task 3: Pydantic validation demo and structured extraction with up to 2 retries."""
    print("\n" + "=" * 60)
    print("TASK 3: VALIDATED STRUCTURED EXTRACTION WITH RETRY")
    print("=" * 60)

    # Three hand-made Pydantic demonstrations
    coerced = TicketRecord(category="billing", urgency="3", wants_refund=False)
    print(f"Pydantic demo 1 (urgency='3'): urgency={coerced.urgency!r} (type={type(coerced.urgency).__name__})")

    for label, kwargs in [
        ("urgency=9", {"category": "billing", "urgency": 9, "wants_refund": False}),
        ("category='refund'", {"category": "refund", "urgency": 2, "wants_refund": True}),
    ]:
        try:
            TicketRecord(**kwargs)
        except ValidationError as exc:
            err = exc.errors()[0]
            print(f"Pydantic demo ({label}): field={err['loc'][0]}, type={err['type']}, msg={err['msg']}")

    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "TICKET EXTRACTOR. Extract the structured ticket record from the subscriber message.\n"
            "{format_instructions}",
        ),
        ("human", "{ticket_text}"),
    ]).partial(format_instructions=parser.get_format_instructions())

    tickets = pd.read_csv(os.path.join(RAW_DIR, "tickets.csv"))
    mock_llm.reset()
    reset_stats()

    valid_first = 0
    valid_retry = 0
    manual_review = 0
    non_json_failures = 0
    chatty_prose_failures = 0
    unreadable_failures = 0
    urgency7_failures = 0
    bad_category_failures = 0
    wants_refund_true = 0
    null_sub_id = 0

    out_path = os.path.join(OUT_DIR, "ticket_extractions.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for row in tickets.itertuples():
            prompt_val = prompt.invoke({"ticket_text": row.text})
            role_map = {"system": "system", "human": "user", "ai": "assistant"}
            messages = [
                {"role": role_map.get(m.type, m.type), "content": m.content}
                for m in prompt_val.to_messages()
            ]

            parsed_record = None
            attempts = 0
            for retry_idx in range(3):  # 1 initial + up to 2 retries
                attempts = retry_idx + 1
                raw_reply = call_llm(messages)
                try:
                    parsed_record = parser.parse(raw_reply)
                    break
                except OutputParserException as exc:
                    if retry_idx == 0:
                        stripped = raw_reply.strip()
                        if not stripped.startswith("{"):
                            non_json_failures += 1
                            if row.text.strip() in ("", "..."):
                                unreadable_failures += 1
                            else:
                                chatty_prose_failures += 1
                        else:
                            if '"urgency": 7' in stripped:
                                urgency7_failures += 1
                            else:
                                bad_category_failures += 1
                    messages.append({"role": "assistant", "content": raw_reply})
                    messages.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})

            if parsed_record is not None:
                status = "valid"
                if attempts == 1:
                    valid_first += 1
                else:
                    valid_retry += 1
                if parsed_record.wants_refund:
                    wants_refund_true += 1
                if parsed_record.subscriber_id is None:
                    null_sub_id += 1
                record_payload = json.loads(parsed_record.model_dump_json())
            else:
                status = "manual_review"
                manual_review += 1
                record_payload = None

            line_obj = {
                "ticket_id": row.ticket_id,
                "status": status,
                "attempts": attempts,
                "record": record_payload,
            }
            f.write(json.dumps(line_obj) + "\n")

    first_fail_total = non_json_failures + urgency7_failures + bad_category_failures
    print(f"\nExtraction results (150 tickets):")
    print(f"  Valid on attempt 1: {valid_first}")
    print(f"  Valid after 1 retry: {valid_retry}")
    print(f"  manual_review: {manual_review}")
    print(
        f"  First-attempt failures: {first_fail_total} "
        f"(non-JSON={non_json_failures}: chatty_prose={chatty_prose_failures}, unreadable={unreadable_failures}; "
        f"schema={urgency7_failures + bad_category_failures}: urgency_7={urgency7_failures}, bad_category={bad_category_failures})"
    )
    print(f"  Rate limits recovered: {STATS['rate_limits']}")
    print(f"  Among 146 valid: wants_refund=True={wants_refund_true}, subscriber_id=None={null_sub_id}")
    print(f"Wrote {out_path}")


def keyword_baseline_top1(question: str, policy_texts: dict[str, str]) -> str:
    """Pick the policy filename sharing the most non-stop words with question."""
    q_words = set(re.findall(r"[a-z]+", question.lower())) - mock_llm.STOP
    best_file = None
    best_overlap = -1
    for fname in sorted(policy_texts):
        p_words = set(re.findall(r"[a-z]+", policy_texts[fname].lower())) - mock_llm.STOP
        overlap = len(q_words & p_words)
        if overlap > best_overlap:
            best_overlap = overlap
            best_file = fname
    return best_file


def run_task4_rag() -> None:
    """Task 4: Chunking, ChromaDB cosine retrieval, calibration, grounding, and chunk-size test."""
    print("\n" + "=" * 60)
    print("TASK 4: RETRIEVAL-AUGMENTED POLICY ASSISTANT")
    print("=" * 60)

    # (a) & (b) Chunk 400/60 and store in ChromaDB
    col_400, counts_400 = build_policy_collection(size=400, overlap=60, name="policies_400")
    print(f"Chunk counts (size=400, overlap=60), total={sum(counts_400.values())}:")
    for fname, cnt in sorted(counts_400.items()):
        print(f"  {fname}: {cnt}")

    def retrieve(query: str, k: int = 3) -> list[dict]:
        return retrieve_from_collection(col_400, query, k=k)

    # (c) Evaluate retrieval on policy_eval.csv
    eval_df = pd.read_csv(os.path.join(RAW_DIR, "policy_eval.csv")).fillna("")
    policy_texts = {}
    for fname in sorted(os.listdir(POL_DIR)):
        if fname.endswith(".txt"):
            with open(os.path.join(POL_DIR, fname), "r", encoding="utf-8") as f:
                policy_texts[fname] = f.read()

    ans_top3_hits, ans_top1_hits, kw_top1_hits = 0, 0, 0
    ans_sims, unans_sims = [], []
    retrieval_rows = []

    for row in eval_df.itertuples():
        hits = retrieve(row.question, k=3)
        top1_src = hits[0]["source"]
        top1_sim = hits[0]["similarity"]
        hit3 = row.expected_file in [h["source"] for h in hits] if row.expected_file else False
        retrieval_rows.append((hits, top1_src, top1_sim, hit3))
        if row.expected_file:
            ans_sims.append(top1_sim)
            if hit3:
                ans_top3_hits += 1
            if top1_src == row.expected_file:
                ans_top1_hits += 1
            if keyword_baseline_top1(row.question, policy_texts) == row.expected_file:
                kw_top1_hits += 1
        else:
            unans_sims.append((row.question, top1_src, top1_sim))

    print(f"\nRetrieval evaluation (12 answerable, 4 unanswerable):")
    print(f"  Answerable top-3 file hits: {ans_top3_hits}/12")
    print(f"  Answerable top-1 file correct: {ans_top1_hits}/12")
    print(
        f"  Answerable top-1 similarity range: {min(ans_sims):.3f} to {max(ans_sims):.3f} "
        f"(mean {sum(ans_sims)/len(ans_sims):.3f})"
    )
    print(
        "  Unanswerable top-1 similarities: "
        + ", ".join(f"{q[:30]}... -> {s:.3f} ({src})" for q, src, s in unans_sims)
    )
    print(f"  Keyword baseline top-1 correct: {kw_top1_hits}/12")

    # (d) Calibrate threshold and ground
    min_ans = min(ans_sims)
    max_unans = max(s for _, _, s in unans_sims)
    threshold = round((min_ans + max_unans) / 2, 3)
    margin = min_ans - max_unans
    print(f"\nCalibrated rejection threshold: {threshold:.3f} (margin={margin:.3f})")

    grounded_sys = (
        "POLICY ASSISTANT. Answer the subscriber's question using ONLY the context below. "
        "If the context does not contain the answer, reply exactly: "
        "I don't have enough information to answer that."
    )
    ungrounded_sys = "POLICY ASSISTANT. Answer the question."

    def answer(question: str, col=col_400, thresh: float = threshold) -> tuple[str, list[str]]:
        hits = retrieve_from_collection(col, question, k=3)
        if hits[0]["similarity"] < thresh:
            return "I don't have enough information to answer that.", []
        ctx_block = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
        user_msg = f"CONTEXT:\n{ctx_block}\n\nQUESTION:\n{question}"
        ans = call_llm([
            {"role": "system", "content": grounded_sys},
            {"role": "user", "content": user_msg},
        ])
        return ans, [h["source"] for h in hits]

    mock_llm.reset()
    reset_stats()
    rag_records = []
    grounded_fact_hits = 0
    unans_fallback_hits = 0

    for (hits, top1_src, top1_sim, hit3), row in zip(retrieval_rows, eval_df.itertuples()):
        g_ans, _ = answer(row.question)
        ctx_block = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
        u_msg = f"CONTEXT:\n{ctx_block}\n\nQUESTION:\n{row.question}"
        u_ans = call_llm([
            {"role": "system", "content": ungrounded_sys},
            {"role": "user", "content": u_msg},
        ])
        if row.expected_file:
            if row.expected_fact.lower() in g_ans.lower():
                grounded_fact_hits += 1
        else:
            if g_ans == "I don't have enough information to answer that.":
                unans_fallback_hits += 1

        rag_records.append({
            "question": row.question,
            "expected_file": row.expected_file,
            "top1_source": top1_src,
            "top1_similarity": round(top1_sim, 4),
            "hit_at_3": bool(hit3),
            "grounded_answer": g_ans,
            "ungrounded_answer": u_ans,
        })

    rag_out_path = os.path.join(OUT_DIR, "rag_eval.csv")
    pd.DataFrame(rag_records).to_csv(rag_out_path, index=False)
    print(f"  Grounded answers containing expected fact: {grounded_fact_hits}/12")
    print(f"  Unanswerable getting fallback sentence: {unans_fallback_hits}/4")
    print(f"Wrote {rag_out_path}")

    # (e) Chunk size 200 / overlap 30 comparison
    col_200, counts_200 = build_policy_collection(size=200, overlap=30, name="policies_200")
    mock_llm.reset()
    fact_in_top3 = 0
    grounded_200_hits = 0
    for row in eval_df.loc[eval_df["expected_file"] != ""].itertuples():
        hits_200 = retrieve_from_collection(col_200, row.question, k=3)
        joined = " ".join(h["text"] for h in hits_200)
        if row.expected_fact.lower() in joined.lower():
            fact_in_top3 += 1
        g_ans_200, _ = answer(row.question, col=col_200, thresh=threshold)
        if row.expected_fact.lower() in g_ans_200.lower():
            grounded_200_hits += 1

    print(
        f"\nChunk size comparison (size=200, overlap=30): "
        f"chunks={sum(counts_200.values())}, "
        f"expected_fact_in_top3={fact_in_top3}/12, "
        f"grounded_answers_with_fact={grounded_200_hits}/12"
    )


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    run_task1_demos()
    run_task2_classification()
    run_task3_extraction()
    run_task4_rag()


if __name__ == "__main__":
    main()
