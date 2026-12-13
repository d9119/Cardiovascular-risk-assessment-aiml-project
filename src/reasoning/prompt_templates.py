def radiology_reasoning_prompt(
    age,
    sex,
    view,
    predictions,
    heatmap_summary
):
    """
    predictions: list of tuples -> [(label, prob), ...]
    heatmap_summary: short description string
    """

    pred_lines = "\n".join(
        [f"- {label}: {prob:.2f}" for label, prob in predictions]
    )

    prompt = f"""
You are an AI assistant generating a short radiology-style explanation.

STRICT RULES:
- Do NOT invent patient history or findings.
- Use ONLY the provided predictions and heatmap description.
- Use cautious clinical language: "suggests", "consistent with".
- Mention probabilities explicitly.
- Keep the explanation 2–3 sentences.

Patient:
- Age: {age}
- Sex: {sex}
- View: {view}

Model predictions:
{pred_lines}

Heatmap evidence:
{heatmap_summary}

TASK:
Write a concise radiology-style note explaining WHY the model predicted the above findings.
"""
    return prompt.strip()
