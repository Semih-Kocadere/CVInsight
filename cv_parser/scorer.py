from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-mpnet-base-v2")  # Daha güçlü model

def compute_similarity(cv_text, job_text):
    embeddings = model.encode([cv_text, job_text], convert_to_tensor=True)
    score = util.pytorch_cos_sim(embeddings[0], embeddings[1])
    return float(score.item())

def categorize_score(score, return_full=False):
    """
    Eğer return_full=True verilirse hem etiket hem açıklama döner.
    Aksi takdirde sadece etiket string döner.
    """
    if score >= 0.90:
        label = "✅ Excellent Match"
        desc = "The candidate is highly aligned with the job requirements. Almost a perfect fit."
    elif score >= 0.70:
        label = "🟢 Very Good Match"
        desc = "The candidate shows strong alignment with most qualifications and experience."
    elif score >= 0.50:
        label = "🟡 Moderate Match"
        desc = "The candidate fits many aspects of the role but may lack some key areas."
    elif score >= 0.40:
        label = "🟠 Weak Match"
        desc = "The candidate has partial relevance but may not meet core expectations."
    else:
        label = "🔴 Not Suitable"
        desc = "The candidate's profile does not align with the job description."

    return (label, desc) if return_full else label
