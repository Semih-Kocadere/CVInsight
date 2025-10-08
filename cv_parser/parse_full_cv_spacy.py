import spacy
import re

# Sadece EN modeli zorunlu
nlp = spacy.load("en_core_web_md")

known_sections = {
    "experiences": [
        # EN
        "experience", "work experience", "employment", "job history",
        "professional background", "career summary", "my experience",
        "employment record", "job experience", "roles I've had",
        "my career", "employment overview", "experience of me",
        "career history", "professional experience", "work background",
        "positions held", "previous roles", "work record",
        # TR
        "deneyim", "iş deneyimi", "çalışma deneyimi", "kariyer özeti",
        "profesyonel geçmiş", "çalışma geçmişi", "iş geçmişi", "görevlerim",
        "kariyer geçmişi", "önceki görevler", "çalışma özeti", "iş kayıtları"
    ],
    "skills": [
        # EN
        "skills", "technical skills", "abilities", "competencies",
        "what i know", "my tools", "proficiencies", "my abilities",
        "technologies", "tools I use", "capabilities", "areas of expertise",
        "core skills", "professional skills", "key skills",
        # TR
        "beceriler", "yetenekler", "teknik beceriler", "yeterlilikler",
        "kullandığım araçlar", "teknolojiler", "yazılım becerileri",
        "yetkinlikler", "uzmanlık alanları", "temel beceriler", "ana yetenekler"
    ],
    "certificates": [
        # EN
        "certificates", "certifications", "achievements", "trainings",
        "badges", "licenses", "earned certificates", "educational achievements",
        "diplomas", "accreditations", "completed courses", "awards",
        # TR
        "sertifikalar", "sertifikalarım", "eğitimler", "kurslar",
        "başarılar", "lisanslar", "katılım belgeleri", "diplomalar",
        "ödüller", "tamamlanan kurslar", "akreditasyonlar"
    ],
    "projects": [
        # EN
        "projects", "main projects", "personal projects", "academic projects",
        "side projects", "my work", "things I've built", "portfolio",
        "project experience", "research projects", "development projects",
        "featured projects", "key projects",
        # TR
        "projeler", "ana projeler", "kişisel projeler", "akademik projeler",
        "yan projeler", "yaptıklarım", "portföy", "proje deneyimi",
        "araştırma projeleri", "geliştirme projeleri", "öne çıkan projeler",
        "başlıca projeler"
    ]
}


def get_section_name(line, threshold=0.75):
    doc_en = nlp(line.lower())
    best_match = None
    best_score = 0.0

    for section, keywords in known_sections.items():
        for keyword in keywords:
            kw_en = nlp(keyword)
            sim_en = doc_en.similarity(kw_en)

            if sim_en > best_score:
                best_score = sim_en
                best_match = section

    return best_match if best_score >= threshold else None


def parse_full_cv_spacy(text):
    lines = text.splitlines()
    data = {
        "experiences": [],
        "skills": [],
        "certificates": [],
        "projects": [],
        "summary": "",
        "languages": [],
        "education": [],
        "thesis": ""
    }
    current_section = None
    buffer = []

    def flush_buffer():
        if current_section and buffer:
            content = " ".join(buffer).strip()
            if current_section == "skills":
                data["skills"].extend([s.strip() for s in content.split(",")])
            else:
                data[current_section].append(content)

    for line in lines:
        line_clean = line.strip()
        if not line_clean:
            flush_buffer()
            buffer = []
            continue

        section = get_section_name(line_clean)
        if section:
            flush_buffer()
            current_section = section
            buffer = []
        else:
            buffer.append(line_clean)

    flush_buffer()

    # Summary / Özet
    match = re.search(r"(summary|özet)\n(.*?)\n", text, re.DOTALL | re.IGNORECASE)
    if match:
        data["summary"] = match.group(2).strip()

    # Thesis / Tez
    thesis_match = re.search(r"(thesis|tez).*?on[\:\"]?\s*(.*?)\n", text, re.IGNORECASE)
    if thesis_match:
        data["thesis"] = thesis_match.group(2).strip()

    # Education / Eğitim
    edu_blocks = re.findall(r"(\w+ University.*?|.*Üniversitesi.*?)\n", text)
    data["education"].extend(edu_blocks)

    # Languages / Diller
    lang_block = re.search(r"(languages|diller)\n(.*?)\n\n", text, re.IGNORECASE | re.DOTALL)
    if lang_block:
        lines = lang_block.group(2).strip().split("\n")
        for l in lines:
            if "–" in l:
                lang, _ = l.split("–", 1)
                data["languages"].append(lang.strip())

    return data
