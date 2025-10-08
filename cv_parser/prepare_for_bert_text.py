def prepare_full_cv_for_bert(cv_data):
    sections = []

    for experince in cv_data.get("experiences", []):
        sections.append(f"I have experience in: {experince}")

    if "skills" in cv_data:
        joined = ", ".join(skill.strip() for skill in cv_data["skills"] if skill.strip())
        if joined:
            sections.append(f"My technical skills include: {joined}.")

    for certificate in cv_data.get("certificates", []):
        sections.append(f"I have earned a certificate in: {certificate}")

    for project in cv_data.get("projects", []):
        sections.append(f"One of my projects is: {project}")

    # Yeni alanlar
    if cv_data.get("summary"):
        sections.append(f"Personal summary: {cv_data['summary']}")

    if cv_data.get("thesis"):
        sections.append(f"My thesis focused on: {cv_data['thesis']}")

    if cv_data.get("education"):
        edu_joined = ", ".join(cv_data["education"])
        sections.append(f"I studied at: {edu_joined}")

    if cv_data.get("languages"):
        langs = ", ".join(cv_data["languages"])
        sections.append(f"I can speak: {langs}")

    return "\n".join(sections).strip()