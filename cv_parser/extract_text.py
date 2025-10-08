# extract_text.py

import pdfplumber


def extract_text_from_pdf(pdf_path):
    import pdfplumber
    full_text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    full_text += page_text + "\n"
    except Exception as e:
        raise RuntimeError(f"PDF okunurken hata oluştu: {e}")

    if not full_text.strip():
        raise RuntimeError(
            "PDF başarıyla açıldı ancak okunabilir metin bulunamadı. Lütfen metin içeren bir PDF yükleyin.")

    return full_text.strip()
