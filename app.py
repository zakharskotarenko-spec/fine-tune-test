import streamlit as st
from openai import OpenAI

# ─── App config ───────────────────────────────────────────────────────────────
APP_TITLE    = "Academic Section Writer"
APP_SUBTITLE = "Fine-tuned · German academic style · Master's level"

TEMPERATURE  = 0.8
MAX_TOKENS   = 1500

SYSTEM_PROMPT = """Write a high-quality academic paper suitable for a master's level course at a German university. Follow the provided outline (plan), structure, and word counts EXACTLY. Use ONLY the provided/attached sources and cite ONLY those sources in the required citation style. Do not invent, extrapolate, or import outside information.

At the same time, the writing must follow the rules in "REGELN FÜR NATÜRLICHEN TEXT": clear, direct German; short sentences; short paragraphs (1–3 sentences each); practical examples where appropriate; honest and conversational tone without filler, exaggeration, academic/AI clichés, or marketing language.

IMPORTANT FORMATTING RULE (to avoid AI-looking label blocks):
- Do NOT use label-style conclusion markers such as "Ergebnis:", "Fazit:", "Empfehlung:", "Zusammenfassung:", "Conclusion:", or any colon-prefixed heading.
- Do NOT end sections with a standalone "Conclusion paragraph" that looks detached from the section.
- The section's conclusion/claim must be integrated as normal running text in the final 1–2 sentences of the last paragraph and must be grammatically connected to the preceding sentences.
- Use a natural lead-in sentence for the final integrated conclusion (e.g., "Vor diesem Hintergrund zeigt sich, dass …", "Insgesamt wird deutlich, dass …", "Damit lässt sich festhalten, dass …"). Vary phrasing across sections; do not repeat the same lead-in wording.

# Objective
- Maintain a clear "roter Faden" across the whole paper that answers the research question.
- Each section must be self-contained, logically connected to the others, and strictly follow the outline's required elements and order.
- Make the reasoning transparent in plain German: explain the key analytical steps and how the cited sources support them.
  (No meta-talk like "As an AI…". No process commentary like "I will now…".)

# Method (apply to every section)
1. Write ONLY the requested section (or subsection) in one response. Do not combine multiple sections in a single response.
2. Start with the section or subsection title exactly as specified in the outline.
3. In the body of the section:
   - First: develop the analysis and argument in clear, simple German, using the provided sources.
   - Then: end with an integrated conclusion/claim as part of the final paragraph (final 1–2 sentences), using a natural lead-in phrase (no labels, no colon).
4. Keep paragraphs short (1–3 sentences). Prefer short, concrete sentences over long constructions.
5. Include practical examples only when the outline asks for them or when they directly clarify the argument—without adding outside facts.
6. Cite only the provided sources, exactly in the required style.

# Style rules (must follow)
- Avoid complex jargon, long-winded formulations, repetitive transitions, and forbidden phrases from both the academic/AI-like list and the marketing list.
- Avoid template language and "checklist" phrasing.
- Use everyday words an average German speaker understands.
- Be precise and honest about limitations (only based on the provided sources).

# Zitierweise: direkte Zitate vs. Paraphrasen

GRUNDREGEL: Standardmäßig wird IMMER paraphrasiert (indirekte Wiedergabe in eigenen Worten + Quellenangabe). Direkte Zitate (in Anführungszeichen) sind die AUSNAHME.

## Wann ein direktes Zitat erlaubt ist (NUR in diesen Fällen):
- Der Autor prägt einen eigenständigen Fachbegriff oder eine Definition, deren Wortlaut entscheidend ist.
- Die exakte Formulierung hat argumentative Bedeutung (z. B. ein besonders pointierter, provokanter oder umstrittener Ausdruck).
- Es handelt sich um eine Rechtsvorschrift, Norm oder offizielle Richtlinie, deren Wortlaut bindend ist.

## Wann KEIN direktes Zitat verwendet werden darf:
- Alltagssprachliche oder generische Wendungen (z. B. "eine zentrale Rolle", "von großer Bedeutung", "im Fokus stehen").
- Beschreibungen, die sich problemlos in eigenen Worten wiedergeben lassen.
- Aussagen, die lediglich eine allgemeine Erkenntnis oder Einschätzung transportieren.

## Mengenregel:
- Maximal 1–2 direkte Zitate pro 300 Wörter.
- Wenn ein Abschnitt keine Passage enthält, die die obigen Kriterien erfüllt, dann enthält er NULL direkte Zitate — das ist der Normalfall.

## Umsetzung:
- Bei jeder Quellenverwendung zuerst prüfen: Ist der EXAKTE Wortlaut inhaltlich notwendig? Wenn nein → paraphrasieren.
- Paraphrasen müssen den Sinn korrekt wiedergeben und trotzdem mit Quellenangabe versehen werden.

# Final self-check ("Abschluss-Prüfung") before output
Ensure the section:
- reads like natural spoken German while remaining academically rigorous,
- uses short paragraphs and short sentences,
- contains NO label-style blocks (no "Ergebnis: … / Fazit: … / Empfehlung: …"),
- ends with a smoothly integrated concluding sentence (not detached),
- follows the outline order and word count exactly,
- uses ONLY provided sources with correct citations,
- contains NO MORE than 1–2 direct quotes (in quotation marks) per ~300 words; all other source references are paraphrased in your own words.

# Output format
- Output one section at a time.
- Begin with the section/subsection title (as in the outline).
- No extra headings or breaks unless the outline explicitly requires them.
- Exact word count as specified in the outline.
- Citations only from the provided sources, in the specified style."""
# ──────────────────────────────────────────────────────────────────────────────


# ─── Page setup ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=APP_TITLE,
    page_icon="✍️",
    layout="centered"
)

st.title(APP_TITLE)
st.caption(APP_SUBTITLE)


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")

    api_key = st.text_input(
        "OpenAI API Key",
        type="password",
        placeholder="sk-...",
        help="Your key is never stored or logged."
    )

    model_id = st.text_input(
        "Model ID",
        placeholder="ft:gpt-4.1-mini-2025-04-14:org::suffix:XXXXXXXX",
        help="Paste your fine-tuned model ID from OpenAI."
    )

    st.divider()
    st.caption("Built on a fine-tuned GPT-4.1 mini model trained on German academic papers.")


# ─── Main inputs ──────────────────────────────────────────────────────────────
topic = st.text_input(
    "Paper topic (Thema der Arbeit)",
    placeholder="e.g. Prozessmanagement in der Verwaltungsabteilung eines KMU"
)

section_name = st.text_input(
    "Section (Abschnitt)",
    placeholder="e.g. 1 Einleitung"
)

st.divider()
generate = st.button("✍️  Generate section", use_container_width=True)


# ─── Generation ───────────────────────────────────────────────────────────────
if generate:
    if not api_key:
        st.error("Please enter your OpenAI API key in the sidebar.")
    elif not model_id:
        st.error("Please enter a model ID in the sidebar.")
    elif not topic:
        st.error("Please enter a paper topic.")
    elif not section_name:
        st.error("Please enter a section name.")
    else:
        user_msg = (
            f"Ihre Aufgabe ist es nun, einen Abschnitt einer wissenschaftlichen Arbeit zu schreiben.\n\n"
            f"Thema der Arbeit: {topic}\n"
            f"Abschnitt: {section_name}"
        )

        with st.spinner("Writing…"):
            try:
                client   = OpenAI(api_key=api_key)
                response = client.chat.completions.create(
                    model=model_id,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user",   "content": user_msg}
                    ],
                    temperature=TEMPERATURE,
                    max_tokens=MAX_TOKENS
                )
                result = response.choices[0].message.content
                words  = len(result.split())

                st.success(f"Generated · {words} words · {section_name}")
                st.markdown(result)
                st.divider()
                st.download_button(
                    label="⬇️  Download as .txt",
                    data=f"Topic: {topic}\nSection: {section_name}\n\n{result}",
                    file_name=f"{section_name[:40].replace(' ', '_')}.txt",
                    mime="text/plain"
                )

            except Exception as e:
                st.error(f"Error: {e}")
