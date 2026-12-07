import os
import re
import json
import requests
import streamlit as st
from dotenv import load_dotenv

# Chargement automatique des variables d'environnement depuis un fichier .env
load_dotenv()

# ==============================================================================
# CONFIGURATION DE LA PAGE STREAMLIT
# ==============================================================================
st.set_page_config(
    page_title="JurisConsult — Judilibre & Gemini IA",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# GESTION DES CLÉS & AUTHENTIFICATION PISTE / GEMINI
# ==============================================================================
GEMINI_KEY_ENV = os.getenv("GEMINI_API_KEY", "")
PISTE_KEY_ID_ENV = os.getenv("PISTE_KEY_ID", "") or os.getenv("PISTE_API_KEY", "")
PISTE_CLIENT_ID_ENV = os.getenv("PISTE_CLIENT_ID", "")
PISTE_CLIENT_SECRET_ENV = os.getenv("PISTE_CLIENT_SECRET", "")


def get_piste_headers(env_choice: str, piste_key_id: str, client_id: str, client_secret: str):
    """
    Construit les en-têtes HTTP pour PISTE.
    Gère le mode direct 'KeyId' (recommandé) ou le mode OAuth2 'Client Credentials'.
    """
    headers = {"Accept": "application/json"}
    
    # Mode 1 : Clé API directe (KeyId)
    if piste_key_id:
        headers["KeyId"] = piste_key_id.strip()
        return headers

    # Mode 2 : OAuth 2.0 (Client ID + Client Secret)
    if client_id and client_secret:
        token_url = (
            "https://sandbox-oauth.piste.gouv.fr/api/oauth/token"
            if env_choice == "Sandbox"
            else "https://oauth.piste.gouv.fr/api/oauth/token"
        )
        try:
            resp = requests.post(
                token_url,
                data={
                    "grant_type": "client_credentials",
                    "client_id": client_id.strip(),
                    "client_secret": client_secret.strip(),
                    "scope": "openid",
                },
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                timeout=10,
            )
            resp.raise_for_status()
            access_token = resp.json().get("access_token")
            headers["Authorization"] = f"Bearer {access_token}"
            return headers
        except Exception as e:
            st.error(f"Erreur d'authentification OAuth2 PISTE : {e}")
            return None

    return None


# ==============================================================================
# FONCTIONS API JUDILIBRE
# ==============================================================================
@st.cache_data(show_spinner=False, ttl=1800)
def search_judilibre(
    base_url: str,
    headers: dict,
    query: str,
    jurisdiction: str = "",
    chamber: str = "",
    sort: str = "score",
    page_size: int = 10,
):
    """Interroge l'endpoint /search de l'API Judilibre sur PISTE."""
    url = f"{base_url}/search"
    params = {
        "query": query,
        "page_size": page_size,
        "page": 0,
        "sort": sort,
    }
    if jurisdiction:
        params["jurisdiction"] = jurisdiction
    if chamber:
        params["chamber"] = chamber

    try:
        response = requests.get(url, headers=headers, params=params, timeout=15)
        if response.status_code == 401:
            st.error("Erreur 401 (Non autorisé) : Votre clé PISTE / KeyId est invalide.")
            return None
        elif response.status_code == 403:
            st.error(
                "Erreur 403 (Accès interdit) : Assurez-vous d'avoir validé les CGU et d'avoir rattaché "
                "l'API **Judilibre** à votre application sur https://piste.gouv.fr."
            )
            return None
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Erreur lors de la requête Judilibre : {e}")
        return None


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_decision_detail(base_url: str, headers: dict, decision_id: str):
    """Récupère le texte intégral et le zonage d'une décision spécifique."""
    url = f"{base_url}/decision"
    params = {"id": decision_id}
    try:
        response = requests.get(url, headers=headers, params=params, timeout=15)
        response.raise_for_status()
        return response.json()
    except Exception:
        return None


def clean_html_highlights(text_list):
    """Nettoie les balises HTML des fragments renvoyés par Judilibre."""
    if not text_list:
        return ""
    full_text = " [...] ".join(text_list)
    return re.sub(r"<[^>]+>", "", full_text)


# ==============================================================================
# INTÉGRATION AVEC GEMINI (google-genai ou google.generativeai)
# ==============================================================================
def call_gemini(api_key: str, model_name: str, system_prompt: str, user_prompt: str) -> str:
    """Appelle l'API Gemini avec gestion de fallback de bibliothèques."""
    # 1. Tentative avec le SDK officiel moderne 'google-genai'
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.2,  # Rigueur juridique
            ),
        )
        return response.text
    except ImportError:
        pass

    # 2. Fallback avec l'ancienne bibliothèque 'google-generativeai'
    try:
        import google.generativeai as genai_legacy

        genai_legacy.configure(api_key=api_key)
        model = genai_legacy.GenerativeModel(
            model_name=model_name,
            system_instruction=system_prompt,
        )
        response = model.generate_content(
            user_prompt,
            generation_config={"temperature": 0.2},
        )
        return response.text
    except ImportError:
        raise RuntimeError(
            "Aucun SDK Google Gemini n'est installé. Exécutez : `pip install google-genai`"
        )


# ==============================================================================
# SIDEBAR : CONFIGURATION & PARAMÈTRES
# ==============================================================================
with st.sidebar:
    st.header("⚙️ Configuration")

    # Clé Gemini
    st.subheader("1. API Gemini")
    gemini_key = st.text_input(
        "Clé API Gemini",
        value=GEMINI_KEY_ENV,
        type="password",
        help="Lue automatiquement depuis GEMINI_API_KEY ou à saisir ici.",
    )
    if gemini_key:
        st.caption("🟢 Clé Gemini active")
    else:
        st.caption("🔴 Clé Gemini manquante")

    gemini_model = st.selectbox(
        "Modèle Gemini",
        options=["gemini-2.5-flash", "gemini-2.5-pro"],
        index=0,
    )

    # Clé PISTE
    st.subheader("2. API Judilibre (PISTE)")
    piste_env = st.selectbox("Environnement PISTE", ["Production", "Sandbox"], index=0)
    base_url = (
        "https://sandbox-api.piste.gouv.fr/cassation/judilibre/v1.0"
        if piste_env == "Sandbox"
        else "https://api.piste.gouv.fr/cassation/judilibre/v1.0"
    )

    piste_key_id = st.text_input(
        "PISTE KeyId (API Key)",
        value=PISTE_KEY_ID_ENV,
        type="password",
        help="Clé fournie dans votre application sur le portail PISTE.",
    )

    with st.expander("Optionnel : OAuth2 Client ID/Secret"):
        client_id = st.text_input("Client ID", value=PISTE_CLIENT_ID_ENV, type="password")
        client_secret = st.text_input("Client Secret", value=PISTE_CLIENT_SECRET_ENV, type="password")

    st.markdown("---")
    st.subheader("3. Format de restitution IA")
    task_type = st.radio(
        "Livrable attendu :",
        [
            "📝 Note de synthèse juridique",
            "⚖️ Bloc de motivation judiciaire",
        ],
        index=0,
    )


# ==============================================================================
# CORPS DE L'APPLICATION
# ==============================================================================
st.title("🏛️ JurisConsult — Judilibre & Assistant Gemini")
st.markdown(
    """
    Recherchez les décisions de justice officielles sur l'API **Judilibre** de la Cour de cassation, 
    sélectionnez les arrêts les plus pertinents et générez en un clic une **note de synthèse** ou un **bloc de motivation** structuré.
    """
)

# --- ZONE DE FILTRES ---
with st.container():
    col_query, col_sort = st.columns([3, 1])
    with col_query:
        search_query = st.text_input(
            "🔍 Mots-clés de recherche juridique",
            placeholder="Ex : rupture brutale relations commerciales établies préavis suffisant",
        )
    with col_sort:
        sort_by = st.selectbox("Tri", options=["score", "date"], format_func=lambda x: "Pertinence" if x == "score" else "Date de décision")

    col_jur, col_chamb, col_max = st.columns(3)
    with col_jur:
        jurisdiction_map = {
            "Toutes": "",
            "Cour de cassation": "cc",
            "Cours d'appel": "ca",
            "Tribunaux judiciaires": "tj",
        }
        selected_jur_label = st.selectbox("Juridiction", list(jurisdiction_map.keys()))
        jurisdiction_val = jurisdiction_map[selected_jur_label]

    with col_chamb:
        chamber_map = {
            "Toutes les chambres": "",
            "Chambre commerciale (comm)": "comm",
            "Chambre sociale (soc)": "soc",
            "Première civ. (civ1)": "civ1",
            "Deuxième civ. (civ2)": "civ2",
            "Troisième civ. (civ3)": "civ3",
            "Chambre criminelle (cr)": "cr",
            "Assemblée plénière (pl)": "pl",
            "Chambre mixte (mi)": "mi",
        }
        selected_chamb_label = st.selectbox("Chambre", list(chamber_map.keys()))
        chamber_val = chamber_map[selected_chamb_label]

    with col_max:
        page_size = st.slider("Nombre de résultats max", min_value=3, max_value=20, value=6)

    btn_search = st.button("Lancer la recherche", type="primary", use_container_width=True)

# Initialisation du Session State
if "search_results" not in st.session_state:
    st.session_state["search_results"] = None
if "selected_decisions" not in st.session_state:
    st.session_state["selected_decisions"] = {}

# --- EXÉCUTION DE LA RECHERCHE ---
if btn_search:
    if not search_query.strip():
        st.warning("Veuillez saisir au moins un mot-clé de recherche.")
    else:
        headers = get_piste_headers(piste_env, piste_key_id, client_id, client_secret)
        if not headers:
            st.error("Veuillez renseigner une clé `PISTE_KEY_ID` (ou Client ID/Secret) dans la barre latérale ou dans le fichier `.env`.")
        else:
            with st.spinner("Interrogation de l'API Judilibre en cours..."):
                res = search_judilibre(
                    base_url=base_url,
                    headers=headers,
                    query=search_query,
                    jurisdiction=jurisdiction_val,
                    chamber=chamber_val,
                    sort=sort_by,
                    page_size=page_size,
                )
                if res and "results" in res:
                    st.session_state["search_results"] = res
                    # Sélectionner par défaut les 3 premiers
                    st.session_state["selected_decisions"] = {
                        item["id"]: (i < 3) for i, item in enumerate(res["results"])
                    }
                else:
                    st.session_state["search_results"] = None

# --- AFFICHAGE DES RÉSULTATS ---
results_data = st.session_state.get("search_results")

if results_data:
    decisions = results_data.get("results", [])
    total_count = results_data.get("total", len(decisions))
    st.success(f"**{total_count}** décision(s) répertoriée(s) — Affichage des **{len(decisions)}** résultats les plus pertinents :")

    st.markdown("### 📋 Sélection des arrêts à intégrer dans l'analyse IA")

    headers = get_piste_headers(piste_env, piste_key_id, client_id, client_secret)

    for doc in decisions:
        doc_id = doc.get("id")
        number = doc.get("number", "Pourvoi non renseigné")
        date = doc.get("decision_date", "Date inconnue")
        solution = doc.get("solution", "Non précisée")
        chamber = doc.get("chamber", "")
        juridiction = doc.get("jurisdiction", "")
        summary = doc.get("summary") or ""
        highlights = doc.get("highlights", {}).get("text", [])
        snippet_text = clean_html_highlights(highlights)

        col_check, col_card = st.columns([0.5, 9.5])

        with col_check:
            # Checkbox de sélection individuelle
            is_checked = st.checkbox(
                "Inclure",
                value=st.session_state["selected_decisions"].get(doc_id, True),
                key=f"check_{doc_id}",
                label_visibility="collapsed",
            )
            st.session_state["selected_decisions"][doc_id] = is_checked

        with col_card:
            header_title = f"**Arrêt n° {number}** du {date} — *{juridiction.upper()} / {chamber.upper()}* ({solution.capitalize()})"
            with st.expander(header_title, expanded=False):
                if summary:
                    st.info(f"**Sommaire officiel :**\n{summary}")
                elif snippet_text:
                    st.write(f"**Extrait pertinent :** ... {snippet_text} ...")
                else:
                    st.write("*Aucun résumé disponible pour cette décision.*")

                # Bouton pour visualiser la décision complète
                if st.button("📄 Charger le texte intégral", key=f"btn_full_{doc_id}"):
                    with st.spinner("Téléchargement de l'arrêt complet..."):
                        full_doc = fetch_decision_detail(base_url, headers, doc_id)
                        if full_doc and "text" in full_doc:
                            st.text_area("Texte complet de la décision", full_doc["text"], height=300)
                        else:
                            st.error("Impossible de récupérer le texte intégral de cet arrêt.")

    st.markdown("---")

    # --- SECTION GÉNÉRATION GEMINI ---
    st.subheader(f"⚡ Génération : {task_type}")

    consigne_libre = st.text_area(
        "Précisions ou angle particulier pour l'IA (optionnel) :",
        placeholder="Ex : Mettre l'accent sur les critères du préavis raisonnable et le caractère prévisible de la rupture.",
        height=80,
    )

    if st.button("✨ Lancer la génération avec Gemini", type="primary"):
        # Vérification des sélections
        selected_ids = [did for did, checked in st.session_state["selected_decisions"].items() if checked]
        
        if not selected_ids:
            st.warning("Veuillez cocher au moins une décision dans la liste ci-dessus.")
        elif not gemini_key.strip():
            st.error("Veuillez renseigner votre clé API Gemini dans le panneau latéral.")
        else:
            with st.spinner("Récupération des textes complets et analyse par Gemini en cours..."):
                # Récupération des décisions complètes sélectionnées
                corpus_text = []
                for s_id in selected_ids:
                    detail = fetch_decision_detail(base_url, headers, s_id)
                    if detail:
                        text_content = detail.get("text", "")
                        corpus_text.append(
                            f"=== DÉCISION ID {s_id} ===\n"
                            f"Numéro : {detail.get('number', '')}\n"
                            f"Date : {detail.get('decision_date', '')}\n"
                            f"Juridiction : {detail.get('jurisdiction', '')} - Chambre : {detail.get('chamber', '')}\n"
                            f"Solution : {detail.get('solution', '')}\n"
                            f"Sommaire : {detail.get('summary', '')}\n"
                            f"Texte intégral :\n{text_content[:8000]}\n"  # Tronqué si trop volumineux pour éviter le débordement
                        )
                    else:
                        # Repli sur les éléments du résultat de recherche si détail indisponible
                        doc_src = next((d for d in decisions if d.get("id") == s_id), {})
                        corpus_text.append(
                            f"=== DÉCISION ID {s_id} ===\n"
                            f"Numéro : {doc_src.get('number', '')}\n"
                            f"Date : {doc_src.get('decision_date', '')}\n"
                            f"Extraits : {clean_html_highlights(doc_src.get('highlights', {}).get('text', []))}\n"
                        )

                corpus_joint = "\n\n".join(corpus_text)

                # Construction du prompt selon le livrable choisi
                if "Note de synthèse" in task_type:
                    system_instruction = (
                        "Tu es un juriste consultant de haut niveau et universitaire spécialiste du contentieux français. "
                        "Rédige une note de synthèse juridique claire, rigoureuse et directement exploitable sur la question faisant "
                        "l'objet des arrêts transmis. Tu dois impérativement respecter la structure suivante :\n"
                        "1. INTITULÉ ET PROBLÉMATIQUE JURIDIQUE\n"
                        "2. PRINCIPES DE DROIT POSITIF ET JURISPRUDENCE CONSTANTE\n"
                        "3. ANALYSE CRITIQUE COMPARATIVE DES ARRÊTS FOURNIS (Visas, faits constants, solutions, revirements ou nuances)\n"
                        "4. PORTÉE PRATIQUE, RISQUES ET RECOMMANDATIONS OPÉRATIONNELLES\n"
                        "5. TABLEAU RÉCAPITULATIF (Pourvoi, Date, Chambre, Solution, Portée)"
                    )
                else:
                    system_instruction = (
                        "Tu es un magistrat ou un avocat aux Conseils rédigeant un bloc de motivation juridique conforme aux standards "
                        "de la Cour de cassation et de l'École Nationale de la Magistrature (ENM) ou prêt pour des écritures judiciaires. "
                        "Adopte un style direct, rigoureux, neutre et percutant. Tu dois structurer ton bloc de motivation ainsi :\n"
                        "1. VISAS DES TEXTES APPLICABLES ('Vu les articles...')\n"
                        "2. ÉNONCÉ DE LA RÈGLE DE DROIT / MAJEURE ('Il résulte de ce texte que...')\n"
                        "3. APPRÉCIATION JURIDIQUE ET APPLICATION DU SYLLOGISME (Mineure : faits qualifiés, examen des griefs et rejet/accueil)\n"
                        "4. DISPOSITIF MOTIVÉ OU CONCLUSION"
                    )

                user_prompt = (
                    f"Question de recherche : {search_query}\n"
                    f"Consigne particulière : {consigne_libre if consigne_libre else 'Aucune'}\n\n"
                    f"Voici les décisions issues de Judilibre à exploiter rigoureusement :\n\n"
                    f"{corpus_joint}"
                )

                try:
                    result_text = call_gemini(
                        api_key=gemini_key,
                        model_name=gemini_model,
                        system_prompt=system_instruction,
                        user_prompt=user_prompt,
                    )
                    st.markdown("### 📄 Résultat de l'analyse")
                    st.markdown(result_text)

                    # Bouton de téléchargement
                    st.download_button(
                        label="📥 Télécharger le document en Markdown (.md)",
                        data=result_text,
                        file_name="analyse_juridique_judilibre.md",
                        mime="text/markdown",
                    )
                except Exception as ex:
                    st.error(f"Erreur lors de la génération par Gemini : {ex}")

elif results_data is not None and not results_data.get("results"):
    st.info("Aucune décision ne correspond exactement à vos critères de recherche.")
