# -*- coding: utf-8 -*-
"""
GraphMERT v2 — Pipeline amélioré : GLiNER + Ollama
====================================================
Modèles Ollama utilisés :
  • Embedding : qwen3-embedding:0.6b   (via /api/embed)
  • LLM       : minimax-m2.7:cloud     (via /api/chat)
  • Endpoint  : http://localhost:11434  (défaut Ollama)

Améliorations apportées :
  1. Désambiguïsation des entités  (DBSCAN + similarité cosinus)
  2. Extraction de relations typées via LLM  (ex: PROPOSE, SUPERVISE, SANCTIONNE…)
  3. Filtrage par criticité dans la recherche sémantique
  4. Visualisation interactive avec PyVis  (.html navigable)
"""

# ── 0. Installation ──────────────────────────────────────────────────────────
# !uv pip install gliner networkx scikit-learn pyvis ollama
# Ollama doit être lancé localement :  ollama serve
# Puis tirer les modèles :
#   ollama pull qwen3-embedding:0.6b
#   ollama pull minimax-m2.7:cloud


# ── 1. Corpus + métadonnées ──────────────────────────────────────────────────
CORPUS = [
    # Produits & services
    "La Société Générale propose un crédit immobilier à taux fixe de 3,8% sur 20 ans.",
    "BNP Paribas a lancé un livret d'épargne entreprise avec un taux boosté à 4% pendant 3 mois.",
    "Le Crédit Agricole offre une assurance-vie multisupport combinant fonds euros et unités de compte.",
    "La Banque Postale a introduit un compte courant sans frais pour les étudiants boursiers.",
    "ING Direct propose un compte d'épargne en ligne sans plafond et sans frais de gestion.",
    "Boursorama a développé un service de bourse en ligne avec des frais de courtage à 0,5%.",
    "LCL commercialise une carte bancaire premium incluant une assurance voyage et une conciergerie.",
    "Hello Bank offre un découvert autorisé pouvant atteindre 1500 euros sans frais supplémentaires.",
    # Risque & conformité
    "Le comité de risque a identifié une exposition excessive au risque de contrepartie sur les dérivés OTC.",
    "La direction compliance a émis une alerte sur le non-respect des règles KYC pour 12 comptes corporate.",
    "Le ratio de liquidité LCR de la banque est tombé en dessous du seuil réglementaire de 100%.",
    "Une revue interne a révélé des lacunes dans la politique de gestion du risque opérationnel.",
    "Le département AML a détecté des transactions suspectes liées à un réseau de sociétés écrans en Europe de l'Est.",
    "La filiale luxembourgeoise n'a pas respecté les obligations de déclaration FATCA auprès de l'IRS américain.",
    "Le conseil d'administration a approuvé un plan de redressement pour réduire le ratio NPL de 8% à 4%.",
    "L'audit interne a relevé des faiblesses dans les contrôles de second niveau sur le trading de produits structurés.",
    # Clients & comportements
    "Jean Dupont, client premium depuis 15 ans, a transféré 200 000 euros vers un concurrent suite à une insatisfaction.",
    "Le segment des millennials représente désormais 38% des nouveaux comptes ouverts en ligne.",
    "Marie Laurent a contracté un prêt personnel de 25 000 euros pour financer la rénovation de son appartement.",
    "Le taux d'attrition des clients professionnels a augmenté de 12% au dernier trimestre.",
    "Les clients de la banque privée affichent un encours moyen de 2,3 millions d'euros en actifs sous gestion.",
    "Ahmed Benali a fait l'objet d'une procédure de surendettement après l'accumulation de trois crédits revolving.",
    "La satisfaction client NPS a progressé de 7 points suite au déploiement du nouveau service de messagerie sécurisée.",
    "Une étude interne montre que 67% des clients utilisent l'application mobile au moins une fois par semaine.",
    # Marchés & instruments financiers
    "La banque a émis une obligation verte de 500 millions d'euros à 7 ans pour financer des projets énergétiques.",
    "Le desk taux a pris une position longue sur les OAT françaises anticipant une baisse des taux directeurs de la BCE.",
    "La volatilité implicite sur l'indice CAC 40 a atteint 28% suite aux tensions géopolitiques au Moyen-Orient.",
    "Un swap de taux d'intérêt a été conclu avec Airbus pour couvrir son exposition au risque de taux sur 10 ans.",
    "La valeur du portefeuille de titrisation CLO a subi une décote de 15% en raison de la dégradation des sous-jacents.",
    "La banque a structuré un produit à capital garanti indexé sur la performance du S&P 500 et du Nikkei.",
    "Les positions sur futures EUR/USD ont généré une perte de mark-to-market de 3,2 millions d'euros ce mois-ci.",
    "Le comité d'investissement a décidé de réduire l'exposition aux obligations high yield d'entreprises américaines.",
    # Incidents & fraude
    "Une cyberattaque par ransomware a paralysé le système de paiements interbancaires pendant 6 heures.",
    "Quinze faux conseillers bancaires ont orchestré une fraude au virement de 4,5 millions d'euros ciblant des retraités.",
    "Un trader de la salle des marchés a dissimulé des positions perdantes représentant 18 millions d'euros d'exposition.",
    "Une faille dans l'API de l'application mobile a exposé les données de 50 000 clients pendant 72 heures.",
    "Un réseau de mule financière a utilisé des comptes dormants pour blanchir des fonds issus du trafic de stupéfiants.",
    "Le système de scoring antifraude a généré 2 300 faux positifs en une semaine, bloquant des transactions légitimes.",
    # Réglementation
    "Bâle IV impose un plancher de capital fondé sur les risques pondérés calculés selon l'approche standard.",
    "La directive MiFID II oblige les banques à enregistrer toutes les communications liées aux ordres de bourse.",
    "L'EBA a publié de nouvelles orientations sur la gestion du risque ESG dans les portefeuilles bancaires.",
    "Le règlement DORA contraint les établissements financiers à tester leur résilience opérationnelle chaque année.",
    "La DGSF a infligé une amende de 12 millions d'euros à une banque régionale pour manquements à la lutte anti-blanchiment.",
    "Le cadre IFRS 9 oblige les banques à provisionner les pertes de crédit attendues dès l'octroi du prêt.",
]

ENTITY_LABELS = [
    'banque', 'produit financier', 'réglementation',
    'personne', 'montant', 'taux',
    'risque', 'instrument financier', 'organisation de supervision', 'incident',
]

METADATA = [
    {"domain": "produits",       "criticite": "faible"},
    {"domain": "produits",       "criticite": "faible"},
    {"domain": "produits",       "criticite": "faible"},
    {"domain": "produits",       "criticite": "faible"},
    {"domain": "produits",       "criticite": "faible"},
    {"domain": "produits",       "criticite": "faible"},
    {"domain": "produits",       "criticite": "faible"},
    {"domain": "produits",       "criticite": "faible"},
    {"domain": "risque",         "criticite": "haute"},
    {"domain": "risque",         "criticite": "haute"},
    {"domain": "risque",         "criticite": "haute"},
    {"domain": "risque",         "criticite": "haute"},
    {"domain": "risque",         "criticite": "critique"},
    {"domain": "risque",         "criticite": "critique"},
    {"domain": "risque",         "criticite": "haute"},
    {"domain": "risque",         "criticite": "haute"},
    {"domain": "clients",        "criticite": "moyenne"},
    {"domain": "clients",        "criticite": "faible"},
    {"domain": "clients",        "criticite": "faible"},
    {"domain": "clients",        "criticite": "moyenne"},
    {"domain": "clients",        "criticite": "faible"},
    {"domain": "clients",        "criticite": "moyenne"},
    {"domain": "clients",        "criticite": "faible"},
    {"domain": "clients",        "criticite": "faible"},
    {"domain": "marches",        "criticite": "moyenne"},
    {"domain": "marches",        "criticite": "moyenne"},
    {"domain": "marches",        "criticite": "haute"},
    {"domain": "marches",        "criticite": "moyenne"},
    {"domain": "marches",        "criticite": "haute"},
    {"domain": "marches",        "criticite": "moyenne"},
    {"domain": "marches",        "criticite": "haute"},
    {"domain": "marches",        "criticite": "haute"},
    {"domain": "incidents",      "criticite": "critique"},
    {"domain": "incidents",      "criticite": "critique"},
    {"domain": "incidents",      "criticite": "critique"},
    {"domain": "incidents",      "criticite": "critique"},
    {"domain": "incidents",      "criticite": "critique"},
    {"domain": "incidents",      "criticite": "haute"},
    {"domain": "reglementation", "criticite": "haute"},
    {"domain": "reglementation", "criticite": "haute"},
    {"domain": "reglementation", "criticite": "haute"},
    {"domain": "reglementation", "criticite": "haute"},
    {"domain": "reglementation", "criticite": "critique"},
    {"domain": "reglementation", "criticite": "haute"},
]

print(f'Corpus  : {len(CORPUS)} phrases | {len(ENTITY_LABELS)} types d\'entités')


# ── 2. Extraction NER (GLiNER) ───────────────────────────────────────────────
from gliner import GLiNER
from collections import defaultdict

print('\nChargement GLiNER...')
ner = GLiNER.from_pretrained('urchade/gliner_medium-v2.1')
print('✓ GLiNER prêt')

raw_entity_index = {}   # {mention_brute: {type, sources, raw}}

for i, text in enumerate(CORPUS):
    preds = ner.predict_entities(text, ENTITY_LABELS, threshold=0.4)
    for e in preds:
        name = e['text'].strip().lower()
        if name not in raw_entity_index:
            raw_entity_index[name] = {'type': e['label'], 'sources': [], 'raw': e['text']}
        if i not in raw_entity_index[name]['sources']:
            raw_entity_index[name]['sources'].append(i)

print(f'✓ {len(raw_entity_index)} entités brutes extraites')


# ── 3. AMÉLIORATION 1 — Désambiguïsation par clustering DBSCAN ───────────────
"""
Problème : 'Société Générale' et 'la Société Générale' sont deux nœuds distincts.
Solution : on encode toutes les mentions, on regroupe par similarité cosinus via
           DBSCAN (eps contrôle le seuil), puis on fusionne vers un nom canonique.
"""
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_similarity
import ollama

# ── Configuration Ollama ─────────────────────────────────────────────────────
OLLAMA_HOST      = 'http://localhost:11434'
EMBED_MODEL      = 'qwen3-embedding:0.6b'
LLM_MODEL        = 'minimax-m2.7:cloud'

# Instruction préfixée pour l'embedding (Qwen3 suit le schéma <instruct>…)
EMBED_INSTRUCTION = (
    'Représente ce texte pour identifier des relations entre entités '
    'dans le domaine bancaire et financier.'
)

_ollama_client = ollama.Client(host=OLLAMA_HOST)


def _embed_batch(texts: list[str], instruction: str | None = None) -> np.ndarray:
    """
    Encode une liste de textes via Ollama /api/embed.
    Si `instruction` est fournie, elle est préfixée selon le format Qwen3 :
        <instruct>{instruction}\n<query>{text}
    Retourne un tableau numpy (N, dim) L2-normalisé.
    """
    if instruction:
        inputs = [f'<instruct>{instruction}\n<query>{t}' for t in texts]
    else:
        inputs = texts

    # Ollama accepte plusieurs textes en une seule requête
    resp   = _ollama_client.embed(model=EMBED_MODEL, input=inputs)
    embs   = np.array(resp['embeddings'], dtype=np.float32)

    # Normalisation L2 (cosine similarity via produit scalaire)
    norms  = np.linalg.norm(embs, axis=1, keepdims=True)
    norms  = np.where(norms == 0, 1.0, norms)
    return embs / norms


print(f'\nTest de connexion Ollama ({OLLAMA_HOST})…')
try:
    models_resp = _ollama_client.list()
    available_models = {
        m['model'] if isinstance(m, dict) else getattr(m, 'model', '')
        for m in models_resp.get('models', [])
    }
    missing_models = [
        model for model in (EMBED_MODEL, LLM_MODEL)
        if model not in available_models
    ]

    print(f'✓ Ollama accessible')
    print(f'  Embedding : {EMBED_MODEL}')
    print(f'  LLM       : {LLM_MODEL}')
    if missing_models:
        available_str = ', '.join(sorted(available_models)) or '(aucun modèle)'
        missing_str = ', '.join(missing_models)
        raise RuntimeError(
            'Modèle(s) Ollama introuvable(s).\n'
            f'Requis : {missing_str}\n'
            f'Disponibles : {available_str}\n'
            'Installez les modèles manquants avec `ollama pull <modele>` '
            'ou adaptez la configuration du script.'
        )
except Exception as e:
    if isinstance(e, RuntimeError):
        raise
    raise RuntimeError(
        f'Impossible de joindre Ollama sur {OLLAMA_HOST}.\n'
        f'Lancez « ollama serve » puis réessayez.\nDétail : {e}'
    )

raw_names = list(raw_entity_index.keys())
print(f'\nEncoding de {len(raw_names)} mentions brutes…')
raw_embs  = _embed_batch(raw_names)   # pas d'instruction pour les noms courts

# Distance cosinus = 1 - similarité  →  DBSCAN dans l'espace des distances
dist_matrix  = 1.0 - (raw_embs @ raw_embs.T)
dist_matrix  = np.clip(dist_matrix, 0, 2)

CLUSTER_EPS  = 0.12   # ≈ similarité > 0.88 pour fusionner
db           = DBSCAN(eps=CLUSTER_EPS, min_samples=1, metric='precomputed')
labels       = db.fit_predict(dist_matrix)

# Construire entity_index désambiguïsé : on garde la mention la plus courte comme nom canonique
canonical_map = {}          # {mention_brute: nom_canonique}
clusters      = defaultdict(list)
for idx, lbl in enumerate(labels):
    clusters[lbl].append(idx)

entity_index = {}           # {nom_canonique: {type, sources, raw, aliases}}
for lbl, indices in clusters.items():
    names_in_cluster = [raw_names[i] for i in indices]
    # Nom canonique = mention la plus courte (heuristique simple ; remplacer par TF-IDF si besoin)
    canonical = min(names_in_cluster, key=len)
    merged_sources = []
    merged_type    = raw_entity_index[names_in_cluster[0]]['type']
    for n in names_in_cluster:
        for src in raw_entity_index[n]['sources']:
            if src not in merged_sources:
                merged_sources.append(src)
        canonical_map[n] = canonical
    entity_index[canonical] = {
        'type':    merged_type,
        'sources': merged_sources,
        'raw':     canonical,
        'aliases': [n for n in names_in_cluster if n != canonical],
    }

print(f'\n✓ Désambiguïsation terminée')
print(f'  Avant : {len(raw_names)} mentions  →  Après : {len(entity_index)} entités canoniques')

# Aperçu par type
by_type = defaultdict(list)
for name, meta in entity_index.items():
    by_type[meta['type']].append(name)
for t, names in sorted(by_type.items()):
    print(f'  {t:30s} ({len(names):2d}) : {", ".join(names[:5])}{" …" if len(names)>5 else ""}')


# ── 4. Embeddings phrases & entités canoniques ───────────────────────────────
print('\nEncoding des phrases via Ollama…')
sent_emb = _embed_batch(CORPUS, instruction=EMBED_INSTRUCTION)

entity_names = list(entity_index.keys())
print(f'Encoding de {len(entity_names)} entités canoniques via Ollama…')
ent_emb = _embed_batch(entity_names)   # noms courts → pas d'instruction

print(f'\n✓ Phrases  : {sent_emb.shape}')
print(f'✓ Entités  : {ent_emb.shape}')


# ── 5. AMÉLIORATION 2 — Extraction de relations typées via LLM (Ollama) ──────
"""
Pour chaque paire (entité_A, entité_B) co-présente dans une même phrase,
on demande à minimax-m2.7:cloud (via Ollama) de qualifier la relation.
Exemples de labels : PROPOSE, SUPERVISE, SANCTIONNE, EXPOSE_A, DETECTE, COUVRE…

L'appel LLM est lancé sur toutes les paires uniques de co-occurrences,
dans la limite de MAX_LLM_CALLS pour contrôler la latence.
"""

import itertools

RELATION_LABELS = [
    "PROPOSE", "OFFRE", "EMIS_PAR",
    "SUPERVISE", "REGLEMENTE", "SANCTIONNE", "OBLIGE",
    "EXPOSE_A", "COUVRE", "DETECTE", "IMPLIQUE",
    "UTILISE", "APPARTIENT_A", "IMPACTE",
]

_RELATION_SYSTEM = (
    "Tu es un expert en analyse de textes financiers et bancaires. "
    "Ton rôle est d'identifier le type de relation entre deux entités "
    "dans une phrase donnée. Réponds UNIQUEMENT par un label de la liste fournie, "
    "en majuscules, sans ponctuation ni explication."
)

def qualify_relation_llm(entity_a: str, entity_b: str, context: str) -> str:
    """
    Interroge minimax-m2.7:cloud via Ollama pour qualifier la relation A → B.
    Retourne 'RELATED' en cas d'échec ou de réponse hors-liste.
    """
    user_msg = (
        f"Phrase : «{context}»\n\n"
        f"Entité A : {entity_a}\n"
        f"Entité B : {entity_b}\n\n"
        f"Labels disponibles : {', '.join(RELATION_LABELS)}\n\n"
        f"Quel label décrit le mieux la relation de A vers B ?"
    )
    try:
        resp  = _ollama_client.chat(
            model=LLM_MODEL,
            messages=[
                {'role': 'system', 'content': _RELATION_SYSTEM},
                {'role': 'user',   'content': user_msg},
            ],
            options={'temperature': 0, 'num_predict': 12},
        )
        label = resp['message']['content'].strip().upper()
        # Garder uniquement le premier mot (le modèle peut ajouter du texte)
        label = label.split()[0].rstrip('.,;:') if label else 'RELATED'
        return label if label in RELATION_LABELS else 'RELATED'
    except Exception as e:
        print(f'  ⚠ LLM error ({entity_a} → {entity_b}) : {e}')
        return 'RELATED'


# Construire une liste de triplets (entité_A, entité_B, phrase_idx)
# uniquement pour les phrases où ≥ 2 entités co-apparaissent
cooccurrence_triplets = []
for i, text in enumerate(CORPUS):
    ents_in_sentence = [
        canonical_map.get(name, name)
        for name, meta in raw_entity_index.items()
        if i in meta['sources']
    ]
    # Dédoublonnage dans la phrase
    ents_in_sentence = list(set(ents_in_sentence))
    for a, b in itertools.combinations(ents_in_sentence, 2):
        if a in entity_index and b in entity_index:
            cooccurrence_triplets.append((a, b, i))

print(f'\n✓ {len(cooccurrence_triplets)} paires co-occurrentes détectées')

# Ollama est local → pas de budget API, mais on limite quand même pour la latence.
# Augmenter MAX_LLM_CALLS si le modèle est rapide sur votre machine.
MAX_LLM_CALLS  = 60
typed_relations = {}  # {(a, b): label}

for a, b, idx in cooccurrence_triplets[:MAX_LLM_CALLS]:
    key = tuple(sorted([a, b]))
    if key not in typed_relations:
        label = qualify_relation_llm(a, b, CORPUS[idx])
        typed_relations[key] = label

print(f'✓ {len(typed_relations)} relations qualifiées')


# ── 6. Construction du graphe enrichi ────────────────────────────────────────
import networkx as nx

SIM_SENTENCES = 0.72
SIM_ENTITIES  = 0.80

G = nx.DiGraph()   # DiGraph pour exprimer la directionnalité des relations

# Nœuds phrases
for i, text in enumerate(CORPUS):
    G.add_node(f's_{i}',
               node_type='sentence',
               text=text,
               domain=METADATA[i]['domain'],
               criticite=METADATA[i]['criticite'],
               embedding=sent_emb[i].tolist())

# Nœuds entités canoniques + arêtes appears_in
for name, meta in entity_index.items():
    idx = entity_names.index(name)
    G.add_node(name,
               node_type=meta['type'],
               raw=meta['raw'],
               aliases=meta.get('aliases', []),
               embedding=ent_emb[idx].tolist())
    for src_i in meta['sources']:
        G.add_edge(name, f's_{src_i}', relation='appears_in')

# Arêtes relations typées (remplace/enrichit appears_in entre entités)
for (a, b), label in typed_relations.items():
    if G.has_node(a) and G.has_node(b):
        G.add_edge(a, b, relation=label)

# Arêtes similarité phrase↔phrase
sim_s = cosine_similarity(sent_emb)
for i in range(len(CORPUS)):
    for j in range(i + 1, len(CORPUS)):
        if sim_s[i][j] >= SIM_SENTENCES:
            G.add_edge(f's_{i}', f's_{j}',
                       relation='semantically_similar',
                       weight=float(sim_s[i][j]))

# Arêtes similarité entité↔entité
sim_e = cosine_similarity(ent_emb)
for i in range(len(entity_names)):
    for j in range(i + 1, len(entity_names)):
        if sim_e[i][j] >= SIM_ENTITIES:
            G.add_edge(entity_names[i], entity_names[j],
                       relation='related_concept',
                       weight=float(sim_e[i][j]))

print(f'\n✓ Graphe enrichi construit')
print(f'  Nœuds : {G.number_of_nodes()}  |  Arêtes : {G.number_of_edges()}')


# ── 7. AMÉLIORATION 3 — Recherche sémantique filtrée par criticité ───────────
"""
Nouveau paramètre `criticite_min` : on ne renvoie que les phrases dont la
criticité est ≥ au seuil demandé.
Ordre de criticité : faible < moyenne < haute < critique
"""

CRITICITE_ORDER = {'faible': 0, 'moyenne': 1, 'haute': 2, 'critique': 3}

def semantic_search(query: str, top_k: int = 5, criticite_min: str | None = None):
    """
    Recherche sémantique dans le corpus.

    Args:
        query        : question ou phrase-clé
        top_k        : nombre de résultats à retourner
        criticite_min: niveau minimum ('faible', 'moyenne', 'haute', 'critique')
                       Si None, tous les niveaux sont acceptés.
    """
    q_emb = _embed_batch(
        [query],
        instruction='Représente cette requête pour retrouver des passages bancaires pertinents.',
    )
    sims = (q_emb @ sent_emb.T)[0]

    # Masque criticité
    seuil_num = CRITICITE_ORDER.get(criticite_min, 0) if criticite_min else 0
    mask = np.array([
        CRITICITE_ORDER.get(METADATA[i]['criticite'], 0) >= seuil_num
        for i in range(len(CORPUS))
    ])

    # Appliquer le masque (score → -inf si filtré)
    filtered_sims = np.where(mask, sims, -1.0)
    top = np.argsort(filtered_sims)[::-1][:top_k]

    label = f'[criticité ≥ {criticite_min}]' if criticite_min else '[toutes criticités]'
    print(f'🔍 Requête : "{query}"  {label}\n')
    for rank, idx in enumerate(top, 1):
        if filtered_sims[idx] < 0:
            break
        m = METADATA[idx]
        crit_icon = {'faible':'🟢','moyenne':'🟡','haute':'🔴','critique':'🟣'}.get(m['criticite'],'⚪')
        print(f'  #{rank}  score={sims[idx]:.3f}  '
              f'[{m["domain"]:14s} | {crit_icon} {m["criticite"]:8s}]')
        print(f'       {CORPUS[idx]}\n')


# Exemples
semantic_search('risque de liquidité et ratio réglementaire')
semantic_search('fraude et blanchiment d\'argent', criticite_min='critique')
semantic_search('obligations réglementaires des banques européennes', criticite_min='haute')


# ── 8. AMÉLIORATION 4 — Visualisation interactive PyVis ─────────────────────
"""
Génère un fichier HTML interactif :
  - zoom, drag, clic sur les nœuds
  - tooltips avec le texte complet et les métadonnées
  - couleurs par domaine (phrases) ou par type d'entité
  - épaisseur des arêtes proportionnelle au poids de similarité
  - filtrage possible via la barre de recherche PyVis
"""

from pyvis.network import Network

DOMAIN_COLORS = {
    'produits':       '#3B82F6',
    'risque':         '#EF4444',
    'clients':        '#10B981',
    'marches':        '#F59E0B',
    'incidents':      '#8B5CF6',
    'reglementation': '#EC4899',
}
ENTITY_TYPE_COLORS = {
    'banque':                    '#1D4ED8',
    'produit financier':         '#0D9488',
    'réglementation':            '#DB2777',
    'personne':                  '#92400E',
    'montant':                   '#4B5563',
    'taux':                      '#6D28D9',
    'risque':                    '#B91C1C',
    'instrument financier':      '#065F46',
    'organisation de supervision':'#9A3412',
    'incident':                  '#7C3AED',
}
RELATION_COLORS = {
    'appears_in':          '#CBD5E1',
    'semantically_similar':'#475569',
    'related_concept':     '#F97316',
    # Relations LLM qualifiées
    'PROPOSE':    '#22C55E',
    'SUPERVISE':  '#EAB308',
    'SANCTIONNE': '#EF4444',
    'DETECTE':    '#8B5CF6',
    'EXPOSE_A':   '#F97316',
    'RELATED':    '#94A3B8',
}

net = Network(
    height='850px',
    width='100%',
    bgcolor='#0F172A',
    font_color='#E2E8F0',
    directed=True,
    notebook=False,
)
net.barnes_hut(gravity=-12000, central_gravity=0.3, spring_length=180, spring_strength=0.05)

# Ajouter les nœuds
for node, data in G.nodes(data=True):
    ntype = data.get('node_type', '')
    is_sentence = (ntype == 'sentence')

    if is_sentence:
        color   = DOMAIN_COLORS.get(data.get('domain'), '#94A3B8')
        size    = 22
        shape   = 'dot'
        domain  = data.get('domain', '?')
        crit    = data.get('criticite', '?')
        title   = (
            f"<b>[Phrase {node}]</b><br>"
            f"<span style='color:#94A3B8'>Domaine :</span> {domain}<br>"
            f"<span style='color:#94A3B8'>Criticité :</span> {crit}<br><br>"
            f"{data.get('text','')}"
        )
        label   = f"s{node[2:]}"
    else:
        color   = ENTITY_TYPE_COLORS.get(ntype, '#64748B')
        size    = 14
        shape   = 'square'
        aliases = ', '.join(data.get('aliases', []))
        title   = (
            f"<b>{node}</b><br>"
            f"<span style='color:#94A3B8'>Type :</span> {ntype}<br>"
            + (f"<span style='color:#94A3B8'>Alias :</span> {aliases}<br>" if aliases else "")
        )
        label   = node if len(node) < 25 else node[:22] + '…'

    net.add_node(
        node,
        label=label,
        title=title,
        color=color,
        size=size,
        shape=shape,
        font={'size': 11, 'face': 'Inter, Arial'},
    )

# Ajouter les arêtes
for src, dst, data in G.edges(data=True):
    rel    = data.get('relation', 'RELATED')
    weight = data.get('weight', 1.0)
    color  = RELATION_COLORS.get(rel, '#64748B')

    if rel == 'appears_in':
        width, opacity = 0.5, 0.2
    elif rel == 'semantically_similar':
        width, opacity = max(0.8, weight * 3), 0.4
    elif rel == 'related_concept':
        width, opacity = max(1.0, weight * 3), 0.6
    else:   # Relations LLM qualifiées
        width, opacity = 2.5, 0.85

    net.add_edge(
        src, dst,
        title=f"{rel}  (weight={weight:.3f})" if weight != 1.0 else rel,
        color={'color': color, 'opacity': opacity},
        width=width,
        arrows={'to': {'enabled': True, 'scaleFactor': 0.5}},
    )

# Options supplémentaires (filtre de recherche, physique)
net.set_options("""
{
  "interaction": {
    "hover": true,
    "tooltipDelay": 100,
    "navigationButtons": true,
    "keyboard": {"enabled": true}
  },
  "physics": {
    "enabled": true,
    "stabilization": {"iterations": 150}
  }
}
""")

output_html = 'graphmert_interactive.html'
net.save_graph(output_html)
print(f'\n✓ Graphe interactif sauvegardé → {output_html}')
print('  Ouvrez ce fichier dans un navigateur pour l\'explorer.')


# ── 9. Utilitaires conservés & améliorés ────────────────────────────────────

def explore_entity(name: str, max_hops: int = 2):
    """Navigation dans le graphe à partir d'une entité (recherche partielle supportée)."""
    name = name.lower()
    # Résolution via la map de désambiguïsation
    canonical = canonical_map.get(name, name)
    if canonical not in G:
        candidates = [n for n in entity_index if name in n]
        if not candidates:
            print(f'❌ Entité "{name}" introuvable. Essayez : {list(entity_index.keys())[:10]}')
            return
        canonical = candidates[0]
        print(f'→ Correspondance partielle : "{canonical}"\n')

    neighbors  = nx.single_source_shortest_path_length(G, canonical, cutoff=max_hops)
    sentences  = [(n, d) for n, d in neighbors.items() if G.nodes[n].get('node_type') == 'sentence']
    entities   = [(n, d) for n, d in neighbors.items()
                  if G.nodes[n].get('node_type') != 'sentence' and n != canonical]
    print(f'🔎 Entité : "{canonical}"  [{G.nodes[canonical].get("node_type")}]')
    meta = entity_index.get(canonical, {})
    if meta.get('aliases'):
        print(f'   Alias fusionnés : {meta["aliases"]}')
    print(f'   Degré : {G.degree(canonical)}\n')
    print(f'  Entités liées ({len(entities)}) :')
    for n, dist in sorted(entities, key=lambda x: x[1])[:8]:
        rel_data = G.get_edge_data(canonical, n) or G.get_edge_data(n, canonical) or {}
        rel = rel_data.get('relation', '?')
        print(f'    dist={dist}  [{G.nodes[n].get("node_type"):20s}]  {rel:15s}  {n}')
    print(f'\n  Phrases liées ({len(sentences)}) :')
    for n, dist in sorted(sentences, key=lambda x: x[1])[:5]:
        d = G.nodes[n]
        print(f'    dist={dist}  [{d["domain"]:12s} | {d["criticite"]:8s}]  {d["text"][:90]}...')


def show_critical_subgraph(criticite: str = 'critique'):
    """Affiche le sous-graphe des phrases à la criticité donnée."""
    nodes = [n for n, d in G.nodes(data=True) if d.get('criticite') == criticite]
    sub   = G.subgraph(nodes)
    print(f'Sous-graphe "{criticite}" : {sub.number_of_nodes()} nœuds, {sub.number_of_edges()} arêtes\n')
    for n in nodes:
        d = G.nodes[n]
        print(f'  [{d["domain"]:14s}]  {d["text"][:85]}...')


def top_entities(n: int = 15):
    """Top N entités par degré de connexion."""
    print(f'Top {n} entités par degré :\n')
    degrees = [
        (node, deg, G.nodes[node].get('node_type', '?'))
        for node, deg in G.degree()
        if G.nodes[node].get('node_type') != 'sentence'
    ]
    for node, deg, ntype in sorted(degrees, key=lambda x: -x[1])[:n]:
        bar = '█' * min(deg, 40)
        print(f'  {deg:3d} {bar:40s}  [{ntype:22s}]  {node}')


# Demos
explore_entity('bnp paribas')
explore_entity('ransomware')
show_critical_subgraph('critique')
top_entities(15)


# ── 10. Export JSON ──────────────────────────────────────────────────────────
import json

# Sérialiser sans les embeddings (trop volumineux)
def graph_to_json(G):
    data = {'nodes': [], 'edges': []}
    for n, d in G.nodes(data=True):
        node_data = {k: v for k, v in d.items() if k != 'embedding'}
        node_data['id'] = n
        data['nodes'].append(node_data)
    for u, v, d in G.edges(data=True):
        data['edges'].append({'source': u, 'target': v, **d})
    return data

with open('bank_knowledge_graph_v2.json', 'w', encoding='utf-8') as f:
    json.dump(graph_to_json(G), f, ensure_ascii=False, indent=2)

print('\n✓ Graphe exporté → bank_knowledge_graph_v2.json')

# Si exécuté dans Colab, décommenter :
# from google.colab import files
# files.download('bank_knowledge_graph_v2.json')
# files.download('graphmert_interactive.html')
