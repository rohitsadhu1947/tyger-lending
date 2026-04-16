"""Multi-company retriever with product/company detection and metadata filtering."""

from __future__ import annotations

import re
import chromadb
from app.config import CHROMADB_PATH, COLLECTION_NAME, RETRIEVAL_TOP_K, COMPARISON_TOP_K
from app.ingestion.embedder import embed_query


# ── Company detection ──────────────────────────────────────────────────────────
COMPANY_PATTERNS = {
    "axis_maxlife": [
        r"(?i)\baxis\b", r"(?i)\bmax\s*life\b", r"(?i)\bmaxlife\b",
    ],
    "icici_prudential": [
        r"(?i)\bicici\b", r"(?i)\bicici\s*pru\b", r"(?i)\bprudential\b",
    ],
    "tata_aia": [
        r"(?i)\btata\b(?!\s*steel|\s*motors)", r"(?i)\btata\s*aia\b",
    ],
    "hdfc_life": [
        r"(?i)\bhdfc\b(?!\s*bank|\s*ergo)", r"(?i)\bhdfc\s*life\b",
    ],
}

# ── Product name patterns for detection ────────────────────────────────────────
PRODUCT_PATTERNS = {
    # Axis Max Life
    "STPP": [r"(?i)smart\s*term\s*plan\s*plus", r"(?i)\bstpp\b"],
    "STEP": [r"(?i)smart\s*total\s*elite", r"(?i)\bstep\b(?!\s*(by|to|in))"],
    "SSPP": [r"(?i)smart\s*secure\s*plus", r"(?i)\bsspp\b"],
    "SFRD": [r"(?i)smart\s*fixed.?return", r"(?i)\bsfrd\b"],
    "FWAP": [r"(?i)flexi\s*wealth\s*advantage", r"(?i)\bfwap\b"],
    "PWP": [r"(?i)platinum\s*wealth", r"(?i)\bpwp\b"],
    "FTS": [r"(?i)fast\s*track\s*super", r"(?i)\bfts\b"],
    "SWAG": [r"(?i)smart\s*wealth\s*advantage\s*guarantee", r"(?i)\bswag\b"],
    # ICICI Prudential
    "ICICI_ISPP": [r"(?i)iprotect\s*smart\s*plus"],
    "ICICI_ISROP": [r"(?i)iprotect\s*smart\s*rop", r"(?i)iprotect.*return\s*of\s*premium"],
    "ICICI_IC": [r"(?i)iprotect\s*care"],
    "ICICI_SP": [r"(?i)\bsip\s*plus\b"],
    "ICICI_PNG": [r"(?i)protect\s*n\s*gain"],
    "ICICI_GWM": [r"(?i)global\s*wealth\s*multiplier"],
    "ICICI_SNG": [r"(?i)save\s*n\s*grow"],
    "ICICI_GS": [r"(?i)gift\s*select"],
    "ICICI_GPPF": [r"(?i)gpp\s*flexi"],
    "ICICI_GIFT": [r"(?i)guaranteed\s*income\s*for\s*tomorrow"],
    "ICICI_SA": [r"(?i)signature\s*assure"],
    "ICICI_SPEN": [r"(?i)(?:icici|pru).*saral\s*pension"],
    "ICICI_SIGPEN": [r"(?i)signature\s*pension"],
    # Tata AIA
    "TATA_PRLPP": [r"(?i)param\s*raksha", r"(?i)life\s*pro\s*plus"],
    "TATA_FP": [r"(?i)fortune\s*pro\b"],
    "TATA_SFIP": [r"(?i)shubh\s*flexi\s*income"],
    "TATA_MRS": [r"(?i)maha\s*raksha\s*supreme", r"(?i)mrs\s*select"],
    "TATA_FGP": [r"(?i)fortune\s*guarantee\s*plus"],
    "TATA_FGPEN": [r"(?i)fortune\s*guarantee\s*pension"],
    "TATA_SPS": [r"(?i)smart\s*pension\s*secure"],
    "TATA_PSIP": [r"(?i)premier\s*sip"],
    "TATA_SRP": [r"(?i)sampoorna\s*raksha\s*promise"],
    # HDFC Life
    "HDFC_C2PSP": [r"(?i)click\s*2\s*protect\s*supreme", r"(?i)c2p\s*supreme"],
    "HDFC_C2I": [r"(?i)click\s*2\s*invest\b(?!\s*-|\s*classic)"],
    "HDFC_C2ICW": [r"(?i)click\s*2\s*invest.*classic\s*waiver"],
    "HDFC_SPP": [r"(?i)(?:hdfc.*)?smart\s*protect\s*plus"],
    "HDFC_SNP": [r"(?i)sampoorna\s*nivesh"],
    "HDFC_SPLTI": [r"(?i)sanchay\s*plus.*long\s*term"],
    "HDFC_SPEN": [r"(?i)(?:hdfc.*)?smart\s*pension"],
}

CATEGORY_PATTERNS = {
    "term": [r"(?i)term\s*(insurance|plan|cover|protection)", r"(?i)life\s*cover",
             r"(?i)death\s*benefit\s*plan"],
    "investment": [r"(?i)invest(ment)?\s*(plan)?", r"(?i)\bulip\b", r"(?i)wealth\s*plan",
                   r"(?i)guaranteed?\s*return", r"(?i)savings?\s*plan",
                   r"(?i)guaranteed?\s*income"],
    "pension": [r"(?i)pension", r"(?i)retirement\s*(plan|income)"],
}

# Triggers that indicate comparison or competitive intelligence queries
COMPARISON_TRIGGERS = re.compile(
    r"(?i)(compar|difference|vs\.?|versus|which.*better|between|"
    r"position|pitch|advantage|competitor|objection|"
    r"how\s*(to|do\s*i)\s*(sell|pitch|position|explain)|"
    r"why\s*(should|is)\s*\w+\s*better|edge\s*over|"
    r"what.*(unique|special|different|stand\s*out))"
)


def detect_products(query: str) -> dict:
    """Detect companies, product codes, and categories mentioned in the query."""
    products = []
    for code, patterns in PRODUCT_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, query):
                products.append(code)
                break

    categories = []
    for cat, patterns in CATEGORY_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, query):
                categories.append(cat)
                break

    companies = []
    for company_key, patterns in COMPANY_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, query):
                companies.append(company_key)
                break

    is_comparison = bool(COMPARISON_TRIGGERS.search(query))

    return {
        "products": products,
        "categories": categories,
        "companies": companies,
        "is_comparison": is_comparison,
    }


def get_collection():
    """Get the ChromaDB collection."""
    client = chromadb.PersistentClient(path=CHROMADB_PATH)
    return client.get_collection(name=COLLECTION_NAME)


def retrieve(query: str, top_k: int = RETRIEVAL_TOP_K) -> dict:
    """Retrieve relevant chunks using METADATA-FIRST approach.

    Strategy: detect product/company/category from the query using regex,
    then pull chunks by metadata filters — NOT by semantic similarity.
    Semantic search is ONLY used as a fallback for truly vague queries
    or as a ranking tie-breaker within a known product set.

    Why: Insurance data is structured (tables, charges, eligibility grids).
    Semantic embeddings match narrative text well but miss tabular data.
    With ~37 chunks per product, metadata filtering is more reliable.
    """
    collection = get_collection()
    detection = detect_products(query)

    # Only compute embedding when actually needed (saves ~50ms)
    _embedding_cache = {}

    def _get_embedding():
        if "emb" not in _embedding_cache:
            _embedding_cache["emb"] = embed_query(query)
        return _embedding_cache["emb"]

    # ── 1. Single specific product → metadata filter + section-smart selection ──
    if len(detection["products"]) == 1 and not detection["is_comparison"]:
        return _retrieve_all_product_chunks(
            detection["products"][0], collection, detection, query=query
        )

    # ── 2. Product-vs-product comparison → ALL chunks per product ──
    if len(detection["products"]) >= 2:
        return _retrieve_multi_product_all(
            detection["products"], collection, detection
        )

    # ── 3. Cross-company comparison → section-diverse per company ──
    if detection["is_comparison"] and len(detection["companies"]) >= 2:
        return _retrieve_cross_company_comparison(
            _get_embedding(), detection, collection, top_k
        )

    # ── 4. Category comparison across companies ──
    if detection["is_comparison"] and detection["categories"] and not detection["companies"]:
        return _retrieve_category_comparison(
            _get_embedding(), detection["categories"][0], collection, top_k, detection
        )

    # ── 5. Single company + category → all chunks for that slice ──
    if len(detection["companies"]) == 1 and detection["categories"]:
        where_conditions = [{"company": detection["companies"][0]}]
        if len(detection["categories"]) == 1:
            where_conditions.append({"product_category": detection["categories"][0]})
        where_filter = {"$and": where_conditions} if len(where_conditions) > 1 else where_conditions[0]
        return _retrieve_metadata_filtered(
            where_filter, collection, top_k, detection, _get_embedding()
        )

    # ── 6. Single company, general query ──
    if len(detection["companies"]) == 1 and not detection["categories"]:
        return _retrieve_metadata_filtered(
            {"company": detection["companies"][0]},
            collection, top_k, detection, _get_embedding()
        )

    # ── 7. Category only (no company) → balanced per-company ──
    if detection["categories"] and not detection["companies"]:
        return _retrieve_category_balanced(
            _get_embedding(), detection["categories"][0], collection, top_k, detection
        )

    # ── 8. Fallback: pure semantic search (truly vague queries) ──
    return _standard_retrieve(_get_embedding(), None, collection, top_k, detection)


# ── Section budget for smart chunk selection ──
_MAX_CONTEXT_CHUNKS = 25  # Enough for complete data, low enough to save tokens

# Keywords that map to priority sections
_SECTION_KEYWORDS = {
    "Eligibility": [r"eligib", r"entry\s*age", r"maturity", r"policy\s*term",
                     r"sum\s*assured", r"premium\s*pay", r"who\s*can"],
    "Charges": [r"charge", r"fee", r"cost", r"allocation", r"fund\s*management",
                r"mortality", r"admin", r"deduct"],
    "Benefits": [r"benefit", r"feature", r"cover", r"rider", r"payout",
                 r"death", r"survival", r"maturity\s*benefit", r"bonus"],
    "Overview": [r"overview", r"what\s*is", r"about", r"key\s*feature",
                 r"highlight", r"summary"],
    "Riders": [r"rider", r"add.?on", r"additional", r"waiver"],
}


def _detect_priority_sections(query: str) -> list[str]:
    """Detect which sections the query is about based on keywords."""
    query_lower = query.lower()
    priorities = []
    for section, keywords in _SECTION_KEYWORDS.items():
        for kw in keywords:
            if re.search(kw, query_lower):
                priorities.append(section)
                break
    return priorities


def _retrieve_all_product_chunks(
    product_code: str,
    collection,
    detection: dict,
    query: str = "",
) -> dict:
    """Metadata-first retrieval: filter by product, then select by section.

    Strategy:
    1. Get ALL chunks for the product (metadata filter, no semantic search)
    2. Detect which sections the query cares about (keyword matching)
    3. Include ALL chunks from priority sections (never miss a table)
    4. Fill remaining budget with chunks from other sections (context)

    This avoids both extremes:
    - NOT "send all 50+ chunks" (token waste)
    - NOT "top 5 semantic" (misses tables)
    """
    results = collection.get(
        where={"product_code": product_code},
        limit=100,  # Get everything for this product
        include=["documents", "metadatas"],
    )

    if not results["documents"]:
        return {"chunks": [], "distances": [], "detection": detection}

    # Group chunks by section
    by_section: dict[str, list[dict]] = {}
    for i, doc in enumerate(results["documents"]):
        meta = results["metadatas"][i]
        section = meta.get("section", "Other")
        by_section.setdefault(section, []).append({
            "text": doc,
            "metadata": meta,
        })

    # Detect priority sections from query
    priorities = _detect_priority_sections(query)
    available_sections = set(by_section.keys())

    # If no priorities detected, or broad query → include all main sections
    if not priorities or len(priorities) >= 3:
        priorities = ["Overview", "Eligibility", "Benefits", "Charges", "Riders"]

    # Filter to sections that actually exist for this product
    existing_priorities = [s for s in priorities if s in available_sections]

    # If none of the priority sections exist (e.g., "Charges" not a section
    # but charges data is inside "Benefits"), include all sections proportionally
    if not existing_priorities:
        existing_priorities = sorted(available_sections)

    # Build chunk list with budget-aware allocation
    selected = []
    used_sections = set()

    # Calculate budget per priority section (distribute evenly, min 2 each)
    total_available = sum(len(by_section[s]) for s in existing_priorities if s in by_section)
    priority_budget = min(_MAX_CONTEXT_CHUNKS, total_available)

    # Phase 1: Priority sections get proportional share of budget
    for section in existing_priorities:
        if section not in by_section:
            continue
        sec_chunks = by_section[section]
        # Proportional allocation: (section size / total) * budget, min 2
        share = max(int(len(sec_chunks) / max(total_available, 1) * priority_budget), 2)
        selected.extend(sec_chunks[:share])
        used_sections.add(section)

    # Phase 2: Fill remaining budget with other sections
    remaining = _MAX_CONTEXT_CHUNKS - len(selected)
    if remaining > 0:
        other_sections = [s for s in by_section if s not in used_sections]
        per_section = max(remaining // max(len(other_sections), 1), 2)
        for section in other_sections:
            selected.extend(by_section[section][:per_section])

    # Trim to budget
    selected = selected[:_MAX_CONTEXT_CHUNKS]

    return {"chunks": selected, "distances": [], "detection": detection}


def _retrieve_multi_product_all(
    product_codes: list[str],
    collection,
    detection: dict,
) -> dict:
    """Pull ALL chunks for 2+ specific products (product-vs-product comparison).

    Each product gets all its chunks so comparisons are fully informed.
    """
    per_product = _MAX_PRODUCT_CHUNKS // max(len(product_codes), 1)
    chunks = []
    for code in product_codes:
        results = collection.get(
            where={"product_code": code},
            limit=per_product,
            include=["documents", "metadatas"],
        )
        for i, doc in enumerate(results["documents"]):
            chunks.append({
                "text": doc,
                "metadata": results["metadatas"][i],
            })
    return {"chunks": chunks, "distances": [], "detection": detection}


def _retrieve_metadata_filtered(
    where_filter: dict,
    collection,
    top_k: int,
    detection: dict,
    query_embedding: list[float],
) -> dict:
    """Metadata-filtered retrieval with semantic ranking within the filter.

    Used when we know the company/category but not the specific product.
    Metadata filter narrows the pool, semantic search ranks within it.
    """
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where_filter,
    )

    chunks = []
    distances = results["distances"][0] if results["distances"] else []

    for i, doc in enumerate(results["documents"][0]):
        chunks.append({
            "text": doc,
            "metadata": results["metadatas"][0][i],
        })

    return {"chunks": chunks, "distances": distances, "detection": detection}


def _standard_retrieve(
    query_embedding: list[float],
    where_filter: dict | None,
    collection,
    top_k: int,
    detection: dict,
) -> dict:
    """Standard retrieval with optional metadata filter."""
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where_filter,
    )

    chunks = []
    distances = results["distances"][0] if results["distances"] else []

    for i, doc in enumerate(results["documents"][0]):
        chunks.append({
            "text": doc,
            "metadata": results["metadatas"][0][i],
        })

    return {
        "chunks": chunks,
        "distances": distances,
        "detection": detection,
    }


# Key sections that a detailed single-product answer should cover
_IMPORTANT_SECTIONS = {"Eligibility", "Charges", "Benefits", "Overview"}


def _retrieve_single_product_detailed(
    query_embedding: list[float],
    where_filter: dict | None,
    collection,
    top_k: int,
    detection: dict,
) -> dict:
    """Retrieve chunks for a single product with section diversity.

    Problem: A broad query like "features and eligibility of STPP" pulls mostly
    Overview chunks via semantic search, missing the Eligibility/Charges tables.

    Fix: Fetch extra candidates, then ensure at least 2 chunks from each key
    section (Eligibility, Charges, Benefits) are included alongside the
    top semantic matches.
    """
    # Fetch more candidates than needed
    candidate_k = min(top_k * 3, 36)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=candidate_k,
        where=where_filter,
    )

    if not results["documents"][0]:
        return {"chunks": [], "distances": [], "detection": detection}

    # Build candidate pool
    candidates = []
    for i, doc in enumerate(results["documents"][0]):
        candidates.append({
            "text": doc,
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i],
            "index": i,
        })

    # Group by section
    by_section: dict[str, list] = {}
    for c in candidates:
        sec = c["metadata"].get("section", "Other")
        by_section.setdefault(sec, []).append(c)

    # Start with top semantic matches
    selected_ids: set[int] = set()
    selected: list[dict] = []
    for c in candidates[:top_k]:
        selected_ids.add(c["index"])
        selected.append(c)

    # Ensure at least 2 chunks from each important section
    for sec_name in _IMPORTANT_SECTIONS:
        sec_chunks = by_section.get(sec_name, [])
        already_in = sum(1 for c in selected if c["metadata"].get("section") == sec_name)
        needed = max(0, 2 - already_in)
        for c in sec_chunks:
            if needed <= 0:
                break
            if c["index"] not in selected_ids:
                selected_ids.add(c["index"])
                selected.append(c)
                needed -= 1

    # Trim back to top_k, keeping best semantic scores
    selected.sort(key=lambda c: c["distance"])
    selected = selected[:top_k]

    chunks = [{"text": c["text"], "metadata": c["metadata"]} for c in selected]
    distances = [c["distance"] for c in selected]

    return {"chunks": chunks, "distances": distances, "detection": detection}


# All companies for balanced retrieval
_ALL_COMPANIES = ["axis_maxlife", "icici_prudential", "tata_aia", "hdfc_life"]


def _retrieve_category_balanced(
    query_embedding: list[float],
    category: str,
    collection,
    top_k: int,
    detection: dict,
) -> dict:
    """Retrieve category chunks with balanced per-company representation.

    Problem: A generic query like "what investment plans are available" returns
    10 ICICI + 2 HDFC + 0 Axis + 0 Tata because ICICI chunks happen to match
    the query semantically better. Axis agents see "Not specified" for their
    OWN products.

    Fix: Query each company separately, take top N per company, merge.
    Axis Max Life gets priority (more chunks) since this is their tool.
    """
    per_company = max(top_k // len(_ALL_COMPANIES), 3)
    # Axis gets extra chunks (it's their tool — they should always see their products)
    axis_extra = 2

    all_chunks = []
    all_distances = []

    for company in _ALL_COMPANIES:
        n = per_company + axis_extra if company == "axis_maxlife" else per_company
        where_filter = {"$and": [
            {"company": company},
            {"product_category": category},
        ]}
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=n,
            where=where_filter,
        )
        if not results["documents"][0]:
            continue

        for i, doc in enumerate(results["documents"][0]):
            all_chunks.append({
                "text": doc,
                "metadata": results["metadatas"][0][i],
            })
            all_distances.append(results["distances"][0][i])

    # Sort by distance but keep structure — Axis already guaranteed representation
    paired = list(zip(all_chunks, all_distances))
    paired.sort(key=lambda x: x[1])

    # Trim to top_k
    paired = paired[:top_k]
    chunks = [p[0] for p in paired]
    distances = [p[1] for p in paired]

    return {"chunks": chunks, "distances": distances, "detection": detection}


# Targeted sub-queries for comparison retrieval — these fetch data that
# general comparison queries miss (e.g., charges tables, eligibility tables).
_COMPARISON_SUB_QUERIES = [
    "premium allocation charges fund management charges policy administration charges",
    "eligibility minimum premium entry age sum assured policy term",
    "fund options fund switching investment choices",
]

# Cache for sub-query embeddings (computed once, reused across companies)
_sub_query_embeddings_cache: list[list[float]] | None = None


def _get_sub_query_embeddings() -> list[list[float]]:
    """Get or compute cached embeddings for comparison sub-queries."""
    global _sub_query_embeddings_cache
    if _sub_query_embeddings_cache is None:
        _sub_query_embeddings_cache = [
            embed_query(q) for q in _COMPARISON_SUB_QUERIES
        ]
    return _sub_query_embeddings_cache


def _section_diverse_retrieve(
    query_embedding: list[float],
    where_filter: dict,
    collection,
    per_entity: int,
) -> tuple[list[dict], list[float]]:
    """Retrieve chunks with section diversity using multi-query fusion.

    Broad comparison queries (like "compare ULIP plans") are semantically
    distant from specific data tables (charges, eligibility criteria). To solve
    this, we run MULTIPLE queries:
    1. The user's original query (for general relevance)
    2. Targeted sub-queries for charges, eligibility, and fund data

    Results are de-duplicated and the best chunks per section are selected
    to ensure the LLM has data across all comparison dimensions.
    """
    # Phase 0: Build a candidate pool from multiple query angles
    candidates = {}  # keyed by chunk_id to de-duplicate

    # Primary query
    primary_count = min(per_entity * 2, 15)
    primary_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=primary_count,
        where=where_filter,
    )

    if primary_results["documents"][0]:
        for i, doc in enumerate(primary_results["documents"][0]):
            chunk_id = primary_results["ids"][0][i]
            if chunk_id not in candidates:
                candidates[chunk_id] = {
                    "text": doc,
                    "metadata": primary_results["metadatas"][0][i],
                    "distance": primary_results["distances"][0][i],
                    "section": primary_results["metadatas"][0][i].get("section", ""),
                }

    # Sub-queries for specific data dimensions (embeddings are cached)
    sub_embeddings = _get_sub_query_embeddings()
    for sub_embedding in sub_embeddings:
        sub_results = collection.query(
            query_embeddings=[sub_embedding],
            n_results=5,
            where=where_filter,
        )
        if sub_results["documents"][0]:
            for i, doc in enumerate(sub_results["documents"][0]):
                chunk_id = sub_results["ids"][0][i]
                if chunk_id not in candidates:
                    candidates[chunk_id] = {
                        "text": doc,
                        "metadata": sub_results["metadatas"][0][i],
                        "distance": sub_results["distances"][0][i],
                        "section": sub_results["metadatas"][0][i].get("section", ""),
                    }

    if not candidates:
        return [], []

    # Convert to list, sorted by distance (primary query distance)
    candidate_list = list(candidates.values())

    # Keywords that indicate actual charge/feature data vs narrative text
    _CHARGE_KEYWORDS = [
        "premium allocation", "fund management", "policy admin",
        "administration charge", "mortality charge", "surrender charge",
        "per annum", "p.a.",
    ]

    _ELIGIBILITY_KEYWORDS = [
        "minimum", "maximum", "entry age", "maturity age",
        "premium payment term", "policy term", "sum assured",
    ]

    def _data_score(text: str, keywords: list[str]) -> int:
        text_lower = text.lower()
        return sum(1 for kw in keywords if kw in text_lower)

    # Priority sections — Charges and Eligibility get 2 slots each
    priority_picks = [
        ("Charges", 2),
        ("Eligibility", 2),
        ("Overview", 1),
        ("Benefits", 1),
        ("Funds", 1),
    ]

    selected = []
    used_texts = set()  # avoid duplicate content

    # Phase 1: Pick chunks from each priority section
    for target_section, count in priority_picks:
        section_cands = [
            c for c in candidate_list
            if c["section"] == target_section and id(c) not in {id(s) for s in selected}
        ]

        if not section_cands:
            continue

        # For Charges and Eligibility, sort by data keyword density (more keywords = better)
        if target_section == "Charges":
            section_cands.sort(key=lambda x: -_data_score(x["text"], _CHARGE_KEYWORDS))
        elif target_section == "Eligibility":
            section_cands.sort(key=lambda x: -_data_score(x["text"], _ELIGIBILITY_KEYWORDS))
        else:
            section_cands.sort(key=lambda x: x["distance"])

        picked = 0
        for c in section_cands:
            # Simple dedup: skip if first 100 chars match an already selected chunk
            text_key = c["text"][:100]
            if text_key in used_texts:
                continue
            selected.append(c)
            used_texts.add(text_key)
            picked += 1
            if picked >= count:
                break

    # Phase 2: Fill remaining slots with best-distance candidates
    remaining = per_entity - len(selected)
    if remaining > 0:
        leftover = [c for c in candidate_list if c not in selected]
        leftover.sort(key=lambda x: x["distance"])
        for c in leftover:
            text_key = c["text"][:100]
            if text_key in used_texts:
                continue
            selected.append(c)
            used_texts.add(text_key)
            if len(selected) >= per_entity:
                break

    chunks = [{"text": s["text"], "metadata": s["metadata"]} for s in selected]
    distances = [s["distance"] for s in selected]
    return chunks, distances


def _retrieve_product_comparison(
    query_embedding: list[float],
    product_codes: list[str],
    collection,
    top_k: int,
    detection: dict,
) -> dict:
    """Retrieve balanced, section-diverse results for specific product comparison."""
    comparison_k = max(COMPARISON_TOP_K, top_k)
    per_product = max(comparison_k // len(product_codes), 6)
    all_chunks = []
    all_distances = []

    for code in product_codes:
        chunks, distances = _section_diverse_retrieve(
            query_embedding,
            {"product_code": code},
            collection,
            per_product,
        )
        all_chunks.extend(chunks)
        all_distances.extend(distances)

    return {
        "chunks": all_chunks,
        "distances": all_distances,
        "detection": detection,
    }


def _retrieve_cross_company_comparison(
    query_embedding: list[float],
    detection: dict,
    collection,
    top_k: int,
) -> dict:
    """Retrieve balanced, section-diverse chunks across multiple companies."""
    companies = detection["companies"]
    comparison_k = max(COMPARISON_TOP_K, top_k)
    per_company = max(comparison_k // len(companies), 7)
    all_chunks = []
    all_distances = []

    for company_key in companies:
        where_filter = {"company": company_key}
        if detection["categories"]:
            where_filter = {
                "$and": [
                    {"company": company_key},
                    {"product_category": detection["categories"][0]},
                ]
            }

        chunks, distances = _section_diverse_retrieve(
            query_embedding, where_filter, collection, per_company
        )
        all_chunks.extend(chunks)
        all_distances.extend(distances)

    detection_copy = {**detection, "is_comparison": True}
    return {
        "chunks": all_chunks,
        "distances": all_distances,
        "detection": detection_copy,
    }


def _retrieve_category_comparison(
    query_embedding: list[float],
    category: str,
    collection,
    top_k: int,
    detection: dict,
) -> dict:
    """Retrieve balanced, section-diverse results for a category across ALL known companies."""
    known_companies = ["axis_maxlife", "icici_prudential", "tata_aia", "hdfc_life"]
    comparison_k = max(COMPARISON_TOP_K, top_k)
    per_company = max(comparison_k // len(known_companies), 7)
    all_chunks = []
    all_distances = []

    for company_key in known_companies:
        chunks, distances = _section_diverse_retrieve(
            query_embedding,
            {
                "$and": [
                    {"company": company_key},
                    {"product_category": category},
                ]
            },
            collection,
            per_company,
        )
        all_chunks.extend(chunks)
        all_distances.extend(distances)

    detection_copy = {**detection, "is_comparison": True}
    return {
        "chunks": all_chunks,
        "distances": all_distances,
        "detection": detection_copy,
    }
