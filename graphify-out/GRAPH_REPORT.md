# Graphify candidate — code-only AST graph

- Source revision: `d4aeb42997afd38bbdef8480f6c081ae61ec9f7c`.
- Scope: 61 tracked Python source files present at HEAD. Python-only tracked scope; documents, audio, untracked files, and non-Python configuration are excluded.
- Extraction: Graphify Python AST extraction (`extract(paths, cache_root=private_dir, root=repo)`) followed by `build_from_json(..., root=repo)`. No external LLM or semantic extraction was used.
- Graph: 663 nodes and 1534 links; stored and displayed as **undirected**. The HTML renderer disables arrowheads.
- Edge caveat: this is static extraction, not proof that calls execute at runtime. It includes 38 edges marked `INFERRED`; treat these as hypotheses, not confirmed behavior. It also includes 233 `rationale_for` edges, derived from source comments/docstrings; these are explanatory text, not executable relationships.
- Clustering: no clustering was run. All nodes are assigned the same placeholder `Community 0`; this is not a discovered community.
- Viewer dependency: `graph.html` loads vis-network 9.1.6 from the unpkg CDN and therefore requires network access to render the interactive graph.
- Reproduction: at the stated commit, enumerate `git ls-tree -r --name-only HEAD`, retain existing `.py` files, then use Graphify's Python `extract` and `build_from_json` APIs with a new private cache/output directory and export JSON and HTML. The Graphify Python environment/version used for the candidate is recorded in graph metadata.
- Limitations: Python only; no semantic/doc edges, community naming, or clustering; AST extraction can omit or misrepresent dynamic behavior.
