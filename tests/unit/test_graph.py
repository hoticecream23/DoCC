"""Knowledge graph v0.

The whole premise is precision: only proven identities may create or merge a
node. Most of these tests assert that the graph REFUSES to draw an edge.
"""

import json

import pytest

from baseline.graph import (
    Graph,
    build_graph,
    collapse_identities,
    find_chains,
    match_roles,
    org_exposure,
    org_key,
    orphan_references,
    to_dot,
)
from baseline.graph_report import render_report


@pytest.fixture(scope="module")
def gcfg(cfg):
    return cfg.graph


def _f(name, value, start=0, validated=True):
    return {
        "field": name,
        "value": value,
        "normalized_value": value,
        "char_start": start,
        "char_end": start + len(value),
        "confidence": 1.0,
        "validated": validated,
    }


def _rec(doc_id, label="invoice", fields=(), filename=None):
    return {
        "doc_id": doc_id,
        "filename": filename or f"{doc_id}.pdf",
        "classification": {"label": label, "confidence": 0.95},
        "metadata": [dict(f) for f in fields],
        "text": {"method": "native"},
        "diagnostics": {"page_count": 1},
    }


# ---------------------------------------------------------------- identity


def test_gstin_reduces_to_the_pan_it_carries():
    assert org_key("27AAPFU0939F1ZV") == "AAPFU0939F"
    assert org_key("AAPFU0939F") == "AAPFU0939F"


def test_a_gstin_document_and_a_pan_document_are_the_same_org(gcfg):
    """The join that only works because both are verified."""
    records = [
        _rec("a", fields=[_f("gstin", "27AAPFU0939F1ZV")]),
        _rec("b", fields=[_f("pan", "AAPFU0939F")]),
    ]
    g, stats = build_graph(records, gcfg)
    assert stats["organizations"] == 1
    org = [n for n in g.nodes if n.kind == "organization"][0]
    assert org.attrs["pan"] == "AAPFU0939F"
    assert sorted(g.neighbours("doc:a", "mentions_org")) == ["org:AAPFU0939F"]
    assert sorted(g.neighbours("doc:b", "mentions_org")) == ["org:AAPFU0939F"]


def test_collapse_identities_keeps_one_entry_per_org():
    items = [_f("gstin", "27AAPFU0939F1ZV", 100), _f("pan", "AAPFU0939F", 130)]
    out = collapse_identities(items)
    assert len(out) == 1
    # keeps the earliest mention
    assert out[0]["char_start"] == 100


def test_unvalidated_identifiers_never_create_a_node(gcfg):
    """A format match that failed its checksum must not become an entity."""
    records = [_rec("a", fields=[_f("gstin", "27AAPFU0939F1ZX", validated=False)])]
    g, stats = build_graph(records, gcfg)
    assert stats["organizations"] == 0
    assert stats["unverified_ids_ignored"] == 1


def test_names_alone_never_create_an_org(gcfg):
    """Fuzzy name matching is exactly what v0 refuses to do."""
    records = [
        _rec("a", fields=[_f("vendor_name", "Acme Traders", validated=False)]),
        _rec("b", fields=[_f("vendor_name", "Acme Traders Pvt Ltd", validated=False)]),
    ]
    g, stats = build_graph(records, gcfg)
    assert stats["organizations"] == 0


# ---------------------------------------------------------------- roles


def test_role_goes_to_the_clearly_nearest_identity():
    roles = {"issued_by": [_f("vendor_name", "Acme", 0)], "billed_to": [_f("buyer_name", "Globex", 500)]}
    ids = [_f("gstin", "27AAPFU0939F1ZV", 20)]
    out = match_roles(roles, ids, limit=400, margin=60)
    assert "issued_by" in out
    assert "billed_to" not in out  # out of range, and the id is taken


def test_an_identity_cannot_hold_two_roles():
    roles = {"issued_by": [_f("vendor_name", "Acme", 0)], "billed_to": [_f("buyer_name", "Globex", 40)]}
    ids = [_f("gstin", "27AAPFU0939F1ZV", 20)]
    out = match_roles(roles, ids, limit=400, margin=0)
    assert len(out) == 1


def test_a_narrow_win_is_refused_rather_than_guessed():
    """Ship To can sit closer to the seller GSTIN than Vendor Name does."""
    roles = {"issued_by": [_f("vendor_name", "Acme", 0)], "billed_to": [_f("buyer_name", "Globex", 55)]}
    ids = [_f("gstin", "27AAPFU0939F1ZV", 30)]
    # distances 30 and 25, so neither wins by 60
    assert match_roles(roles, ids, limit=400, margin=60) == {}
    # with no margin required, the closer one takes it
    assert list(match_roles(roles, ids, limit=400, margin=0)) == ["billed_to"]


def test_role_beyond_the_distance_limit_is_dropped():
    roles = {"issued_by": [_f("vendor_name", "Acme", 0)]}
    ids = [_f("gstin", "27AAPFU0939F1ZV", 5000)]
    assert match_roles(roles, ids, limit=400, margin=0) == {}


# ---------------------------------------------------------------- accounts


def test_account_needs_a_verified_ifsc_to_become_an_entity(gcfg):
    """The same number at two banks is two accounts, so an unqualified
    number cannot safely be a node."""
    with_ifsc = [_rec("a", fields=[_f("account_number", "502010123456789"), _f("ifsc", "HDFC0001234")])]
    without = [_rec("b", fields=[_f("account_number", "502010123456789")])]
    assert build_graph(with_ifsc, gcfg)[1]["accounts"] == 1
    assert build_graph(without, gcfg)[1]["accounts"] == 0


def test_same_number_at_different_banks_stays_two_accounts(gcfg):
    records = [
        _rec("a", fields=[_f("account_number", "502010123456789"), _f("ifsc", "HDFC0001234")]),
        _rec("b", fields=[_f("account_number", "502010123456789"), _f("ifsc", "UTIB0000123")]),
    ]
    assert build_graph(records, gcfg)[1]["accounts"] == 2


# ---------------------------------------------------------------- references


def test_a_receipt_links_to_the_invoice_it_quotes(gcfg):
    records = [
        _rec("inv", "invoice", [_f("invoice_number", "INV-1")]),
        _rec("rcp", "receipt", [_f("invoice_number", "INV-1")]),
    ]
    g, _ = build_graph(records, gcfg)
    chains = find_chains(g, gcfg)
    assert len(chains) == 1
    assert chains[0]["from_class"] == "receipt"
    assert chains[0]["to_class"] == "invoice"


def test_an_owner_does_not_reference_itself(gcfg):
    records = [_rec("inv", "invoice", [_f("invoice_number", "INV-1")])]
    g, _ = build_graph(records, gcfg)
    assert find_chains(g, gcfg) == []


def test_orphan_reference_is_reported(gcfg):
    records = [_rec("rcp", "receipt", [_f("invoice_number", "INV-MISSING")])]
    g, _ = build_graph(records, gcfg)
    orphans = orphan_references(g, records, gcfg)
    assert len(orphans) == 1
    assert orphans[0]["key"] == "INV-MISSING"


# ---------------------------------------------------------------- duplicates


def test_duplicates_are_found_within_a_class(gcfg):
    records = [
        _rec("a", "invoice", [_f("invoice_number", "INV-1"), _f("total_amount", "100.00")]),
        _rec("b", "invoice", [_f("invoice_number", "INV-1"), _f("total_amount", "100.00")]),
    ]
    _, stats = build_graph(records, gcfg)
    assert len(stats["duplicate_groups"]) == 1
    assert stats["duplicate_groups"][0]["documents"] == ["doc:a", "doc:b"]


def test_a_receipt_quoting_an_invoice_is_not_its_duplicate(gcfg):
    """This was a real wrong edge before duplicates were scoped by class."""
    records = [
        _rec("inv", "invoice", [_f("invoice_number", "INV-1"), _f("total_amount", "100.00")]),
        _rec("rcp", "receipt", [_f("invoice_number", "INV-1"), _f("total_amount", "100.00")]),
    ]
    _, stats = build_graph(records, gcfg)
    assert stats["duplicate_groups"] == []


def test_different_totals_are_not_duplicates(gcfg):
    records = [
        _rec("a", "invoice", [_f("invoice_number", "INV-1"), _f("total_amount", "100.00")]),
        _rec("b", "invoice", [_f("invoice_number", "INV-1"), _f("total_amount", "999.00")]),
    ]
    assert build_graph(records, gcfg)[1]["duplicate_groups"] == []


# ---------------------------------------------------------------- output


def test_graph_is_deterministic(gcfg):
    records = [
        _rec("a", fields=[_f("gstin", "27AAPFU0939F1ZV")]),
        _rec("b", fields=[_f("pan", "AAPFU0939F")]),
    ]
    one, _ = build_graph(records, gcfg)
    two, _ = build_graph(list(reversed(records)), gcfg)
    assert json.dumps(one.to_dict(), sort_keys=True) == json.dumps(two.to_dict(), sort_keys=True)


def test_dot_output_covers_every_node_and_edge(gcfg):
    records = [_rec("a", fields=[_f("gstin", "27AAPFU0939F1ZV")])]
    g, _ = build_graph(records, gcfg)
    dot = to_dot(g)
    assert dot.startswith("digraph kg {") and dot.rstrip().endswith("}")
    for n in g.nodes:
        assert n.id in dot


def test_dot_escapes_quotes_and_backslashes_in_labels():
    g = Graph()
    g.add_node("doc:q", "document", filename='bad"name\\x.pdf', label="invoice")
    g.add_node("org:Z", "organization", names=['Acme "Best" Ltd'], pan="Z")
    dot = to_dot(g)
    assert 'label="bad\\"name\\\\x.pdf\\ninvoice"' in dot
    assert 'label="Acme \\"Best\\" Ltd"' in dot


def test_queries_follow_edge_names_renamed_in_the_config(gcfg):
    renamed = {**gcfg, "references": {**gcfg["references"], "edge": "cites"}, "roles": {"sold_by": "vendor_name"}}
    records = [
        _rec("inv", "invoice", [_f("invoice_number", "INV-1")]),
        _rec("rcp", "receipt", [_f("invoice_number", "INV-1")]),
    ]
    g, _ = build_graph(records, renamed)
    assert len(find_chains(g, renamed)) == 1
    # A role edge alone, so only the configured role name can count it.
    g.add_node("org:P", "organization", pan="P")
    g.add_edge("doc:inv", "org:P", "sold_by")
    assert [e["documents"] for e in org_exposure(g, renamed)] == [1]


def test_exposure_reads_the_edges_once_and_keeps_its_order(gcfg, monkeypatch):
    records = [_rec(f"d{i}", fields=[_f("pan", f"AAAPZ{i % 7:04d}C")]) for i in range(40)]
    g, _ = build_graph(records, gcfg)
    # The old per-organisation scan, kept as the reference for order.
    doc_edges = {"mentions_org", *gcfg["roles"]}
    orgs = [n for n in g.nodes if n.kind == "organization"]
    docs = {n.id: sorted({e.src for e in g.edges if e.dst == n.id and e.type in doc_edges}) for n in orgs}
    expected = sorted(((o, [f"{d[4:]}.pdf" for d in ds]) for o, ds in docs.items()), key=lambda t: (-len(t[1]), t[0]))

    reads = []
    sorted_edges = Graph.edges.fget
    monkeypatch.setattr(Graph, "edges", property(lambda self: reads.append(1) or sorted_edges(self)))
    got = org_exposure(g, gcfg)
    assert [(e["org"], e["files"]) for e in got] == expected
    # Each read re-sorts every edge, so reading once per organisation was O(orgs x E log E).
    assert len(reads) == 1


def test_graph_node_merging_unions_lists():
    g = Graph()
    g.add_node("x", "organization", gstins=["A"], pan="P")
    g.add_node("x", "organization", gstins=["B"], pan="P")
    assert g.nodes[0].attrs["gstins"] == ["A", "B"]


def test_exposure_counts_documents_per_org(gcfg):
    records = [
        _rec("a", fields=[_f("gstin", "27AAPFU0939F1ZV")]),
        _rec("b", fields=[_f("pan", "AAPFU0939F")]),
        _rec("c", fields=[_f("pan", "AAAPZ1234C")]),
    ]
    g, _ = build_graph(records, gcfg)
    exposure = org_exposure(g, gcfg)
    assert exposure[0]["pan"] == "AAPFU0939F"
    assert exposure[0]["documents"] == 2


def test_empty_input_produces_an_empty_graph(gcfg):
    g, stats = build_graph([], gcfg)
    assert stats["documents"] == 0 and stats["edges"] == 0
    assert g.to_dict() == {"nodes": [], "edges": []}


def test_report_names_the_source_and_lists_each_organisation(gcfg):
    records = [_rec("a", fields=[_f("gstin", "27AAPFU0939F1ZV")]), _rec("b", fields=[_f("pan", "AAPFU0939F")])]
    g, stats = build_graph(records, gcfg)
    chains, exposure = find_chains(g, gcfg), org_exposure(g, gcfg)
    report = render_report(stats, chains, exposure, orphan_references(g, records, gcfg), "run.jsonl")
    assert "Source: `run.jsonl`" in report
    assert "AAPFU0939F" in report


def test_report_on_an_empty_graph_says_nothing_was_found(gcfg):
    g, stats = build_graph([], gcfg)
    report = render_report(stats, [], [], [], "empty.jsonl")
    assert "None. Every cited reference resolves." in report
