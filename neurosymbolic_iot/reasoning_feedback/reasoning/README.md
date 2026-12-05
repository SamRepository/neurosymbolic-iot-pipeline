# Reasoning: what runs and what is documentation

## Executed at runtime

| File | Role |
|---|---|
| `rule_executor.py` | The executed rule base: `RULES` holds the eleven rules as SPARQL `CONSTRUCT` queries, and `fire_rules` evaluates them over the rdflib knowledge graph in a fixed-point loop (at most 10 passes, until a pass adds no triple). Selected by `reasoning.rule_executor: python` in `config/base.yaml`, the setting of every reported experiment. |
| `../../../evaluation/results_repro/sparql_rules/R01_*.rq` … `R11_*.rq` | The same eleven queries exported one per file, each holding exactly the query string the executor runs. Regenerate with `PYTHONPATH=. python evaluation/run_reproducibility_dumps.py --only sparql`. |
| `symbolic_reasoner.py` → `run_reasoning` | Dispatches to the executor above. With `rule_executor: hermit` or `pellet` it takes owlready2's reasoner path instead; that path is kept for ontology validation and was not used for any reported result. |

## Documentation only (not executed in any reported experiment)

| File | Content |
|---|---|
| `symbolic_reasoner.py` → `define_swrl_rules` | SWRL rendering of the rule base as owlready2 `Imp()` rules. |
| `ruleset.swrl` | Human-readable SWRL reference. Its header predates the switch to the Python executor; with the default configuration these rules are not executed. |
| `../../kg_semantic_layer/ontology/NeuroSymbolic_IoT_SmartHome_Ontology_SWRL_Rules.ttl` | Ontology file that also embeds the SWRL rendering. |
| `activity_rules.ttl` | Empty placeholder. |

The SWRL rendering has drifted from the executed rules: the rule-by-rule differences are
listed under `comparison` in `evaluation/results_repro/rule_table.json`. Every rule-based
number in the paper comes from the executed SPARQL rules.
