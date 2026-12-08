# Executed rule base as SPARQL query files

These eleven files are the rule base that produced every rule-based number in the
paper. Each `.rq` file holds, below its `#` comment header, exactly the query string
that `neurosymbolic_iot/reasoning_feedback/reasoning/rule_executor.py` sends to rdflib
for that rule (`PREFIXES + query`, taken from the module-level `RULES` list), so it
can be run as-is against a populated knowledge graph with any SPARQL 1.1 engine.

The files are exported copies for inspection; the executor reads `RULES`, not these
files. They are regenerated with
`PYTHONPATH=. python evaluation/run_reproducibility_dumps.py --only sparql`.

How the executor applies them (`rule_executor.fire_rules`):

1. `_ensure_room_self_types` first types each room IRI used as an object of
   `nsiot:isLocatedIn` (Kitchen, Bedroom, Bathroom, LivingRoom) as an individual of
   its own class, so that rule bodies matching `?room a nsiot:Kitchen` can match.
2. All eleven `CONSTRUCT` queries are evaluated in rule order, and every constructed
   triple not yet in the graph is added.
3. Step 2 repeats until a pass adds no triple (fixed point), at most 10 passes.

The same eleven rules are applied unchanged to every dataset.

The SWRL rendering of the rule base (`symbolic_reasoner.define_swrl_rules`, the
reference file `ruleset.swrl`, and the rules embedded in
`kg_semantic_layer/ontology/NeuroSymbolic_IoT_SmartHome_Ontology_SWRL_Rules.ttl`) is
documentation only: it is not executed in any reported experiment
(`reasoning.rule_executor: python` in `config/base.yaml`) and differs from the
executed set. The rule-by-rule differences are listed under `comparison` in
`../rule_table.json`.

| File | Rule | Category |
|---|---|---|
| [R01_pir_motion_implies_person_location.rq](R01_pir_motion_implies_person_location.rq) | 1: PIR motion implies person location | sensor grounding |
| [R02_appliance_interaction_implies_person_location.rq](R02_appliance_interaction_implies_person_location.rq) | 2: Appliance interaction implies person location | sensor grounding |
| [R03_high_confidence_cook_in_kitchen_validation.rq](R03_high_confidence_cook_in_kitchen_validation.rq) | 3: High-confidence Cook in Kitchen validation | validation |
| [R04_high_confidence_eat_in_kitchen_validation.rq](R04_high_confidence_eat_in_kitchen_validation.rq) | 4: High-confidence Eat in Kitchen validation | validation |
| [R05_cook_without_kitchen_appliance_activation.rq](R05_cook_without_kitchen_appliance_activation.rq) | 5: Cook without kitchen appliance activation | AAL anomaly |
| [R06_unattended_fire_hazard_kitchen_plug_on_person_elsewhere.rq](R06_unattended_fire_hazard_kitchen_plug_on_person_elsewhere.rq) | 6: Unattended fire hazard (kitchen plug ON, person elsewhere) | AAL anomaly |
| [R07_nocturnal_kitchen_activity.rq](R07_nocturnal_kitchen_activity.rq) | 7: Nocturnal kitchen activity | AAL anomaly |
| [R08_spatial_hallucination_kitchen_activity_without_kitchen_motio.rq](R08_spatial_hallucination_kitchen_activity_without_kitchen_motio.rq) | 8: Spatial hallucination (kitchen activity without kitchen motion) | feedback trigger |
| [R09_contextual_mismatch_cook_predicted_person_not_in_kitchen.rq](R09_contextual_mismatch_cook_predicted_person_not_in_kitchen.rq) | 9: Contextual mismatch (Cook predicted, person not in Kitchen) | feedback trigger |
| [R10_low_margin_and_low_confidence_top_2_disagreement.rq](R10_low_margin_and_low_confidence_top_2_disagreement.rq) | 10: Low-margin AND low-confidence top-2 disagreement | feedback trigger |
| [R11_unsupported_claim_low_conf_no_sensor_evidence.rq](R11_unsupported_claim_low_conf_no_sensor_evidence.rq) | 11: Unsupported claim (low conf + no sensor evidence) | feedback trigger |
