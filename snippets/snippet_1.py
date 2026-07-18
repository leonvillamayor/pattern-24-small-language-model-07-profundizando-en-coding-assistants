if (bleu_heldout >= 0.45
    and exact_match_heldout >= 0.60
    and tco_per_1k_accepted <= budget
    and p95_inter_token_ms <= 120
    and shadow_quality_metric >= 0.85 * teacher):
    ship_slm()
else:
    rollback_to_teacher()