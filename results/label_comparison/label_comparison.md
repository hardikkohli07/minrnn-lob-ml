# Shipped (paper) labels vs strict forward labels — same split, models and recipe

Train days 1–6, validation day 7, test days 8–10; windows inside exact stock-day segments; horizon 10;
offsets fitted on validation, applied unchanged to test. Weighted-F1 is the paper's convention.

| Labels | Model | Val acc | Val macro-F1 | **Test acc** | **Test macro-F1** | Test weighted-F1 | **Test MCC** | Test argmax acc / macro-F1 |
|---|---|---|---|---|---|---|---|---|
| shipped | minGRU (no MLP) F3 | 0.829 | 0.800 | 0.876 | 0.812 | 0.873 | 0.719 | 0.880 / 0.807 |
| shipped | minGRU (no MLP) F0 | 0.734 | 0.680 | 0.804 | 0.695 | 0.800 | 0.554 | 0.811 / 0.686 |
| shipped | DeepLOB F0 | 0.767 | 0.720 | 0.831 | 0.736 | 0.828 | 0.619 | 0.837 / 0.728 |
| shipped | GBT F3 (H100) | 0.828 | 0.784 | 0.868 | 0.777 | 0.856 | 0.694 | 0.868 / 0.777 |
| forward | minGRU (no MLP) F3 | 0.635 | 0.466 | 0.739 | 0.467 | 0.746 | 0.209 | 0.819 / 0.318 |
| forward | minGRU (no MLP) F0 | 0.622 | 0.441 | 0.736 | 0.446 | 0.739 | 0.176 | 0.819 / 0.302 |
| forward | DeepLOB F0 | 0.611 | 0.434 | 0.716 | 0.442 | 0.728 | 0.170 | 0.819 / 0.300 |
| forward | GBT F3 (H100) | 0.647 | 0.461 | 0.756 | 0.456 | 0.752 | 0.196 | 0.819 / 0.311 |
