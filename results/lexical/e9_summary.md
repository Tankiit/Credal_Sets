# E9 — lexical-context explanation

Rows: 1594; substitutions: 28.

Models are within-substitution 5-fold CV; out-of-fold R².

| target | R² length | R² + lexical (no probe) | ΔR² vs length [95% CI] | R² length+probe | R² + lexical + probe | ΔR² vs length+probe [95% CI] |
|---|---:|---:|---|---:|---:|---|
| kernel_aspect | -0.006 | -0.074 | -0.069 [-0.180, +0.011] | 0.094 | 0.025 | -0.068 [-0.186, +0.012] |
| visible_aspect | 0.097 | 0.013 | -0.084 [-0.198, -0.001] | 0.953 | 0.950 | -0.003 [-0.013, +0.003] |
| total | 0.117 | 0.037 | -0.080 [-0.208, +0.006] | 0.632 | 0.567 | -0.065 [-0.177, -0.010] |
| abs_kernel_aspect | 0.055 | -0.040 | -0.095 [-0.211, -0.012] | 0.117 | 0.031 | -0.086 [-0.200, -0.003] |

## Univariate ΔR² vs length+probe

| feature | kernel | visible | total | abs kernel |
|---|---:|---:|---:|---:|
| in_negation_scope | -0.001 | +0.000 | -0.002 | +0.003 |
| under_contrast | -0.006 | -0.000 | -0.006 | -0.006 |
| irrealis_modal | -0.002 | -0.000 | -0.001 | -0.003 |
| intensifier_nearby | -0.009 | -0.002 | -0.002 | -0.019 |
| neg_x_pos | +0.000 | +0.000 | -0.001 | -0.001 |
| contrast_x_pos | +0.003 | -0.000 | +0.002 | +0.002 |
| irrealis_x_pos | -0.001 | -0.000 | -0.000 | -0.002 |
| intens_x_pos | -0.002 | -0.000 | -0.001 | -0.009 |

Feature counts: {"in_negation_scope": 109, "under_contrast": 261, "irrealis_modal": 18, "intensifier_nearby": 400, "neg_x_pos": 96, "contrast_x_pos": 189, "irrealis_x_pos": 12, "intens_x_pos": 149}

Head nouns: {"time": 20, "ambiance": 32, "place": 32, "service": 490, "other": 249, "setting": 6, "entree": 4, "atmosphere": 24, "food": 398, "cheese": 2, "experience": 41, "ambience": 6, "dish": 2, "dinner": 22, "location": 14, "chicken": 6, "dessert": 6, "soup": 10, "noise": 8, "menu": 14, "waiter": 26, "wine": 24, "bartender": 4, "lunch": 6, "entrees": 10, "pizza": 6, "music": 14, "waiters": 6, "night": 3, "decor": 2, "view": 4, "meal": 10, "taste": 6, "staff": 26, "dishes": 4, "brunch": 4, "appetizers": 6, "server": 4, "steak": 2, "sauce": 1, "seasoning": 2, "portions": 4, "fish": 2, "hostess": 2, "pasta": 2, "servers": 2, "restaurant": 4, "volume": 2, "room": 4, "appetizer": 4, "salad": 2, "cuisine": 2, "employees": 2, "ingredients": 2, "bread": 2, "waitress": 2}

## Pooled kernel model: drop-one ΔR²

| feature | ΔR² |
|---|---:|
| probe_delta_aspect | +0.3266 |
| head_ambiance | +0.0049 |
| head_atmosphere | +0.0031 |
| head_experience | +0.0003 |
| contrast_x_pos | +0.0003 |
| head_waiter | +0.0003 |
| under_contrast | +0.0002 |
| head_place | +0.0001 |
| head_service | +0.0001 |
| head_food | +0.0001 |
| irrealis_modal | +0.0001 |
| neg_x_pos | +0.0000 |
| inv_length | +0.0000 |
| in_negation_scope | +0.0000 |
| head_staff | +0.0000 |
| intensifier_nearby | +0.0000 |
| irrealis_x_pos | +0.0000 |
| intens_x_pos | +0.0000 |
