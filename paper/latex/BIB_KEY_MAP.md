# Bibliography key map

The paper's bib is `paper/latex/refs.bib`. If you merge entries from the older bib you pasted, use this map so the `\cite` keys in the text still resolve.

## Same work, different key (keep the key in the right column)

| Pasted key | Key used here |
|---|---|
| `maas-etal-2011-learning` | `maas2011learning` |
| `kaushik2020learning` | `kaushik2020counterfactual` |
| `tan2024imdbc` | `tan2023interpreting` |
| `shin2023closera` | `shin2023closer` |
| `ludan2024interpretablebydesign` | `ludan2024interpretable` |
| `reimers2019sentencebert` | `reimers2019sentence` |

## Same key, already in the bib

`koh2020concept`, `zarlenga2022concept`, `abraham2022cebab`, `demszky2020goemotions`, `borkan2019nuanced`, `mahinpei2021promises`, `margeloiu2021concept`, `locatello2019challenging`, `khemakhem2020variational`, `kornblith2019similarity`, `song2020mpnet`, `sun2025concept`, `kalampalikis2026reasonable`, `parisini2026leakage`, `makonnen2025measuring`.

## Added from the pasted bib (new citations)

| Key | What it supports |
|---|---|
| `tan2024tuningfreea` | Interventions beyond CBMs, on deployed LLMs (Related Work) |
| `soares2026scalable` | Representation-similarity indices besides CKA (Method) |

## Deliberately not added

The pasted bib is mostly from a different paper: chain-of-thought (Wei, Kojima, Sprague, Chen, Yoon, Zhang), conformal prediction (Angelopoulos, Vovk, Gneiting, Javanmardi, Quach, Mohri, Su), selective prediction (Kamath, Xin, Varshney), LLM uncertainty (Kadavath, Azaria, Xiao, Kuhn, Abbasli, Devic, Yang), calibration (Platt, Guo), and the model cards (Llama, Qwen, Mistral, Gemma). None of them supports a claim in this paper, so citing them would be padding. `tan2023glime`, `mukherjee2026structurally`, `wu2024metalearning`, and `10.5555/3001460.3001507` (DBSCAN) are likewise unrelated.

If the paper later grows an uncertainty or calibration section, the conformal and UQ entries become relevant and can be pasted in with their original keys.
