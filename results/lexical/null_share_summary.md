# Non-edit null and cancellation-safe share

Observed = 1,412 CEBaB test edits. Nulls: random directions with the same norm,
norm-matched cross-review pairs, and human edits with zero star change.

| sample | n | full share_abs | full share_sq | aspect share_abs | aspect share_sq |
|---|---:|---:|---:|---:|---:|
| observed human edits | 1412 | 0.298 [0.287, 0.310] | 0.230 | 0.505 [0.491, 0.520] | 0.504 |
| random direction (same norm) | 14120 | 0.572 [0.568, 0.577] | 0.598 | 0.695 [0.691, 0.698] | 0.750 |
| cross-review non-edit (norm-matched) | 1417 | 0.307 [0.296, 0.318] | 0.222 | 0.528 [0.513, 0.542] | 0.527 |
| human edits with zero star change | 3833 | 0.372 [0.364, 0.380] | 0.321 | 0.546 [0.538, 0.554] | 0.562 |

## Observed by edit type

| type | n | share_abs | share_sq |
|---|---:|---:|---:|
| mixed | 200 | 0.237 | 0.151 |
| insert | 405 | 0.331 | 0.269 |
| antonym | 62 | 0.154 | 0.069 |
| delete | 322 | 0.388 | 0.344 |
| substitute_phrase | 187 | 0.227 | 0.143 |
| negation | 194 | 0.284 | 0.207 |
| substitute_word | 42 | 0.183 | 0.101 |
