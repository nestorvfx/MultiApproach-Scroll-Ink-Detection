# Readings (all1)

Models: all1-w256.greedy_20k-30k-35k, all1-p128.avg_30k-60k. Ink found at FPR 0.5 % on the sentinel items (± block-bootstrap SE of the mean); cost = models × views (each view one inference per depth direction).

- **Best:** all1-w256 | greedy:base+xy0.7+rot180+flipx.
- **Production (cheapest within 2 SE of the best):** ensemble | single:base; best − production +0.040 ± 0.021; production cut: nominal decoy FDR 0.01.
- **Clear winner:** none (14 readings within 2 SE of the best).

| reading | cost | mean | frag6 | pherc0139-w016 | pherc0814-46527 | pherc1667-w029 | pherc0139-w016-c936 | pherc0814-46527-c936 | w02_fine | w02_dls | AUC (mean) | AP (mean) | false ink by strokes (mean) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all1-w256 | greedy:base+xy0.7+rot180+flipx | 4 | 0.340 ± 0.029 | 0.343 | 0.287 | 0.361 | 0.169 | 0.234 | 0.324 | 0.570 | 0.433 | 0.908 | 0.797 | 0.0016 |
| all1-w256 | 4-pass+flipx | 5 | 0.338 ± 0.029 | 0.332 | 0.276 | 0.364 | 0.175 | 0.243 | 0.316 | 0.565 | 0.433 | 0.901 | 0.786 | 0.0016 |
| all1-w256 | 4-pass subset:base+xy0.7+rot180 | 3 | 0.336 ± 0.029 | 0.337 | 0.259 | 0.379 | 0.173 | 0.208 | 0.339 | 0.559 | 0.433 | 0.907 | 0.796 | 0.0016 |
| all1-w256 | greedy:base+xy0.7+rot180 | 3 | 0.336 ± 0.029 | 0.337 | 0.259 | 0.379 | 0.173 | 0.208 | 0.339 | 0.559 | 0.433 | 0.907 | 0.796 | 0.0016 |
| all1-w256 | 4-pass+base@t384 | 5 | 0.335 ± 0.030 | 0.332 | 0.280 | 0.364 | 0.180 | 0.229 | 0.314 | 0.559 | 0.425 | 0.903 | 0.790 | 0.0017 |
| all1-w256 | 4-pass subset:base+rs1.25_0.8+rot180 | 3 | 0.335 ± 0.030 | 0.331 | 0.274 | 0.329 | 0.164 | 0.241 | 0.337 | 0.573 | 0.433 | 0.903 | 0.791 | 0.0019 |
| all1-w256 | 4-pass+transpose | 5 | 0.334 ± 0.029 | 0.328 | 0.281 | 0.366 | 0.181 | 0.215 | 0.308 | 0.566 | 0.424 | 0.905 | 0.791 | 0.0015 |
| all1-w256 | 4-pass | 4 | 0.333 ± 0.030 | 0.327 | 0.241 | 0.380 | 0.182 | 0.218 | 0.330 | 0.553 | 0.430 | 0.898 | 0.781 | 0.0016 |
| ensemble | greedy:base+rs1.25_0.8+xy0.7+flipx | 8 | 0.329 ± 0.030 | 0.296 | 0.211 | 0.384 | 0.161 | 0.243 | 0.353 | 0.576 | 0.406 | 0.903 | 0.789 | 0.0013 |
| ensemble | 4-pass+flipx | 10 | 0.328 ± 0.030 | 0.310 | 0.218 | 0.353 | 0.165 | 0.252 | 0.334 | 0.582 | 0.410 | 0.908 | 0.795 | 0.0017 |
| all1-w256 | 4-pass+xy0.8 | 5 | 0.326 ± 0.029 | 0.321 | 0.197 | 0.378 | 0.197 | 0.224 | 0.316 | 0.543 | 0.428 | 0.894 | 0.777 | 0.0015 |
| ensemble | 4-pass subset:base+xy0.7+rot180 | 6 | 0.324 ± 0.030 | 0.309 | 0.188 | 0.391 | 0.182 | 0.223 | 0.309 | 0.574 | 0.412 | 0.911 | 0.800 | 0.0015 |
| ensemble | 4-pass | 8 | 0.321 ± 0.030 | 0.301 | 0.165 | 0.378 | 0.169 | 0.221 | 0.342 | 0.577 | 0.411 | 0.905 | 0.789 | 0.0015 |
| ensemble | single:base | 2 | 0.300 ± 0.034 | 0.350 | 0.240 | 0.133 | 0.227 | 0.249 | 0.255 | 0.553 | 0.396 | 0.914 | 0.811 | 0.0022 |
| all1-w256 | single:base | 1 | 0.278 ± 0.030 | 0.337 | 0.229 | 0.132 | 0.167 | 0.245 | 0.221 | 0.500 | 0.392 | 0.903 | 0.795 | 0.0026 |
| all1-p128 | 4-pass | 4 | 0.260 ± 0.032 | 0.288 | 0.093 | 0.183 | 0.119 | 0.185 | 0.298 | 0.561 | 0.353 | 0.895 | 0.771 | 0.0023 |
| all1-p128 | single:base | 1 | 0.251 ± 0.036 | 0.305 | 0.159 | 0.005 | 0.217 | 0.243 | 0.225 | 0.535 | 0.316 | 0.898 | 0.780 | 0.0025 |

## Greedy view selection (screen)

- all1-w256: base + xy0.7 + rot180 + flipx (0.340); steps: base 0.278; base+xy0.7 0.314; base+xy0.7+rot180 0.336; base+xy0.7+rot180+flipx 0.340; base+xy0.7+rot180+flipx+base@t384 0.340
- all1-p128: base@t192 + flipx + xy0.6 + transpose (0.296); steps: base@t192 0.269; base@t192+flipx 0.281; base@t192+flipx+xy0.6 0.287; base@t192+flipx+xy0.6+transpose 0.296; base@t192+flipx+xy0.6+transpose+rs1.25_0.8 0.295
- ensemble: base + rs1.25_0.8 + xy0.7 + flipx (0.329); steps: base 0.300; base+rs1.25_0.8 0.318; base+rs1.25_0.8+xy0.7 0.318; base+rs1.25_0.8+xy0.7+flipx 0.329; base+rs1.25_0.8+xy0.7+flipx+rot180 0.328

## Screen (point estimates, every reading tried)

| reading | mean |
|---|---|
| all1-w256 | greedy:base+xy0.7+rot180+flipx | 0.340 |
| all1-w256 | 4-pass+flipx | 0.338 |
| all1-w256 | 4-pass subset:base+xy0.7+rot180 | 0.336 |
| all1-w256 | greedy:base+xy0.7+rot180 | 0.336 |
| all1-w256 | 4-pass+base@t384 | 0.335 |
| all1-w256 | 4-pass subset:base+rs1.25_0.8+rot180 | 0.335 |
| all1-w256 | 4-pass+transpose | 0.334 |
| all1-w256 | 4-pass | 0.333 |
| ensemble | greedy:base+rs1.25_0.8+xy0.7+flipx | 0.329 |
| ensemble | 4-pass+flipx | 0.328 |
| all1-w256 | 4-pass+xy0.8 | 0.326 |
| ensemble | 4-pass subset:base+xy0.7+rot180 | 0.324 |
| ensemble | 4-pass+transpose | 0.323 |
| ensemble | 4-pass | 0.321 |
| ensemble | greedy:base+rs1.25_0.8+xy0.7 | 0.318 |
| ensemble | 4-pass subset:base+xy0.7+rs1.25_0.8 | 0.318 |
| ensemble | 4-pass subset:base+rs1.25_0.8 | 0.318 |
| ensemble | greedy:base+rs1.25_0.8 | 0.318 |
| ensemble | 4-pass subset:base+xy0.7 | 0.318 |
| all1-w256 | all views | 0.318 |
| ensemble | 4-pass+xy0.8 | 0.317 |
| all1-w256 | 4-pass subset:rs1.25_0.8+rot180 | 0.316 |
| ensemble | 4-pass subset:base+rs1.25_0.8+rot180 | 0.315 |
| all1-w256 | 4-pass subset:base+xy0.7 | 0.314 |
| all1-w256 | greedy:base+xy0.7 | 0.314 |
| all1-w256 | 4-pass subset:base+rs1.25_0.8 | 0.313 |
| all1-w256 | 4-pass subset:base+xy0.7+rs1.25_0.8 | 0.311 |
| all1-w256 | 4-pass+xy0.6 | 0.309 |
| all1-w256 | 4-pass subset:xy0.7+rot180 | 0.307 |
| ensemble | 4-pass+xy0.6 | 0.307 |
| all1-w256 | 4-pass subset:xy0.7+rs1.25_0.8+rot180 | 0.304 |
| all1-w256 | 4-pass subset:base+rot180 | 0.304 |
| ensemble | 4-pass subset:xy0.7+rot180 | 0.304 |
| ensemble | 4-pass subset:xy0.7+rs1.25_0.8+rot180 | 0.303 |
| ensemble | single:base | 0.300 |
| ensemble | greedy:base | 0.300 |
| ensemble | symmetries4 | 0.299 |
| ensemble | 4-pass subset:base+rot180 | 0.299 |
| ensemble | MS3+base | 0.297 |
| all1-w256 | symmetries4 | 0.297 |
| all1-p128 | greedy:base@t192+flipx+xy0.6+transpose | 0.296 |
| ensemble | single:xy0.8 | 0.295 |
| ensemble | 4-pass subset:rs1.25_0.8+rot180 | 0.293 |
| all1-w256 | MS3+base | 0.289 |
| all1-p128 | greedy:base@t192+flipx+xy0.6 | 0.287 |
| all1-p128 | all views | 0.284 |
| ensemble | single:flipx | 0.281 |
| all1-p128 | greedy:base@t192+flipx | 0.281 |
| ensemble | single:transpose | 0.281 |
| ensemble | 4-pass subset:xy0.7+rs1.25_0.8 | 0.279 |
| all1-w256 | single:base | 0.278 |
| all1-w256 | greedy:base | 0.278 |
| all1-w256 | single:base@t384 | 0.276 |
| ensemble | single:rs1.25_0.8 | 0.274 |
| all1-p128 | symmetries4 | 0.272 |
| all1-p128 | 4-pass+flipx | 0.270 |
| all1-p128 | single:base@t192 | 0.269 |
| all1-p128 | greedy:base@t192 | 0.269 |
| all1-p128 | 4-pass+transpose | 0.269 |
| ensemble | single:xy0.7 | 0.268 |
| all1-p128 | 4-pass subset:base+rot180 | 0.267 |
| all1-p128 | 4-pass+base@t192 | 0.264 |
| all1-p128 | 4-pass+xy0.6 | 0.264 |
| all1-p128 | 4-pass subset:base+xy0.7+rot180 | 0.264 |
| all1-p128 | 4-pass subset:base+xy0.7+rs1.25_0.8 | 0.263 |
| all1-p128 | MS3+base | 0.262 |
| all1-p128 | 4-pass+xy0.8 | 0.261 |
| ensemble | single:rot180 | 0.261 |
| all1-p128 | 4-pass subset:base+xy0.7 | 0.261 |
| all1-p128 | 4-pass subset:base+rs1.25_0.8+rot180 | 0.261 |
| all1-p128 | single:xy0.8 | 0.261 |
| all1-p128 | 4-pass subset:xy0.7+rot180 | 0.260 |
| all1-p128 | 4-pass | 0.260 |
| all1-p128 | 4-pass subset:base+rs1.25_0.8 | 0.258 |
| all1-p128 | 4-pass subset:xy0.7+rs1.25_0.8+rot180 | 0.258 |
| ensemble | MS3 | 0.258 |
| all1-p128 | 4-pass subset:xy0.7+rs1.25_0.8 | 0.254 |
| all1-p128 | single:flipx | 0.254 |
| all1-p128 | single:xy0.7 | 0.254 |
| all1-p128 | 4-pass subset:rs1.25_0.8+rot180 | 0.252 |
| all1-p128 | single:base | 0.251 |
| all1-p128 | MS3 | 0.250 |
| all1-p128 | single:transpose | 0.249 |
| all1-p128 | single:rot180 | 0.249 |
| all1-p128 | single:rs1.25_0.8 | 0.248 |
| all1-w256 | single:xy0.8 | 0.246 |
| all1-w256 | single:flipx | 0.246 |
| all1-w256 | single:transpose | 0.246 |
| all1-w256 | 4-pass subset:xy0.7+rs1.25_0.8 | 0.241 |
| all1-w256 | MS3 | 0.235 |
| all1-w256 | single:rs1.25_0.8 | 0.234 |
| all1-w256 | single:rot180 | 0.232 |
| all1-w256 | single:xy0.7 | 0.229 |
| all1-p128 | single:xy0.6 | 0.208 |
| ensemble | single:xy0.6 | 0.202 |
| all1-w256 | single:xy0.6 | 0.171 |
