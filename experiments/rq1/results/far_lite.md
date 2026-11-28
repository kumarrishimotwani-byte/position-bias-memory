# FAR-lite on held-out queries (source: real, seed 7)

candidate_mode = all

| ranking | NDCG@5 | mean latent error |
|---|---|---|
| random | 0.557 | 4.2543 |
| cosine | 0.553 | 4.1514 |
| far_lite | 0.542 | 4.0406 |
| oracle | 1.000 | 3.5029 |
