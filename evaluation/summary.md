# Hasil Evaluasi Retrieval Tugas 3

Jumlah query: 16 | K = 5, 10 | MRR dipotong Top-10 | MAP dihitung dari seluruh daftar peringkat.

Metode: TF-IDF + cosine, BM25 (k1=1.2; b=0.75), Semantic Search (intfloat/multilingual-e5-base, cosine similarity), Hybrid RRF (BM25 + semantic, k=60, depth=50).

## Ringkasan per Metode

| method | jumlah_query | rata_rata_relevan | rata_rata_kandidat | p_at_5 | r_at_5 | p_at_10 | r_at_10 | mrr | map |
|---|---|---|---|---|---|---|---|---|---|
| tfidf | 16 | 12.4375 | 68.0625 | 0.7875 | 0.3839 | 0.6938 | 0.6208 | 0.8229 | 0.7229 |
| bm25 | 16 | 12.4375 | 68.0625 | 0.7875 | 0.3919 | 0.7125 | 0.6436 | 0.8542 | 0.7586 |
| semantic | 16 | 12.4375 | 250.0000 | 0.6250 | 0.3096 | 0.5062 | 0.4354 | 0.8646 | 0.5455 |
| hybrid | 16 | 12.4375 | 64.9375 | 0.7875 | 0.3975 | 0.6938 | 0.6299 | 0.9688 | 0.7573 |

## Hasil per Query

| query | method | n_relevant | n_retrieved | p_at_5 | r_at_5 | p_at_10 | r_at_10 | mrr | ap |
|---|---|---|---|---|---|---|---|---|---|
| penipuan daring | tfidf | 5 | 29 | 1.0000 | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 1.0000 |
| penipuan daring | bm25 | 5 | 29 | 1.0000 | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 1.0000 |
| penipuan daring | semantic | 5 | 250 | 0.2000 | 0.2000 | 0.1000 | 0.2000 | 1.0000 | 0.2729 |
| penipuan daring | hybrid | 5 | 58 | 0.2000 | 0.2000 | 0.2000 | 0.4000 | 1.0000 | 0.4067 |
| pembunuhan ibu dan anak | tfidf | 16 | 120 | 1.0000 | 0.3125 | 1.0000 | 0.6250 | 1.0000 | 0.8907 |
| pembunuhan ibu dan anak | bm25 | 16 | 120 | 1.0000 | 0.3125 | 1.0000 | 0.6250 | 1.0000 | 0.9273 |
| pembunuhan ibu dan anak | semantic | 16 | 250 | 1.0000 | 0.3125 | 0.8000 | 0.5000 | 1.0000 | 0.8888 |
| pembunuhan ibu dan anak | hybrid | 16 | 72 | 1.0000 | 0.3125 | 1.0000 | 0.6250 | 1.0000 | 0.9633 |
| curanmor | tfidf | 17 | 34 | 1.0000 | 0.2941 | 1.0000 | 0.5882 | 1.0000 | 0.8924 |
| curanmor | bm25 | 17 | 34 | 1.0000 | 0.2941 | 1.0000 | 0.5882 | 1.0000 | 0.9494 |
| curanmor | semantic | 17 | 250 | 1.0000 | 0.2941 | 1.0000 | 0.5882 | 1.0000 | 0.8744 |
| curanmor | hybrid | 17 | 61 | 1.0000 | 0.2941 | 1.0000 | 0.5882 | 1.0000 | 0.9812 |
| tawuran | tfidf | 15 | 35 | 1.0000 | 0.3333 | 0.9000 | 0.6000 | 1.0000 | 0.8334 |
| tawuran | bm25 | 15 | 35 | 1.0000 | 0.3333 | 0.9000 | 0.6000 | 1.0000 | 0.8571 |
| tawuran | semantic | 15 | 250 | 0.8000 | 0.2667 | 0.6000 | 0.4000 | 1.0000 | 0.5658 |
| tawuran | hybrid | 15 | 69 | 1.0000 | 0.3333 | 0.8000 | 0.5333 | 1.0000 | 0.8333 |
| narkoba | tfidf | 23 | 37 | 1.0000 | 0.2174 | 1.0000 | 0.4348 | 1.0000 | 0.9006 |
| narkoba | bm25 | 23 | 37 | 1.0000 | 0.2174 | 1.0000 | 0.4348 | 1.0000 | 0.8978 |
| narkoba | semantic | 23 | 250 | 1.0000 | 0.2174 | 1.0000 | 0.4348 | 1.0000 | 0.7716 |
| narkoba | hybrid | 23 | 60 | 1.0000 | 0.2174 | 1.0000 | 0.4348 | 1.0000 | 0.9039 |
| begal | tfidf | 17 | 24 | 1.0000 | 0.2941 | 0.8000 | 0.4706 | 1.0000 | 0.8382 |
| begal | bm25 | 17 | 24 | 1.0000 | 0.2941 | 0.9000 | 0.5294 | 1.0000 | 0.8808 |
| begal | semantic | 17 | 250 | 0.8000 | 0.2353 | 0.6000 | 0.3529 | 1.0000 | 0.6291 |
| begal | hybrid | 17 | 57 | 1.0000 | 0.2941 | 0.9000 | 0.5294 | 1.0000 | 0.8729 |
| penganiayaan | tfidf | 13 | 23 | 0.8000 | 0.3077 | 0.9000 | 0.6923 | 1.0000 | 0.8546 |
| penganiayaan | bm25 | 13 | 23 | 0.8000 | 0.3077 | 0.9000 | 0.6923 | 1.0000 | 0.8741 |
| penganiayaan | semantic | 13 | 250 | 0.6000 | 0.2308 | 0.5000 | 0.3846 | 1.0000 | 0.5389 |
| penganiayaan | hybrid | 13 | 61 | 1.0000 | 0.3846 | 0.9000 | 0.6923 | 1.0000 | 0.8950 |
| sabu | tfidf | 15 | 16 | 1.0000 | 0.3333 | 1.0000 | 0.6667 | 1.0000 | 0.9914 |
| sabu | bm25 | 15 | 16 | 1.0000 | 0.3333 | 0.9000 | 0.6000 | 1.0000 | 0.9632 |
| sabu | semantic | 15 | 250 | 0.8000 | 0.2667 | 0.8000 | 0.5333 | 1.0000 | 0.5751 |
| sabu | hybrid | 15 | 55 | 1.0000 | 0.3333 | 1.0000 | 0.6667 | 1.0000 | 0.9121 |
| judi online | tfidf | 6 | 17 | 0.6000 | 0.5000 | 0.6000 | 1.0000 | 0.5000 | 0.6188 |
| judi online | bm25 | 6 | 17 | 0.6000 | 0.5000 | 0.6000 | 1.0000 | 1.0000 | 0.7688 |
| judi online | semantic | 6 | 250 | 0.4000 | 0.3333 | 0.3000 | 0.5000 | 0.5000 | 0.4000 |
| judi online | hybrid | 6 | 54 | 0.8000 | 0.6667 | 0.5000 | 0.8333 | 0.5000 | 0.6479 |
| penculikan | tfidf | 6 | 6 | 1.0000 | 0.8333 | 0.6000 | 1.0000 | 1.0000 | 1.0000 |
| penculikan | bm25 | 6 | 6 | 1.0000 | 0.8333 | 0.6000 | 1.0000 | 1.0000 | 1.0000 |
| penculikan | semantic | 6 | 250 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0497 |
| penculikan | hybrid | 6 | 53 | 0.6000 | 0.5000 | 0.5000 | 0.8333 | 1.0000 | 0.7712 |
| perampokan | tfidf | 14 | 15 | 1.0000 | 0.3571 | 1.0000 | 0.7143 | 1.0000 | 0.9901 |
| perampokan | bm25 | 14 | 15 | 1.0000 | 0.3571 | 1.0000 | 0.7143 | 1.0000 | 0.9787 |
| perampokan | semantic | 14 | 250 | 0.2000 | 0.0714 | 0.2000 | 0.1429 | 0.3333 | 0.1021 |
| perampokan | hybrid | 14 | 61 | 0.6000 | 0.2143 | 0.6000 | 0.4286 | 1.0000 | 0.6754 |
| polisi tembak polisi | tfidf | 6 | 196 | 0.4000 | 0.3333 | 0.5000 | 0.8333 | 0.3333 | 0.4489 |
| polisi tembak polisi | bm25 | 6 | 196 | 0.6000 | 0.5000 | 0.5000 | 0.8333 | 0.5000 | 0.6329 |
| polisi tembak polisi | semantic | 6 | 250 | 0.6000 | 0.5000 | 0.3000 | 0.5000 | 1.0000 | 0.5488 |
| polisi tembak polisi | hybrid | 6 | 76 | 0.6000 | 0.5000 | 0.5000 | 0.8333 | 1.0000 | 0.6791 |
| pencurian sepeda motor | tfidf | 26 | 143 | 1.0000 | 0.1923 | 0.8000 | 0.3077 | 1.0000 | 0.5801 |
| pencurian sepeda motor | bm25 | 26 | 143 | 0.8000 | 0.1538 | 0.9000 | 0.3462 | 1.0000 | 0.6069 |
| pencurian sepeda motor | semantic | 26 | 250 | 1.0000 | 0.1923 | 0.9000 | 0.3462 | 1.0000 | 0.6908 |
| pencurian sepeda motor | hybrid | 26 | 65 | 1.0000 | 0.1923 | 0.9000 | 0.3462 | 1.0000 | 0.6123 |
| pembunuhan satu keluarga | tfidf | 2 | 91 | 0.2000 | 0.5000 | 0.1000 | 0.5000 | 0.3333 | 0.2576 |
| pembunuhan satu keluarga | bm25 | 2 | 91 | 0.2000 | 0.5000 | 0.1000 | 0.5000 | 0.3333 | 0.2333 |
| pembunuhan satu keluarga | semantic | 2 | 250 | 0.4000 | 1.0000 | 0.2000 | 1.0000 | 1.0000 | 0.8333 |
| pembunuhan satu keluarga | hybrid | 2 | 72 | 0.4000 | 1.0000 | 0.2000 | 1.0000 | 1.0000 | 0.7500 |
| kejahatan di dunia maya | tfidf | 12 | 106 | 0.4000 | 0.1667 | 0.2000 | 0.1667 | 0.5000 | 0.1740 |
| kejahatan di dunia maya | bm25 | 12 | 106 | 0.4000 | 0.1667 | 0.2000 | 0.1667 | 0.5000 | 0.1996 |
| kejahatan di dunia maya | semantic | 12 | 250 | 0.4000 | 0.1667 | 0.3000 | 0.2500 | 1.0000 | 0.3386 |
| kejahatan di dunia maya | hybrid | 12 | 87 | 0.6000 | 0.2500 | 0.6000 | 0.5000 | 1.0000 | 0.4459 |
| polisi menembak rekan sendiri | tfidf | 6 | 197 | 0.2000 | 0.1667 | 0.2000 | 0.3333 | 0.5000 | 0.2948 |
| polisi menembak rekan sendiri | bm25 | 6 | 197 | 0.2000 | 0.1667 | 0.4000 | 0.6667 | 0.3333 | 0.3681 |
| polisi menembak rekan sendiri | semantic | 6 | 250 | 0.8000 | 0.6667 | 0.5000 | 0.8333 | 1.0000 | 0.6479 |
| polisi menembak rekan sendiri | hybrid | 6 | 78 | 0.8000 | 0.6667 | 0.5000 | 0.8333 | 1.0000 | 0.7663 |

Keterangan: `p_at_5`/`p_at_10` = Precision@5/10, `r_at_5`/`r_at_10` = Recall@5/10, `mrr` = Mean Reciprocal Rank per query (dipotong Top-10), `ap` = Average Precision (kontribusi per query terhadap MAP).
