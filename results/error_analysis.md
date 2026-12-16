# Error analysis - mlpB_random_setB (seed-averaged, threshold 0.76)

Test rows: 33,866. Damaged: 3,095. Overall miss rate 52.3%, precision 44.6%.
Groups with fewer than 100 test rows are omitted.

### Flight phase

| Group | n | Damage rate | Miss rate (FN) | False alarm (FP) | Precision |
|---|---|---|---|---|---|
| Approach | 12,781 | 8.9% | 47.5% | 6.8% | 43.0% |
| Missing | 5,805 | 7.0% | 85.7% | 2.1% | 34.3% |
| Landing Roll | 4,981 | 3.8% | 78.3% | 1.1% | 43.6% |
| Climb | 4,167 | 15.4% | 36.0% | 13.6% | 46.2% |
| Take-off Run | 3,993 | 8.1% | 66.5% | 5.8% | 33.7% |
| En Route | 902 | 30.8% | 21.2% | 21.6% | 61.9% |
| Descent | 464 | 14.2% | 56.1% | 9.0% | 44.6% |
| Departure | 398 | 7.0% | 82.1% | 0.8% | 62.5% |
| Arrival | 140 | 4.3% | 66.7% | 2.2% | 40.0% |
| Local | 133 | 7.5% | 70.0% | 4.9% | 33.3% |

### Wildlife size

| Group | n | Damage rate | Miss rate (FN) | False alarm (FP) | Precision |
|---|---|---|---|---|---|
| Small | 18,706 | 3.4% | 89.8% | 0.6% | 35.4% |
| Medium | 8,366 | 16.3% | 55.0% | 13.7% | 38.9% |
| Missing | 5,083 | 5.4% | 92.0% | 1.3% | 25.9% |
| Large | 1,711 | 48.4% | 5.9% | 78.4% | 53.0% |

### Height band

| Group | n | Damage rate | Miss rate (FN) | False alarm (FP) | Precision |
|---|---|---|---|---|---|
| Missing | 10,420 | 7.7% | 74.2% | 3.5% | 37.9% |
| 0 ft (ground) | 9,081 | 5.7% | 70.9% | 3.1% | 35.9% |
| 1-500 ft | 7,005 | 9.5% | 47.4% | 8.0% | 40.8% |
| 501-2000 ft | 3,902 | 15.9% | 25.6% | 12.3% | 53.3% |
| >2000 ft | 3,458 | 14.2% | 37.1% | 10.6% | 49.4% |

### Number struck

| Group | n | Damage rate | Miss rate (FN) | False alarm (FP) | Precision |
|---|---|---|---|---|---|
| 1 | 29,600 | 8.4% | 55.7% | 5.1% | 44.4% |
| 2-10 | 4,042 | 14.2% | 39.5% | 11.8% | 45.7% |
| 11-100 | 194 | 22.2% | 27.9% | 27.8% | 42.5% |

### Time of day

| Group | n | Damage rate | Miss rate (FN) | False alarm (FP) | Precision |
|---|---|---|---|---|---|
| Day | 15,710 | 9.4% | 43.2% | 6.8% | 46.2% |
| Night | 8,432 | 9.7% | 50.9% | 6.7% | 43.8% |
| Missing | 7,600 | 7.8% | 77.6% | 2.7% | 40.7% |
| Dusk | 1,227 | 9.9% | 45.9% | 9.4% | 38.8% |
| Dawn | 897 | 11.0% | 55.6% | 6.5% | 45.8% |

### Aircraft mass class

| Group | n | Damage rate | Miss rate (FN) | False alarm (FP) | Precision |
|---|---|---|---|---|---|
| 4.0 | 24,724 | 6.6% | 65.6% | 3.4% | 41.6% |
| 3.0 | 4,815 | 10.7% | 51.9% | 8.5% | 40.3% |
| 2.0 | 2,035 | 20.6% | 33.2% | 17.6% | 49.6% |
| 1.0 | 1,841 | 24.7% | 22.0% | 24.2% | 51.3% |
| 5.0 | 384 | 15.1% | 53.4% | 16.0% | 34.2% |

### Species with the most missed damaging strikes (>= 20 damaged in test)

| Group | n | Damage rate | Miss rate (FN) | False alarm (FP) | Precision |
|---|---|---|---|---|---|
| Unknown bird - medium | 5,518 | 12.4% | 73.0% | 6.5% | 37.0% |
| Unknown bird | 5,083 | 5.4% | 92.0% | 1.3% | 25.9% |
| Unknown bird - small | 7,730 | 2.4% | 98.9% | 0.1% | 18.2% |
| Gulls | 927 | 20.0% | 48.1% | 20.5% | 38.7% |
| Mourning dove | 910 | 5.6% | 94.1% | 0.1% | 75.0% |
| Rock pigeon | 359 | 16.4% | 64.4% | 12.7% | 35.6% |
| Red-tailed hawk | 330 | 30.6% | 35.6% | 40.2% | 41.4% |
| Unknown bird - large | 570 | 39.5% | 13.3% | 62.9% | 47.3% |
| American robin | 307 | 11.4% | 85.7% | 1.1% | 62.5% |
| Hawks | 201 | 23.4% | 42.6% | 27.3% | 39.1% |
| European starling | 550 | 4.5% | 72.0% | 1.5% | 46.7% |
| Herring gull | 121 | 19.0% | 43.5% | 27.6% | 32.5% |
| Mallard | 104 | 35.6% | 27.0% | 47.8% | 45.8% |
| Canada goose | 301 | 54.2% | 4.3% | 92.8% | 54.9% |
| Ducks | 117 | 32.5% | 15.8% | 58.2% | 41.0% |

### Most common value among damaged strikes: caught vs missed

| Feature | Caught (TP) | Missed (FN) |
|---|---|---|
| SIZE | Large (53%) | Medium (46%) |
| PHASE_OF_FLIGHT | Approach (41%) | Approach (34%) |
| HEIGHT_BAND | 501-2000 ft (31%) | Missing (37%) |
