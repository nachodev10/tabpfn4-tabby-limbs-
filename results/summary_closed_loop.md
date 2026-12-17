|                                |   lap 1 |   lap 2 |   lap 3 |   lap 4 |   lap 5 |   laps 3-5 |   seeds |   ms / query |
|:-------------------------------|--------:|--------:|--------:|--------:|--------:|-----------:|--------:|-------------:|
| No learning (plain controller) |    33   |    34.4 |    34.4 |    34.4 |    34.4 |       34.4 |       5 |          0   |
| Disturbance observer           |     9.3 |     8.9 |     8.9 |     8.9 |     8.9 |        8.9 |       5 |          0.2 |
| Ridge (linear)                 |    44.5 |    13.1 |    12   |    11.8 |    11.8 |       11.9 |       5 |          0.6 |
| LightGBM                       |    28.7 |     6.6 |     3.9 |     3.4 |     3.4 |        3.6 |       5 |          3.1 |
| LightGBM + last residual       |    24.4 |     4.7 |     3.4 |     3.3 |     3.2 |        3.3 |       5 |          3.5 |
| TabPFN (local, open weights)   |    27.7 |     6.3 |     3.6 |     3.2 |     3.2 |        3.3 |       5 |         90.5 |
| TabPFN + last residual (local) |    23.5 |     5   |     3.4 |     3.2 |     3.1 |        3.2 |       5 |        225   |
| (reference: no wind at all)    |    16.1 |    17   |    17   |    17   |    17   |       17   |       5 |          0   |