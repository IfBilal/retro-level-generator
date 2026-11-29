# Position evaluation (gpu_pos3, mode fast)

Independent judge on the RAW level. `ok` = every stated count and slot exact and no enemy standing over a pipe. 'app says met' = what the app itself reported.

| case | width | n | refused | ok | app says met | app met but judge fails | median s | typical slots (pipes: enemies per gap) |
|---|---|---|---|---|---|---|---|---|
| b_one_between_rest_after | 80 | 12 | 0 | 12/12 [0.757, 1] | 12 | 0 | 3.2 | [0, 1, 0, 0, 2] |
| b_two_pipes_three_between | 80 | 12 | 0 | 12/12 [0.757, 1] | 12 | 0 | 3.2 | [0, 3, 0] |
| c_3p_3e_digits | 80 | 12 | 0 | 12/12 [0.757, 1] | 12 | 0 | 3.2 | [0, 0, 0, 0] |
| c_4p_3e | 80 | 12 | 0 | 12/12 [0.757, 1] | 12 | 0 | 3.2 | [0, 0, 1, 0, 0] |
| c_5p_4e | 80 | 12 | 0 | 12/12 [0.757, 1] | 11 | 0 | 3.2 | [0, 1, 1, 1, 1, 0] |
| o_first_before_second_after | 80 | 12 | 0 | 12/12 [0.757, 1] | 12 | 0 | 3.2 | [1, 0, 0, 0, 0, 3] |
| p_4p_3e_1_2 | 80 | 12 | 0 | 12/12 [0.757, 1] | 12 | 0 | 3.2 | [1, 0, 0, 0, 2] |
| p_5p_4e_2_2 | 80 | 12 | 0 | 12/12 [0.757, 1] | 12 | 0 | 3.7 | [2, 0, 0, 0, 0, 2] |
| p_all_after | 80 | 12 | 0 | 12/12 [0.757, 1] | 12 | 0 | 3.2 | [0, 0, 0, 4] |
| p_all_before | 80 | 12 | 0 | 12/12 [0.757, 1] | 12 | 0 | 3.2 | [3, 0, 0, 0] |
| p_user_original | 80 | 12 | 0 | 12/12 [0.757, 1] | 12 | 0 | 3.2 | [3, 0, 0, 2] |
