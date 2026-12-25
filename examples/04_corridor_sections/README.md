# Example 04: Mirror-pair cross-section attribution (measured corridor)

Run from the repository root:

```sh
python3 examples/04_corridor_sections/plot_section_demo.py --out section_demo_output.png
```

Each 5° angular bin pairs the signed outward-normal displacements of two opposing wall sectors; when opposing wall normals are anti-parallel, lateral reference frame translation cancels in the sum (non-symmetric sections satisfy the inclination sensitivity analysis in Section V-H of the manuscript). Positive convergence indicates inward motion. Filled bars mark primary core pairs. Values here are single-station readouts; Table XI of the manuscript compares 1.5 m sliding-window medians against the tape-measure reference values of the calibration panels.

| Member in `section_demo_data.npz` | Shape | Description |
|---|---|---|
| `slot_angles_deg` | 18 | Slot centers from −42.5° to +42.5°. |
| `a_p_m`, `a_q_m` | 3 × 18 | Opposing outward-normal shifts (m). |
| `d_pair_m` | 3 × 18 | Mirror-pair closure `-(a_p + a_q)` (m). |
| `primary_mask`, `use_grid_pair` | 3 × 18 | Primary core pairs and pairs admitted by both sectors. |
| `win_slots` | 5 | Zero-based indices of the active Band 2 sub-arc. |
| `t_u_m` | 3 | Fitted lateral section translation (m). |
| `closure_h_m`, `closure_h_whole_m` | 3 | Reported station closure and whole-wall core median (m). |
| `object_mask`, `station_s_m` | 3 | Object abstention flag and corridor chainage (m). |

1. Band 2 flank (60.2 m): active sub-arc gives 13.94 cm (whole-wall core median 9.91 cm).
2. Band 1 unilateral (34.7 m): primary core median gives 8.55 cm.
3. Obstacle 2 (56.2 m): slots +12.5° and +42.5° are excluded and the station reading is withheld (`NaN`).
