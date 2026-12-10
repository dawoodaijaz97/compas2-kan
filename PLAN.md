# Plan: KAN models for the HOMO–LUMO gap of COMPAS-2 molecules

Updated 10 Dec 2026. The approach: build understanding first (§2), then run experiments. Each step pairs a concept with something you do on the real data.

## 1. Goal and research questions

Goal: predict the **DFT HOMO–LUMO gap** of cata-condensed hetero-polycyclic aromatic systems from structure with a **Kolmogorov–Arnold Network (KAN)**, and find out how well it generalizes **out of distribution (OOD)**.

- **RQ1, accuracy.** In distribution, is a KAN as accurate as gradient boosting and an MLP given the same inputs?
- **RQ2, OOD.** How much does the error grow on larger molecules, on ring types never seen in training and on the low-gap tail? Does the KAN degrade more or less than the baselines?
- **RQ3, new data (if compute is approved).** Do new DFT data points reduce the OOD error?
- **RQ4, interpretability (if time).** Do the KAN's learned functions recover the trends that are already known (§3)?

## 2. Learning path (foundation first)

Each step is about 1–3 hours. Steps L1–L3 build the foundation, and each later step produces something the report needs.

| Step | Concept | Do this | You understand it when you can... |
|---|---|---|---|
| L1 | The molecules: SMILES (Unit 03 deck), aromatic rings, cata-condensed fusion, the 11 ring types | Load `compas-2D.parquet`, draw 20 molecules with RDKit, and find the ring types in them | ...look at a SMILES string and say roughly how many rings it has |
| L2 | The target: HOMO, LUMO, gap; why bigger π systems have smaller gaps | Plot the gap distribution, gap vs ring count and gap vs ring types. Reproduce Fig. 4 of Chakraborty et al. | ...explain why the gap shrinks as rings are added |
| L3 | Fidelity: xTB (cheap) vs DFT (accurate); Δ-learning | Scatter the xTB gap against the DFT gap. Refit the authors' linear correction and get about 0.16 eV MAE | ...say what "the xTB gap as input" means and why it matters |
| L4 | Molecular feature vectors (Unit 04 deck) | Ridge and LightGBM on the structural columns, without xTB | ...say how much the gap can be predicted from structure alone |
| L5 | KANs: learnable 1D functions on the edges instead of fixed activations on the nodes | Read sections 1–2 of the KAN paper. Fit pykan on a toy function, then on 5 features | ...explain a KAN to the team in two sentences and sketch one |
| L6 | OOD and split design | Build the ring-count split and compare ID vs OOD error for the baselines | ...explain why a random split overestimates real-world performance |
| L7 | DFT calculations (only if approved) | Read the authors' ORCA workflow and run xTB on one molecule locally | ...say what one DFT calculation costs and what can go wrong |

**Mental model for L2.** A particle in a box has energy levels $E_n \propto n^2 / L^2$. The π electrons of a conjugated molecule behave roughly like particles in a box the size of the π system. More fused rings means a bigger $L$, so the levels sit closer together and the HOMO–LUMO gap is smaller. Gaps shrink, and the shrinking slows down, as molecules grow.

## 3. Chemistry background

- **HOMO / LUMO**: the highest occupied and lowest unoccupied molecular orbital. **Gap** = $E_\text{LUMO} - E_\text{HOMO}$, in eV.
  - A smaller gap means the molecule is easier to excite: it absorbs longer-wavelength light and conducts charge more easily.
  - The HOMO–LUMO gap is not the optical gap (the first excitation energy), but the two are correlated.
- **PAS**: a polycyclic aromatic system, meaning several fused rings. **cata-condensed** means every atom belongs to at most two rings, so the rings form a chain or tree.
- **Ring types**: COMPAS-2 uses 11 building blocks: benzene, pyridine, pyrazine, borinine, 1,4-diborinine, 1,4-dihydro-1,4-diborinine, borole, pyrrole, furan, thiophene and cyclobutadiene. Cyclobutadiene, borole and 1,4-dihydro-1,4-diborinine are **antiaromatic**.
- **Hückel's rule**: a ring with $4n+2$ π electrons is aromatic (stable, larger gap). A ring with $4n$ π electrons is antiaromatic (less stable, smaller gap).
- **Known trends** (Chakraborty et al. 2024, Figs. 4–6):
  - The gap shrinks as rings are added, and the steps get smaller as molecules grow.
  - A longer **linear stretch** (rings in a straight line) lowers the gap more than angular fusion does.
  - $4n+2$ systems have larger gaps than $4n$ systems.
- **Fidelity**: GFN1-xTB is a semi-empirical method that takes seconds per molecule. DFT at CAM-B3LYP-D3(BJ)/def2-SVP is more accurate and takes minutes to hours. In ML terms, cheap noisy labels versus expensive clean ones.

## 4. Data: what we know

Sources:
- the paper by Chakraborty, Mayo Yanes and Gershoni-Poranne (2024, BJOC, p. 1818);
- the authors' repository `gitlab.com/porannegroup/compas` (CC BY 4.0), checked 10 Dec 2026, folder `COMPAS-2/`.

| | COMPAS-2x | COMPAS-2D |
|---|---|---|
| Molecules | 524,392 | 52,000 (a "representative subset" of 2x) |
| Method | GFN1-xTB (opt `vtight`, starting from UFF geometries) | CAM-B3LYP/def2-SVP + D3(BJ), in **ORCA**, starting from xTB geometries |
| Files | `compas-2x.parquet` (275 MB), `.csv`, `.sdf.gz` | `compas-2D.parquet` (21 MB), `.csv` (71 MB), `.sdf.gz` (geometries, 100 MB) |
| Properties | homo, lumo, homo-1, lumo+1, gap, aip, aea, energy, dipole, and `*_corr` versions | homo, lumo, gap, aip, aea, energy |

**Structural columns in 2x**, usable directly as features:
- `rings`, `aromatic_rings`, `atoms`, `heteroatoms`, `heterocycles`, `branch`;
- one count per ring type (`benzene` … `cyclobutadiene`);
- atom counts `h, c, b, s, o, n`.

**The authors' xTB→DFT correction** (notebook `05_xtb_correction.ipynb`):
- It's a linear regression: $\text{gap}_\text{DFT} \approx 1.18\,\text{gap}_\text{xTB} + \sum_a w_a\,n_a + 3.44$, where $n_a$ is the count of atom type $a$.
- On their test split it reaches **MAE 0.159 eV, RMSE 0.232 eV, R² 0.885**.
- Its predictions are stored in the `gap_corr` column of 2x. The raw xTB gap stays in `gap`.

**Still to verify**:
- the ORCA version and exact settings (in the repo's run scripts);
- how the 52k subset was chosen;
- whether the ring count runs from 2 or 3 up to 10. The paper's text and figures disagree, so check in the data.

## 5. Pitfalls specific to this dataset

- **Scaffold splits don't work here.** These molecules are only fused rings with no side chains, so the Bemis–Murcko scaffold of each molecule is the whole molecule. A "scaffold split" is just a random split.
- **Don't use the `*_corr` columns as inputs.** The authors fitted them on DFT data, which may include our test molecules, so using them leaks labels. Use the raw xTB `gap` and refit any correction on our training split only.
- **2D is a subset of 2x.** Join on `name` and `charge`, and never let one molecule appear in both train and test.
- **Use neutral molecules only.** The files also contain charged species (`charge` = −1, +1). Filter to `charge == 0`.
- **Geometry.** Some molecules are helical (non-planar), which graph features can't see. Mention it as a limitation.

## 6. Inputs, models and splits

**Features**:
- **F1**: the structural columns of 2x (§4). Later add the longest linear stretch and the π-electron count.
- **F2**: RDKit 2D descriptors.
- **F3**: ECFP fingerprints, for the baselines only.
- **xTB gap**: kept as an optional extra input, so every model runs once with it and once without.

**Models**:
- the authors' linear correction (the reference number: 0.16 eV);
- the mean; ridge; LightGBM; an MLP;
- **KAN** (pykan) on F1 and F2;
- stretch goal: a GNN and a KAN-GNN.

**Splits**: every split is frozen in `data/splits/`, and every model is run with 3–5 seeds.

| Split | Test set | What it tests |
|---|---|---|
| ID-random | Random 10% | Normal accuracy |
| OOD-size | Molecules with more than k rings (k is set after L2) | Extrapolation to larger π systems |
| OOD-block | All molecules containing ring type X, repeated for 3–4 types | Unseen chemistry |
| OOD-tail | The lowest 10% of gaps | The region that matters for design |
| OOD-new | New DFT molecules, if we compute any | Truly unseen data |

**Hypothesis** (my own reasoning, not published). The KAN's spline functions only cover the range of inputs seen in training. A KAN may therefore extrapolate worse than an MLP on OOD-size, where feature values go beyond the training range, but not on OOD-block, where they don't.

**Metrics**:
- MAE in eV (primary), RMSE and R²;
- error by ring count and by ring type;
- OOD/ID error ratio;
- mean ± std over seeds.

## 7. Adding new DFT data (only if Prof. Müller approves the compute)

1. **Reproduce the authors' ORCA setup.** Run it on 10–20 molecules that are already in 2D, and check that our gaps match theirs, e.g. within 0.02 eV.
2. **Measure cost.** Time each calculation against ring count to see how many molecules the compute allows.
3. **Compute new molecules.** Pick them from 2x but not 2D, where the models do worst, plus a random batch as a control. Use them first as a test set, then as extra training data.

## 8. Timeline (aligned with the team meetings, Mondays 09:00, CCC 2.207)

The meeting list gives the year 2026 for Units 07–10. That must be a typo for 2027: 11 Jan 2027 is a Monday, but 11 Jan 2026 was a Sunday.

| Meeting | Before it | Show at the meeting |
|---|---|---|
| **Unit 06, Mon 14 Dec** | L1, L2 (L3 if time) | Topic, dataset, first plot (gap vs ring count), plan, questions for Prof. Müller (§9) |
| Break | L3, L4, L5 | |
| **Unit 07, Mon 11 Jan 2027** | Baselines with and without xTB; first KAN | Baseline table; first KAN number |
| **Unit 08, Mon 18 Jan** | L6: OOD splits for all models | ID vs OOD table; error by ring count |
| **Unit 09, Mon 25 Jan** | KAN tuning; interpretability; DFT pilot if approved | KAN plots; DFT reproduction check |
| **Unit 10, Mon 1 Feb** | Final runs | Final results; report outline |
| After | Write the report | Deadline to be confirmed |

## 9. Open questions

**Already answered** (from the authors' repository): DFT software (ORCA), data files and columns, whether the released xTB values are raw or corrected (both are included).

**Questions for Prof. Müller at Unit 06 on 14 Dec.** You only need to ask these:
1. What is the report deadline and format? Is it an individual report or part of a team report?
2. Is the xTB gap allowed as a model input, or should the model use structure only? (Our plan: report both.)
3. Can we use compute for new DFT data (ORCA on NHR@FAU)? If so, whose allocation?
4. Is anyone else on the team using COMPAS-2? If so, we should share splits.

**Decide later from results, not now**: the KAN input set (start with F1, decide after L4–L5), whether to attempt a KAN-GNN, and the value of k for the size split.

## References

- E. Mayo Yanes, S. Chakraborty, R. Gershoni-Poranne (2024). COMPAS-2: a dataset of cata-condensed hetero-polycyclic aromatic systems. *Sci. Data* 11, 97. doi:10.1038/s41597-024-02927-8. (Unit 04 deck, slide 22/26)
- S. Chakraborty, E. Mayo Yanes, R. Gershoni-Poranne (2024). Hetero-polycyclic aromatic systems: A data-driven investigation of structure–property relationships. *Beilstein J. Org. Chem.* 20, 1817–1830. doi:10.3762/bjoc.20.160
- Z. Liu et al. (2024). KAN: Kolmogorov-Arnold Networks. arXiv:2404.19756
- L. Li, Y. Zhang, G. Wang, K. Xia (2024). KA-GNN: Kolmogorov-Arnold Graph Neural Networks for Molecular Property Prediction. arXiv:2410.11323
- COMPAS repository: https://gitlab.com/porannegroup/compas (notebooks `03_dft_calculation.ipynb`, `05_xtb_correction.ipynb`)
