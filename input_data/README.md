# Input data templates and real-data example

Choose the Excel workbook corresponding to your application. Both contain synthetic examples, not observations.

| Template | Layout | Split column | Subunit | Area |
|---|---|---|---|---|
| `Template_Pooled_Analysis.xlsx` | 1: pooled | Region | Province | Required |
| `Template_Independent_Analysis.xlsx` | 2: independent | Country | NONE | Optional unless pooling is requested |

1. Replace **all** example rows in `Master_Data` with your own complete annual data. Keep headers in row 1.
2. Add/remove climate predictor columns as needed; update the `Units` sheet. Use original physical units, yield in t/ha and area in ha where needed.
3. Save a copy, e.g. `MyStudy.xlsx`, here or in another folder.
4. From the package root, run `python launch.py`, choose 2 and select the specific saved workbook. Follow its `Instructions` sheet.
5. Review the plan before preparing a new workspace or running the model.

Do not choose this whole directory as an input folder: it contains two different template schemas and a separate real-data example. For folder mode, keep only your real, case-specific masters in a separate folder.

The synthetic templates have 24 consecutive years per unit and are for format demonstration only. The preflight requires at least 10 consecutive years; 20 or more are strongly recommended. A successful input check is not a guarantee of statistical reliability.

### Real-data example: Finland national potato yield

`input_data/FIN_Potato_national.xlsx` is a real-data example for independent analysis of national potato yield in Finland (1961–2022, 62 annual records, 24 climate predictors). It does not contain `Harvested_Area`, which is not required for this application. This example is separate from the WhF reproduction experiment (1999–2022). For new applications, use yield in t/ha and climate predictors in their original physical units. Data reuse is subject to the applicable source-data terms.

From the package root, check the example without fitting models:

```bash
python custom_study.py --spec examples/example_fin_potato_national.json --stage check
```

Run the independent example using P10/P90 and FULL_DATA in a new workspace:

```bash
python custom_study.py --spec examples/example_fin_potato_national.json --workspace FIN_Potato_Results --stage pipeline
```

Optionally run nested LOYO after the workspace exists (62 outer folds):

```bash
python custom_study.py --workspace FIN_Potato_Results --stage pipeline --mode NESTED_LOYO
```

Alternatively, run `python launch.py`, choose option 2, select `input_data/FIN_Potato_national.xlsx`, crop Potato, layout 2 (independent), no split column, subunit `NONE`, percentiles 10 and 90, evaluation 1 (FULL_DATA), confirm units after checking them, case code FIN, automatic predictors, no aggregate, and a new workspace. Choose prepare only or prepare and run at the final prompt. Select the single workbook, not the entire `input_data` folder. Constant predictors may be excluded by feature screening.
